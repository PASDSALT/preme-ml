defmodule PremeMl.EntityLinkBot do
  @moduledoc """
  Rung 7 — Structurally-Grounded Option-to-Entity Link Transformer (`32` entities × `28` stats
  + opponent graveyard + card-name-free Option-to-Entity Link Cross-Attention).

  Solves the fundamental binding bottleneck of Rung 5–6 Entity-Attention models:
  when card names are stripped from entity texts for OOD generalization, standard
  cross-attention must guess which anonymized entity slot corresponds to an option
  like `"Cast Go for the Throat targeting Sheoldred, the Apocalypse"`.

  `EntityLinkBot` computes a purely structural, zero-memorization `{K, 32, 4}`
  runtime link matrix (`[mentioned?, is_source?, is_target?, is_hand_cast?]`)
  strictly from legal visible zones (morph-safe, never touching opponent hand),
  injecting it directly as:
    1. **Learned Structural Attention Bias** on every Cross-Attention head.
    2. **Explicit Source & Target Linked-Entity Context Gather**, feeding the exact
       transformed entity representations (stats + keywords + MiniLM rules text)
       of the cast/activated source card and targeted/blocked permanent straight
       into the option's scoring MLP before Set-Context comparison.

  Also upgrades the Value head to `32` entities (adding opponent graveyard synergy
  cards, `+1/+1` counters, summoning sickness, and legendary flags) fused with a
  dedicated Residual Global State MLP for tighter probability calibration.
  """

  import Nx.Defn
  alias PremeMl.BumblebeeBot
  alias PremeMl.EntityBot
  alias PremeMl.EntityFeatures
  alias PremeMl.Features

  @emb_dim 384
  @max_e EntityFeatures.max_entities_v2()
  @e_stat_dim EntityFeatures.entity_stat_dim_v2()
  @max_k 16
  @link_dim EntityFeatures.link_dim()

  # --- Model Definitions ---

  def build_value_model(state_dim \\ Features.state_dim(), opts \\ []) do
    d_model = Keyword.get(opts, :d_model, 128)
    num_heads = Keyword.get(opts, :num_heads, 8)
    num_layers = Keyword.get(opts, :num_layers, 3)

    global_x = Axon.input("global_x", shape: {nil, state_dim})
    ent_stats = Axon.input("ent_stats", shape: {nil, @max_e, @e_stat_dim})
    ent_embs = Axon.input("ent_embs", shape: {nil, @max_e, @emb_dim})
    ent_mask = Axon.input("ent_mask", shape: {nil, @max_e})

    {tokens, full_mask} =
      build_entity_encoder(
        global_x,
        ent_stats,
        ent_embs,
        ent_mask,
        "v2_val_enc",
        d_model,
        num_heads,
        num_layers
      )

    pooled = Axon.layer(&pool_cls_and_entities/3, [tokens, full_mask], name: "v2_val_pool")

    # Dedicated residual global-state branch preserves crisp scalar tempo/life calibration
    g_h1 =
      global_x
      |> Axon.dense(128, name: "v2_val_g1")
      |> Axon.layer_norm()
      |> Axon.activation(:silu)

    g_h2 =
      g_h1
      |> Axon.dense(128, name: "v2_val_g2")
      |> Axon.layer_norm()
      |> Axon.activation(:silu)

    g_res = Axon.add(g_h1, g_h2)

    Axon.concatenate([pooled, g_res], axis: -1)
    |> Axon.dense(d_model * 2)
    |> Axon.layer_norm()
    |> Axon.activation(:silu)
    |> Axon.dense(d_model)
    |> Axon.layer_norm()
    |> Axon.activation(:silu)
    |> Axon.dense(1)
  end

  def build_policy_model(state_dim \\ Features.state_dim(), max_k \\ @max_k, opts \\ []) do
    d_model = Keyword.get(opts, :d_model, 128)
    num_heads = Keyword.get(opts, :num_heads, 8)
    num_layers = Keyword.get(opts, :num_layers, 3)
    xattn_layers = Keyword.get(opts, :xattn_layers, 2)

    global_x = Axon.input("global_x", shape: {nil, state_dim})
    ent_stats = Axon.input("ent_stats", shape: {nil, @max_e, @e_stat_dim})
    ent_embs = Axon.input("ent_embs", shape: {nil, @max_e, @emb_dim})
    ent_mask = Axon.input("ent_mask", shape: {nil, @max_e})

    opt_struct = Axon.input("opt_struct", shape: {nil, max_k, Features.combined_dim()})
    opt_embs = Axon.input("opt_embs", shape: {nil, max_k, @emb_dim})
    opt_mask = Axon.input("opt_mask", shape: {nil, max_k})
    opt_links = Axon.input("opt_links", shape: {nil, max_k, @max_e, @link_dim})

    # 1. Multi-layer Self-Attention across [CLS, 32 visible entities]
    {ent_tokens, full_ent_mask} =
      build_entity_encoder(
        global_x,
        ent_stats,
        ent_embs,
        ent_mask,
        "v2_pol_enc",
        d_model,
        num_heads,
        num_layers
      )

    # 2. Project candidate options (structured + MiniLM option text)
    opt_s_p =
      opt_struct
      |> Axon.dense(max(96, d_model))
      |> Axon.layer_norm()
      |> Axon.activation(:silu)

    opt_e_p =
      opt_embs
      |> Axon.dense(d_model)
      |> Axon.layer_norm()
      |> Axon.activation(:silu)

    opt_h =
      Axon.concatenate([opt_s_p, opt_e_p], axis: -1)
      |> Axon.dense(d_model)
      |> Axon.layer_norm()
      |> Axon.activation(:silu)

    # 3. Link-Biased Cross-Attention: structural link bias guides heads to exact entities!
    opt_ctx =
      Enum.reduce(1..xattn_layers, opt_h, fn idx, acc ->
        link_cross_attn_block(
          acc,
          ent_tokens,
          full_ent_mask,
          opt_links,
          "v2_pol_xattn_#{idx}",
          d_model,
          num_heads
        )
      end)

    # 4. Direct Source & Target Linked-Entity Context Gather (explicit card-name-free binding!)
    linked_ctx =
      Axon.layer(&gather_linked_entities/3, [ent_tokens, opt_links], name: "v2_linked_gather")

    # 5. Set-Context pooling across competing options K
    opt_combined =
      Axon.concatenate([opt_ctx, linked_ctx, opt_s_p], axis: -1)
      |> Axon.dense(d_model * 2)
      |> Axon.layer_norm()
      |> Axon.activation(:silu)

    Axon.layer(&set_context_concat/3, [opt_combined, opt_mask], name: "v2_pol_set_ctx")
    |> Axon.dense(d_model * 2)
    |> Axon.layer_norm()
    |> Axon.activation(:silu)
    |> Axon.dense(d_model)
    |> Axon.activation(:silu)
    |> Axon.dense(1)
    |> Axon.nx(fn t -> Nx.squeeze(t, axes: [-1]) end)
  end

  def build_noul_model(in_dim \\ Features.state_dim() + 8) do
    EntityBot.build_noul_model(in_dim)
  end

  # --- Transformer Blocks ---

  defp build_entity_encoder(
         global_x,
         ent_stats,
         ent_embs,
         ent_mask,
         prefix,
         d_model,
         num_heads,
         num_layers
       ) do
    cls_tok =
      global_x
      |> Axon.dense(d_model, name: "#{prefix}_cls_proj")
      |> Axon.layer_norm()
      |> Axon.activation(:silu)
      |> Axon.nx(fn t -> Nx.new_axis(t, 1) end)

    e_emb_p =
      ent_embs
      |> Axon.dense(div(d_model * 5, 8), name: "#{prefix}_emb_proj")
      |> Axon.layer_norm()
      |> Axon.activation(:silu)

    e_stat_p =
      ent_stats
      |> Axon.dense(div(d_model, 2), name: "#{prefix}_stat_proj")
      |> Axon.layer_norm()
      |> Axon.activation(:silu)

    e_toks =
      Axon.concatenate([e_emb_p, e_stat_p], axis: -1)
      |> Axon.dense(d_model, name: "#{prefix}_tok_proj")
      |> Axon.layer_norm()
      |> Axon.activation(:silu)

    seq = Axon.concatenate([cls_tok, e_toks], axis: 1)

    full_mask =
      Axon.nx(ent_mask, fn m ->
        {b, _} = Nx.shape(m)
        ones = Nx.broadcast(1.0, {b, 1}) |> Nx.as_type(:f32)
        Nx.concatenate([ones, m], axis: 1)
      end)

    h =
      Enum.reduce(1..num_layers, seq, fn idx, acc ->
        self_attn_block(acc, full_mask, "#{prefix}_sa#{idx}", d_model, num_heads)
      end)

    {h, full_mask}
  end

  defp self_attn_block(x, mask, prefix, d_model, num_heads) do
    xn = Axon.layer_norm(x, name: "#{prefix}_ln1")
    q = Axon.dense(xn, d_model, name: "#{prefix}_q")
    k = Axon.dense(xn, d_model, name: "#{prefix}_k")
    v = Axon.dense(xn, d_model, name: "#{prefix}_v")

    attn =
      Axon.layer(&multi_head_attn/5, [q, k, v, mask],
        name: "#{prefix}_mha",
        num_heads: num_heads
      )
      |> Axon.dense(d_model, name: "#{prefix}_out")

    h1 = Axon.add(x, attn)

    ff =
      h1
      |> Axon.layer_norm(name: "#{prefix}_ln2")
      |> Axon.dense(d_model * 2, name: "#{prefix}_ff1")
      |> Axon.activation(:silu)
      |> Axon.dense(d_model, name: "#{prefix}_ff2")

    Axon.add(h1, ff)
  end

  defp link_cross_attn_block(q_in, kv_in, kv_mask, opt_links, prefix, d_model, num_heads) do
    qn = Axon.layer_norm(q_in, name: "#{prefix}_ln_q")
    kvn = Axon.layer_norm(kv_in, name: "#{prefix}_ln_kv")
    q = Axon.dense(qn, d_model, name: "#{prefix}_q")
    k = Axon.dense(kvn, d_model, name: "#{prefix}_k")
    v = Axon.dense(kvn, d_model, name: "#{prefix}_v")

    # Project {B, K, 32, 4} structural link flags -> {B, K, 32, H} per-head additive logit bias
    link_bias = Axon.dense(opt_links, num_heads, name: "#{prefix}_link_bias")

    attn =
      Axon.layer(&link_multi_head_attn/6, [q, k, v, kv_mask, link_bias],
        name: "#{prefix}_mha",
        num_heads: num_heads
      )
      |> Axon.dense(d_model, name: "#{prefix}_out")

    h1 = Axon.add(q_in, attn)

    ff =
      h1
      |> Axon.layer_norm(name: "#{prefix}_ln2")
      |> Axon.dense(d_model * 2, name: "#{prefix}_ff1")
      |> Axon.activation(:silu)
      |> Axon.dense(d_model, name: "#{prefix}_ff2")

    Axon.add(h1, ff)
  end

  defnp multi_head_attn(q, k, v, key_mask, opts) do
    num_heads = opts[:num_heads]
    {b, lq, d} = Nx.shape(q)
    {_, lk, _} = Nx.shape(k)
    dh = div(d, num_heads)

    q_h = q |> Nx.reshape({b, lq, num_heads, dh}) |> Nx.transpose(axes: [0, 2, 1, 3])
    k_h = k |> Nx.reshape({b, lk, num_heads, dh}) |> Nx.transpose(axes: [0, 2, 1, 3])
    v_h = v |> Nx.reshape({b, lk, num_heads, dh}) |> Nx.transpose(axes: [0, 2, 1, 3])

    scale = Nx.sqrt(Nx.as_type(dh, :f32))
    scores = Nx.dot(q_h, [3], [0, 1], k_h, [3], [0, 1]) / scale

    m = Nx.reshape(key_mask, {b, 1, 1, lk})
    masked_scores = Nx.select(Nx.broadcast(m > 0.5, Nx.shape(scores)), scores, -1.0e9)

    max_s = Nx.reduce_max(masked_scores, axes: [-1], keep_axes: true)
    exps = Nx.exp(masked_scores - max_s)
    weights = exps / Nx.max(Nx.sum(exps, axes: [-1], keep_axes: true), 1.0e-9)

    out_h = Nx.dot(weights, [3], [0, 1], v_h, [2], [0, 1])
    out_h |> Nx.transpose(axes: [0, 2, 1, 3]) |> Nx.reshape({b, lq, d})
  end

  defnp link_multi_head_attn(q, k, v, key_mask, link_bias_e, opts) do
    num_heads = opts[:num_heads]
    {b, lq, d} = Nx.shape(q)
    {_, lk, _} = Nx.shape(k)
    dh = div(d, num_heads)

    q_h = q |> Nx.reshape({b, lq, num_heads, dh}) |> Nx.transpose(axes: [0, 2, 1, 3])
    k_h = k |> Nx.reshape({b, lk, num_heads, dh}) |> Nx.transpose(axes: [0, 2, 1, 3])
    v_h = v |> Nx.reshape({b, lk, num_heads, dh}) |> Nx.transpose(axes: [0, 2, 1, 3])

    scale = Nx.sqrt(Nx.as_type(dh, :f32))
    scores = Nx.dot(q_h, [3], [0, 1], k_h, [3], [0, 1]) / scale

    # link_bias_e: {B, K, 32, H} -> {B, H, K, 32}, prepend 0.0 for CLS token -> {B, H, K, 33}
    lb_h = Nx.transpose(link_bias_e, axes: [0, 3, 1, 2])
    zero_cls = Nx.broadcast(0.0, {b, num_heads, lq, 1}) |> Nx.as_type(:f32)
    full_lb = Nx.concatenate([zero_cls, lb_h], axis: 3)
    biased_scores = scores + full_lb

    m = Nx.reshape(key_mask, {b, 1, 1, lk})

    masked_scores =
      Nx.select(Nx.broadcast(m > 0.5, Nx.shape(biased_scores)), biased_scores, -1.0e9)

    max_s = Nx.reduce_max(masked_scores, axes: [-1], keep_axes: true)
    exps = Nx.exp(masked_scores - max_s)
    weights = exps / Nx.max(Nx.sum(exps, axes: [-1], keep_axes: true), 1.0e-9)

    out_h = Nx.dot(weights, [3], [0, 1], v_h, [2], [0, 1])
    out_h |> Nx.transpose(axes: [0, 2, 1, 3]) |> Nx.reshape({b, lq, d})
  end

  defnp gather_linked_entities(ent_tokens, opt_links, _opts) do
    # ent_tokens: {B, 33, D} (0 = CLS, 1..32 = entities), opt_links: {B, K, 32, 4}
    ents = Nx.slice_along_axis(ent_tokens, 1, @max_e, axis: 1)

    src_w = Nx.slice_along_axis(opt_links, 1, 1, axis: 3) |> Nx.squeeze(axes: [3])
    tgt_w = Nx.slice_along_axis(opt_links, 2, 1, axis: 3) |> Nx.squeeze(axes: [3])

    src_norm = src_w / Nx.max(Nx.sum(src_w, axes: [-1], keep_axes: true), 1.0)
    tgt_norm = tgt_w / Nx.max(Nx.sum(tgt_w, axes: [-1], keep_axes: true), 1.0)

    src_ctx = Nx.dot(src_norm, [2], [0], ents, [1], [0])
    tgt_ctx = Nx.dot(tgt_norm, [2], [0], ents, [1], [0])
    Nx.concatenate([src_ctx, tgt_ctx], axis: -1)
  end

  defnp pool_cls_and_entities(tokens, full_mask, _opts) do
    cls = Nx.slice_along_axis(tokens, 0, 1, axis: 1) |> Nx.squeeze(axes: [1])
    ents = Nx.slice_along_axis(tokens, 1, @max_e, axis: 1)
    emask = Nx.slice_along_axis(full_mask, 1, @max_e, axis: 1)

    m3 = Nx.new_axis(emask, -1)
    denom = Nx.max(Nx.sum(m3, axes: [1]), 1.0)
    mean_e = Nx.sum(ents * m3, axes: [1]) / denom

    neg_inf = Nx.broadcast(-1.0e9, Nx.shape(ents))
    masked_max = Nx.select(Nx.broadcast(m3 > 0.5, Nx.shape(ents)), ents, neg_inf)
    has_any = Nx.sum(m3, axes: [1]) > 0.5
    raw_max = Nx.reduce_max(masked_max, axes: [1])
    max_e = Nx.select(Nx.broadcast(has_any, Nx.shape(raw_max)), raw_max, 0.0)

    Nx.concatenate([cls, mean_e, max_e], axis: -1)
  end

  defnp set_context_concat(h, mask, _opts) do
    m3 = Nx.new_axis(mask, -1)
    denom = Nx.max(Nx.sum(m3, axes: [1], keep_axes: true), 1.0)
    mean_h = Nx.sum(h * m3, axes: [1], keep_axes: true) / denom

    neg_inf = Nx.broadcast(-1.0e9, Nx.shape(h))
    masked = Nx.select(Nx.broadcast(m3 > 0.5, Nx.shape(h)), h, neg_inf)
    max_h = Nx.reduce_max(masked, axes: [1], keep_axes: true)

    Nx.concatenate([h, h - Nx.broadcast(mean_h, Nx.shape(h)), Nx.broadcast(max_h, Nx.shape(h))],
      axis: -1
    )
  end

  defnp unpack_links_u8(u8_masks) do
    # u8_masks: {B, K, 32} (:u8) -> {B, K, 32, 4} (:f32)
    b0 = Nx.as_type(Nx.bitwise_and(u8_masks, 1) > 0, :f32)
    b1 = Nx.as_type(Nx.bitwise_and(u8_masks, 2) > 0, :f32)
    b2 = Nx.as_type(Nx.bitwise_and(u8_masks, 4) > 0, :f32)
    b3 = Nx.as_type(Nx.bitwise_and(u8_masks, 8) > 0, :f32)
    Nx.stack([b0, b1, b2, b3], axis: -1)
  end

  # --- Low-RAM Streaming Chunk Trainer (`~3.5 GiB` peak RAM, `<1.5 GiB` VRAM) ---

  @doc """
  Streams multiple `entity_version: :v2` dataset `.etf` chunk files one at a time,
  packing all tensors into compact `Nx.BinaryBackend` binaries (`opt_links` stored
  as 1-byte `:u8` bitmasks = 16× smaller host RAM!) and training Rung 7 Value,
  Structurally-Linked Policy, and Noul networks cleanly on CUDA GPU or CPU.
  """
  def train_from_chunks(encoder, chunk_specs, val_path, opts \\ []) when is_list(chunk_specs) do
    digest = Preme.CardStore.snapshot_digest(Keyword.fetch!(opts, :card_store))
    val_epochs = Keyword.get(opts, :value_epochs, 10)
    pol_epochs = Keyword.get(opts, :policy_epochs, 14)
    noul_epochs = Keyword.get(opts, :noul_epochs, 16)
    batch_size = Keyword.get(opts, :batch_size, 256)
    d_model = Keyword.get(opts, :d_model, 128)
    num_heads = Keyword.get(opts, :num_heads, 8)
    num_layers = Keyword.get(opts, :num_layers, 3)
    xattn_layers = Keyword.get(opts, :xattn_layers, 2)
    val_lr = Keyword.get(opts, :value_lr, 8.0e-4)
    pol_lr = Keyword.get(opts, :policy_lr, 1.0e-3)
    val_decay = Keyword.get(opts, :value_decay, 2.5e-2)
    pol_decay = Keyword.get(opts, :policy_decay, 1.5e-2)
    label_smoothing = Keyword.get(opts, :label_smoothing, 0.04)
    vocab_cache_path = Keyword.get(opts, :vocab_cache_path)
    init_bundle = Keyword.get(opts, :init_bundle)
    reset_noul? = Keyword.get(opts, :reset_noul?, false)

    arch = [
      d_model: d_model,
      num_heads: num_heads,
      num_layers: num_layers,
      xattn_layers: xattn_layers
    ]

    IO.puts(
      "\n[EntityLinkBot Rung 7 d=#{d_model} h=#{num_heads} L=#{num_layers}+#{xattn_layers}] Pass 1: scanning vocab & scalers across #{length(chunk_specs)} chunks..."
    )

    val_ds = PremeMl.Dataset.load!(val_path, digest)

    {ent_set, opt_set, s_sample, o_sample, n_tr_all} =
      Enum.reduce(
        chunk_specs,
        {MapSet.new(), MapSet.new(), [], [], []},
        fn spec, {es, os, ss, ors, ns} ->
          ds = PremeMl.Dataset.load!(spec.path, digest)
          vs = chunk_value_rows(ds, spec)
          ps = chunk_policy_rows(ds, spec)

          es2 =
            Enum.reduce(vs, es, fn x, acc -> Enum.reduce(x.e_texts, acc, &MapSet.put(&2, &1)) end)

          es3 =
            Enum.reduce(ps, es2, fn x, acc -> Enum.reduce(x.e_texts, acc, &MapSet.put(&2, &1)) end)

          os2 =
            Enum.reduce(ps, os, fn x, acc ->
              Enum.reduce(x.opt_texts, acc, &MapSet.put(&2, &1))
            end)

          ss2 =
            if length(ss) < 16_000, do: Enum.take(Enum.map(vs, & &1.s_vec), 3_500) ++ ss, else: ss

          ors2 =
            if length(ors) < 30_000,
              do: Enum.flat_map(Enum.take(ps, 1_500), & &1.opt_rows) ++ ors,
              else: ors

          ns2 =
            if Map.get(spec, :include_noul?, true),
              do: (Map.get(ds, :noul_train, []) || []) ++ ns,
              else: ns

          :erlang.garbage_collect()
          {es3, os2, ss2, ors2, ns2}
        end
      )

    ent_set =
      Enum.reduce(val_ds.entity_value_val ++ val_ds.entity_policy_val, ent_set, fn x, acc ->
        Enum.reduce(x.e_texts, acc, &MapSet.put(&2, &1))
      end)

    opt_set =
      Enum.reduce(val_ds.entity_policy_val, opt_set, fn x, acc ->
        Enum.reduce(x.opt_texts, acc, &MapSet.put(&2, &1))
      end)

    {ent_vocab, ent_table} =
      encode_vocab_cached(encoder, MapSet.to_list(ent_set), vocab_cache_path)

    {opt_vocab, opt_table} =
      encode_vocab_cached(encoder, MapSet.to_list(opt_set), vocab_cache_path)

    s_scaler =
      if init_bundle,
        do: init_bundle.value.state_scaler,
        else: fit_scaler(pack_2d_f32_host(s_sample, length(s_sample), Features.state_dim()))

    o_scaler =
      if init_bundle,
        do: init_bundle.policy.opt_scaler,
        else: fit_scaler(pack_2d_f32_host(o_sample, length(o_sample), Features.combined_dim()))

    val_v_packed = pack_value_examples(val_ds.entity_value_val, s_scaler, ent_vocab)

    val_p_packed =
      pack_policy_examples(val_ds.entity_policy_val, s_scaler, o_scaler, ent_vocab, opt_vocab)

    val_nouls = val_ds.noul_val
    :erlang.garbage_collect()

    # Pass 2: Value Network
    {v_params, v_metrics} =
      if val_epochs > 0 do
        IO.puts("[EntityLinkBot] Pass 2: streaming & packing Value chunks...")

        v_parts =
          Enum.flat_map(chunk_specs, fn spec ->
            ds = PremeMl.Dataset.load!(spec.path, digest)
            rows = chunk_value_rows(ds, spec)
            p = if rows == [], do: [], else: [pack_value_examples(rows, s_scaler, ent_vocab)]
            :erlang.garbage_collect()
            p
          end)

        tr_v_packed = concat_packed_value(v_parts)
        :erlang.garbage_collect()

        train_value_packed(
          tr_v_packed,
          val_v_packed,
          ent_table,
          val_epochs,
          batch_size,
          arch,
          if(init_bundle, do: init_bundle.value.params, else: nil),
          val_lr,
          val_decay,
          label_smoothing
        )
      else
        {init_bundle.value.params, init_bundle.metrics.value}
      end

    :erlang.garbage_collect()

    # Pass 3: Structurally-Linked Policy Network
    {p_params, p_metrics} =
      if pol_epochs > 0 do
        IO.puts(
          "[EntityLinkBot] Pass 3: streaming & packing Structurally-Linked Policy chunks..."
        )

        p_parts =
          Enum.flat_map(chunk_specs, fn spec ->
            if Map.get(spec, :include_policy?, true) do
              ds = PremeMl.Dataset.load!(spec.path, digest)
              rows = chunk_policy_rows(ds, spec)

              p =
                if rows == [],
                  do: [],
                  else: [pack_policy_examples(rows, s_scaler, o_scaler, ent_vocab, opt_vocab)]

              :erlang.garbage_collect()
              p
            else
              []
            end
          end)

        tr_p_packed = concat_packed_policy(p_parts)
        :erlang.garbage_collect()

        train_policy_packed(
          tr_p_packed,
          val_p_packed,
          ent_table,
          opt_table,
          pol_epochs,
          batch_size,
          arch,
          if(init_bundle, do: init_bundle.policy.params, else: nil),
          pol_lr,
          pol_decay
        )
      else
        {init_bundle.policy.params, init_bundle.metrics.policy}
      end

    :erlang.garbage_collect()

    # Pass 4: Noul Head
    {n_params, n_scaler, n_metrics} =
      if noul_epochs > 0 and n_tr_all != [] and val_nouls != [] do
        IO.puts(
          "[EntityLinkBot] Pass 4: Training Binary (noul) MLP (#{noul_epochs} epochs, #{length(n_tr_all)} train)..."
        )

        init_noul = if init_bundle && not reset_noul?, do: init_bundle.noul, else: nil
        train_noul(n_tr_all, val_nouls, noul_epochs, 128, init_noul)
      else
        {init_bundle.noul.params, init_bundle.noul.scaler, init_bundle.metrics.noul}
      end

    %{
      kind: :entity_link_v1,
      arch: arch,
      max_e: @max_e,
      e_stat_dim: @e_stat_dim,
      max_k: @max_k,
      link_dim: @link_dim,
      value: %{params: v_params, state_scaler: s_scaler},
      policy: %{params: p_params, state_scaler: s_scaler, opt_scaler: o_scaler},
      noul: %{params: n_params, scaler: n_scaler},
      metrics: %{value: v_metrics, policy: p_metrics, noul: n_metrics}
    }
  end

  def save!(bundle, path), do: EntityBot.save!(bundle, path)
  def load!(path), do: EntityBot.load!(path)

  # --- Live Compiled Runtime & Batched Inference ---

  def compile_runtime(bundle, encoder) do
    arch = Map.get(bundle, :arch, d_model: 128, num_heads: 8, num_layers: 3, xattn_layers: 2)
    {_vi, val_pred} = Axon.build(build_value_model(Features.state_dim(), arch), compiler: EXLA)

    {_pi, pol_pred} =
      Axon.build(build_policy_model(Features.state_dim(), bundle.max_k, arch), compiler: EXLA)

    {_ni, noul_pred} = Axon.build(build_noul_model(), compiler: EXLA)

    %{
      bundle: bundle,
      encoder: encoder,
      val_pred: val_pred,
      pol_pred: pol_pred,
      noul_pred: noul_pred
    }
  end

  def predict_value(rt, proj, viewer_id) do
    [p] = predict_value_projs_batch(rt, [{proj, viewer_id}])
    p
  end

  def predict_value_projs_batch(
        %{bundle: %{value: vm}, encoder: enc, val_pred: pred_fn},
        proj_viewer_pairs
      )
      when is_list(proj_viewer_pairs) do
    pad_to = 16
    zero_s = List.duplicate(0.0, Features.state_dim())
    zero_es = List.duplicate(List.duplicate(0.0, @e_stat_dim), @max_e)
    zero_ee = List.duplicate(List.duplicate(0.0, @emb_dim), @max_e)
    zero_em = List.duplicate(0.0, @max_e)

    extracted =
      Enum.map(proj_viewer_pairs, fn {proj, vid} ->
        s_vec = Features.state_features(proj, vid)
        {e_stats, e_texts, _names, _ztags} = EntityFeatures.extract_entities_v2(proj, vid)
        {s_vec, e_stats, e_texts}
      end)

    all_texts = extracted |> Enum.flat_map(&elem(&1, 2)) |> Enum.uniq()
    if all_texts != [], do: _ = BumblebeeBot.encode_texts(enc, all_texts)

    extracted
    |> Enum.chunk_every(pad_to)
    |> Enum.flat_map(fn chunk ->
      k = length(chunk)
      pad_n = pad_to - k

      {gs_l, es_l, ee_l, em_l} =
        Enum.reduce(chunk, {[], [], [], []}, fn {s_vec, e_stats, e_texts}, {ga, esa, eea, ema} ->
          std_s = standardize_vec(s_vec, vm.state_scaler)
          {es_p, ee_p, em_p} = pad_entities_live(enc, e_stats, e_texts)
          {[std_s | ga], [es_p | esa], [ee_p | eea], [em_p | ema]}
        end)

      inputs = %{
        "global_x" =>
          pack_2d_f32(
            Enum.reverse(gs_l) ++ List.duplicate(zero_s, pad_n),
            pad_to,
            Features.state_dim()
          ),
        "ent_stats" =>
          pack_3d_f32(
            Enum.reverse(es_l) ++ List.duplicate(zero_es, pad_n),
            pad_to,
            @max_e,
            @e_stat_dim
          ),
        "ent_embs" =>
          pack_3d_f32(
            Enum.reverse(ee_l) ++ List.duplicate(zero_ee, pad_n),
            pad_to,
            @max_e,
            @emb_dim
          ),
        "ent_mask" =>
          pack_2d_f32(Enum.reverse(em_l) ++ List.duplicate(zero_em, pad_n), pad_to, @max_e)
      }

      pred_fn.(vm.params, inputs)
      |> Nx.squeeze(axes: [-1])
      |> Nx.to_flat_list()
      |> Enum.take(k)
      |> Enum.map(&sigmoid/1)
    end)
  end

  def scorer(runtime) do
    fn req ->
      proj = req.proj || %{}
      viewer_id = Map.get(proj, :viewer_id, "seat1")
      kind = req.kind || :priority

      answers =
        Map.new(req.questions, fn {qk, q} ->
          case q["type"] do
            "choice" ->
              crit = q["criteria"] || %{}
              pairs = crit |> Enum.sort_by(&elem(&1, 0))
              keys = Enum.map(pairs, &elem(&1, 0))
              texts = Enum.map(pairs, &elem(&1, 1))
              probs = score_choice(runtime, proj, viewer_id, kind, texts)
              {qk, %{"probabilities" => Enum.zip(keys, probs) |> Map.new()}}

            "noul" ->
              p = score_noul(runtime, proj, viewer_id, kind, Map.get(q, "instructions", ""))
              {qk, %{"noul" => p}}

            "score" ->
              p = score_noul(runtime, proj, viewer_id, kind, Map.get(q, "instructions", ""))
              {qk, %{"score" => PremeMl.prob_to_score(p)}}
          end
        end)

      {:ok, answers}
    end
  end

  def score_choice(
        %{bundle: %{policy: pm, max_k: max_k}, encoder: enc, pol_pred: pred_fn},
        proj,
        viewer_id,
        kind,
        opt_texts
      ) do
    n_opts = length(opt_texts)

    cond do
      n_opts == 0 ->
        []

      n_opts == 1 ->
        [1.0]

      true ->
        {s_vec, rows} = Features.featurize_options(proj, viewer_id, kind, opt_texts)

        {e_stats, e_texts, safe_names, zone_tags, ids} =
          EntityFeatures.indexed_entities(proj, viewer_id)

        sparse_links =
          EntityFeatures.indexed_links(
            opt_texts,
            safe_names,
            zone_tags,
            ids,
            max_k
          )

        all_txts = Enum.uniq(e_texts ++ Enum.take(opt_texts, max_k))
        if all_txts != [], do: _ = BumblebeeBot.encode_texts(enc, all_txts)

        std_s = standardize_vec(s_vec, pm.state_scaler)
        {es_pad, ee_pad, em_pad} = pad_entities_live(enc, e_stats, e_texts)

        k_eff = min(n_opts, max_k)
        c_dim = Features.combined_dim()
        zero_row = List.duplicate(0.0, c_dim)
        zero_emb = List.duplicate(0.0, @emb_dim)

        opt_s_pad =
          (rows |> Enum.take(k_eff) |> Enum.map(&standardize_vec(&1, pm.opt_scaler))) ++
            List.duplicate(zero_row, max_k - k_eff)

        opt_e_pad =
          (opt_texts
           |> Enum.take(k_eff)
           |> then(fn ts -> if ts == [], do: [], else: BumblebeeBot.encode_texts(enc, ts) end)) ++
            List.duplicate(zero_emb, max_k - k_eff)

        opt_m_pad = List.duplicate(1.0, k_eff) ++ List.duplicate(0.0, max_k - k_eff)
        links_dense = build_dense_links_tensor(sparse_links, max_k, @max_e)

        inputs = %{
          "global_x" => pack_2d_f32([std_s], 1, Features.state_dim()),
          "ent_stats" => pack_3d_f32([es_pad], 1, @max_e, @e_stat_dim),
          "ent_embs" => pack_3d_f32([ee_pad], 1, @max_e, @emb_dim),
          "ent_mask" => pack_2d_f32([em_pad], 1, @max_e),
          "opt_struct" => pack_3d_f32([opt_s_pad], 1, max_k, c_dim),
          "opt_embs" => pack_3d_f32([opt_e_pad], 1, max_k, @emb_dim),
          "opt_mask" => pack_2d_f32([opt_m_pad], 1, max_k),
          "opt_links" => links_dense
        }

        logits = pred_fn.(pm.params, inputs) |> Nx.to_flat_list() |> Enum.take(k_eff)
        probs_k = softmax_list(logits)

        if n_opts > max_k do
          tail = n_opts - max_k
          eps = 1.0e-4
          scale = 1.0 - tail * eps
          Enum.map(probs_k, &(&1 * scale)) ++ List.duplicate(eps, tail)
        else
          probs_k
        end
    end
  end

  def score_noul(%{bundle: %{noul: nm}, noul_pred: pred_fn}, proj, viewer_id, kind, q_text) do
    vec = Features.noul_features(proj, viewer_id, kind, q_text)
    std = standardize_vec(vec, nm.scaler)
    x = pack_2d_f32([std], 1, length(std))
    pred_fn.(nm.params, x) |> Nx.squeeze() |> Nx.to_number() |> sigmoid()
  end

  # --- Training Loops (EXLA GPU + Host BinaryBackend Packing) ---

  defp train_value_packed(
         {tr_g, tr_es, tr_ei, tr_em, tr_y, tr_w},
         {va_g, va_es, va_ei, va_em, va_y_t, _va_w},
         ent_table,
         epochs,
         batch_size,
         arch,
         init_params_opt,
         lr,
         weight_decay,
         label_smoothing
       ) do
    n = elem(Nx.shape(tr_g), 0)
    nv = elem(Nx.shape(va_g), 0)
    va_y = Nx.to_flat_list(va_y_t)
    ent_dev = Nx.backend_transfer(ent_table)

    model = build_value_model(Features.state_dim(), arch)
    {init_fn, pred_fn} = Axon.build(model, compiler: EXLA)

    bs = min(batch_size, n)
    num_batches = max(div(n, bs), 1)
    lr_sched = Polaris.Schedules.cosine_decay(lr, decay_steps: epochs * num_batches, alpha: 0.08)

    {opt_init, opt_update} =
      Polaris.Optimizers.adamw(learning_rate: lr_sched, decay: weight_decay)

    init_params =
      if init_params_opt do
        init_params_opt
      else
        init_fn.(
          %{
            "global_x" => Nx.broadcast(0.0, {bs, Features.state_dim()}) |> Nx.as_type(:f32),
            "ent_stats" => Nx.broadcast(0.0, {bs, @max_e, @e_stat_dim}) |> Nx.as_type(:f32),
            "ent_embs" => Nx.broadcast(0.0, {bs, @max_e, @emb_dim}) |> Nx.as_type(:f32),
            "ent_mask" => Nx.broadcast(1.0, {bs, @max_e}) |> Nx.as_type(:f32)
          },
          Axon.ModelState.empty()
        )
      end

    opt_state = opt_init.(init_params)

    step_fn =
      EXLA.jit(fn params, ost, etbl, gx, es, ei, em, yb, wb ->
        ee = Nx.take(etbl, ei, axis: 0)
        yb_s = Nx.add(Nx.multiply(yb, 1.0 - 2.0 * label_smoothing), label_smoothing)

        {loss, grads} =
          Nx.Defn.value_and_grad(params, fn p ->
            logits =
              pred_fn.(p, %{
                "global_x" => gx,
                "ent_stats" => es,
                "ent_embs" => ee,
                "ent_mask" => em
              })

            bce_weighted(logits, yb_s, wb)
          end)

        {updates, new_ost} = opt_update.(grads, ost, params)
        {Polaris.Updates.apply_updates(updates, params), new_ost, loss}
      end)

    eval_fn =
      EXLA.jit(fn params, etbl, gx, es, ei, em ->
        ee = Nx.take(etbl, ei, axis: 0)

        pred_fn.(params, %{
          "global_x" => gx,
          "ent_stats" => es,
          "ent_embs" => ee,
          "ent_mask" => em
        })
        |> Nx.squeeze(axes: [-1])
      end)

    IO.puts(
      "[EntityLinkBot] Training Value Network (#{epochs} epochs, #{n} train / #{nv} val)..."
    )

    {best_params, best_metrics} =
      Enum.reduce(
        1..epochs,
        {init_params, opt_state, init_params, %{logloss: 99.0, acc: 0.0, brier: 1.0, n: nv}},
        fn ep, {params, ost, bp, bm} ->
          batches = Enum.shuffle(0..(n - 1)) |> Enum.chunk_every(bs, bs, :discard)

          {params, ost, loss_sum} =
            batches
            |> Enum.with_index()
            |> Enum.reduce({params, ost, 0.0}, fn {b_idxs, b}, {p, o, ls} ->
              {p2, o2, l} =
                step_fn.(
                  p,
                  o,
                  ent_dev,
                  gather_host_rows(tr_g, b_idxs),
                  gather_host_rows(tr_es, b_idxs),
                  gather_host_rows(tr_ei, b_idxs),
                  gather_host_rows(tr_em, b_idxs),
                  gather_host_rows(tr_y, b_idxs),
                  gather_host_rows(tr_w, b_idxs)
                )

              if rem(b, 20) == 19, do: :erlang.garbage_collect()
              {p2, o2, ls + Nx.to_number(l)}
            end)

          :erlang.garbage_collect()

          val_logits =
            0..(nv - 1)
            |> Enum.chunk_every(256)
            |> Enum.flat_map(fn idxs ->
              eval_fn.(
                params,
                ent_dev,
                gather_host_rows(va_g, idxs),
                gather_host_rows(va_es, idxs),
                gather_host_rows(va_ei, idxs),
                gather_host_rows(va_em, idxs)
              )
              |> Nx.to_flat_list()
            end)

          m = binary_metrics(Enum.zip(Enum.map(val_logits, &sigmoid/1), va_y))

          IO.puts(
            "    [v2 val ep #{ep}/#{epochs}] tr_bce=#{Float.round(loss_sum / max(length(batches), 1), 4)} | " <>
              "val_acc=#{Float.round(m.acc * 100, 2)}% | brier=#{Float.round(m.brier, 4)} | ll=#{Float.round(m.logloss, 4)}"
          )

          if m.logloss < bm.logloss, do: {params, ost, params, m}, else: {params, ost, bp, bm}
        end
      )
      |> then(fn {_p, _o, bp, bm} -> {bp, bm} end)

    {best_params, best_metrics}
  end

  defp train_policy_packed(
         {tr_g, tr_es, tr_ei, tr_em, tr_os, tr_oi, tr_om, tr_lk, tr_p, tr_w},
         {va_g, va_es, va_ei, va_em, va_os, va_oi, va_om, va_lk, va_p, _va_w},
         ent_table,
         opt_table,
         epochs,
         batch_size,
         arch,
         init_params_opt,
         lr,
         weight_decay
       ) do
    n = elem(Nx.shape(tr_g), 0)
    nv = elem(Nx.shape(va_g), 0)
    ent_dev = Nx.backend_transfer(ent_table)
    opt_dev = Nx.backend_transfer(opt_table)

    model = build_policy_model(Features.state_dim(), @max_k, arch)
    {init_fn, pred_fn} = Axon.build(model, compiler: EXLA)

    bs = min(batch_size, n)
    num_batches = max(div(n, bs), 1)
    lr_sched = Polaris.Schedules.cosine_decay(lr, decay_steps: epochs * num_batches, alpha: 0.08)

    {opt_init, opt_update} =
      Polaris.Optimizers.adamw(learning_rate: lr_sched, decay: weight_decay)

    init_params =
      if init_params_opt do
        init_params_opt
      else
        init_fn.(
          %{
            "global_x" => Nx.broadcast(0.0, {bs, Features.state_dim()}) |> Nx.as_type(:f32),
            "ent_stats" => Nx.broadcast(0.0, {bs, @max_e, @e_stat_dim}) |> Nx.as_type(:f32),
            "ent_embs" => Nx.broadcast(0.0, {bs, @max_e, @emb_dim}) |> Nx.as_type(:f32),
            "ent_mask" => Nx.broadcast(1.0, {bs, @max_e}) |> Nx.as_type(:f32),
            "opt_struct" =>
              Nx.broadcast(0.0, {bs, @max_k, Features.combined_dim()}) |> Nx.as_type(:f32),
            "opt_embs" => Nx.broadcast(0.0, {bs, @max_k, @emb_dim}) |> Nx.as_type(:f32),
            "opt_mask" => Nx.broadcast(1.0, {bs, @max_k}) |> Nx.as_type(:f32),
            "opt_links" => Nx.broadcast(0.0, {bs, @max_k, @max_e, @link_dim}) |> Nx.as_type(:f32)
          },
          Axon.ModelState.empty()
        )
      end

    opt_state = opt_init.(init_params)

    step_fn =
      EXLA.jit(fn params, ost, etbl, otbl, gx, es, ei, em, os, oi, om, lk_u8, pb, wb ->
        ee = Nx.take(etbl, ei, axis: 0)
        oe = Nx.take(otbl, oi, axis: 0)
        lk = unpack_links_u8(lk_u8)

        {loss, grads} =
          Nx.Defn.value_and_grad(params, fn p ->
            logits =
              pred_fn.(p, %{
                "global_x" => gx,
                "ent_stats" => es,
                "ent_embs" => ee,
                "ent_mask" => em,
                "opt_struct" => os,
                "opt_embs" => oe,
                "opt_mask" => om,
                "opt_links" => lk
              })

            masked_soft_ce(logits, om, pb, wb)
          end)

        {updates, new_ost} = opt_update.(grads, ost, params)
        {Polaris.Updates.apply_updates(updates, params), new_ost, loss}
      end)

    eval_fn =
      EXLA.jit(fn params, etbl, otbl, gx, es, ei, em, os, oi, om, lk_u8, pb ->
        ee = Nx.take(etbl, ei, axis: 0)
        oe = Nx.take(otbl, oi, axis: 0)
        lk = unpack_links_u8(lk_u8)

        logits =
          pred_fn.(params, %{
            "global_x" => gx,
            "ent_stats" => es,
            "ent_embs" => ee,
            "ent_mask" => em,
            "opt_struct" => os,
            "opt_embs" => oe,
            "opt_mask" => om,
            "opt_links" => lk
          })

        eval_policy_sums(logits, om, pb)
      end)

    IO.puts(
      "[EntityLinkBot] Training Structurally-Linked Policy (#{epochs} epochs, #{n} train / #{nv} val)..."
    )

    {best_params, best_metrics} =
      Enum.reduce(
        1..epochs,
        {init_params, opt_state, init_params, %{kl: 99.0, top1: 0.0, n: nv}},
        fn ep, {params, ost, bp, bm} ->
          batches = Enum.shuffle(0..(n - 1)) |> Enum.chunk_every(bs, bs, :discard)

          {params, ost, loss_sum} =
            batches
            |> Enum.with_index()
            |> Enum.reduce({params, ost, 0.0}, fn {b_idxs, b}, {p, o, ls} ->
              {p2, o2, l} =
                step_fn.(
                  p,
                  o,
                  ent_dev,
                  opt_dev,
                  gather_host_rows(tr_g, b_idxs),
                  gather_host_rows(tr_es, b_idxs),
                  gather_host_rows(tr_ei, b_idxs),
                  gather_host_rows(tr_em, b_idxs),
                  gather_host_rows(tr_os, b_idxs),
                  gather_host_rows(tr_oi, b_idxs),
                  gather_host_rows(tr_om, b_idxs),
                  gather_host_rows(tr_lk, b_idxs),
                  gather_host_rows(tr_p, b_idxs),
                  gather_host_rows(tr_w, b_idxs)
                )

              if rem(b, 20) == 19, do: :erlang.garbage_collect()
              {p2, o2, ls + Nx.to_number(l)}
            end)

          :erlang.garbage_collect()

          {kl_s, t1_s} =
            0..(nv - 1)
            |> Enum.chunk_every(256)
            |> Enum.reduce({0.0, 0.0}, fn idxs, {ka, ta} ->
              {klt, t1t} =
                eval_fn.(
                  params,
                  ent_dev,
                  opt_dev,
                  gather_host_rows(va_g, idxs),
                  gather_host_rows(va_es, idxs),
                  gather_host_rows(va_ei, idxs),
                  gather_host_rows(va_em, idxs),
                  gather_host_rows(va_os, idxs),
                  gather_host_rows(va_oi, idxs),
                  gather_host_rows(va_om, idxs),
                  gather_host_rows(va_lk, idxs),
                  gather_host_rows(va_p, idxs)
                )

              {ka + Nx.to_number(klt), ta + Nx.to_number(t1t)}
            end)

          m = %{kl: kl_s / max(nv, 1), top1: t1_s / max(nv, 1), n: nv}

          IO.puts(
            "    [v2 pol ep #{ep}/#{epochs}] tr_ce=#{Float.round(loss_sum / max(length(batches), 1), 4)} | " <>
              "val_top1=#{Float.round(m.top1 * 100, 2)}% | val_kl=#{Float.round(m.kl, 4)}"
          )

          if m.kl < bm.kl, do: {params, ost, params, m}, else: {params, ost, bp, bm}
        end
      )
      |> then(fn {_p, _o, bp, bm} -> {bp, bm} end)

    {best_params, best_metrics}
  end

  defp train_noul(train_ns, val_ns, epochs, batch_size, init_nm) do
    in_dim = length(hd(train_ns).vec)
    n = length(train_ns)
    nv = length(val_ns)

    x_tr_raw = pack_2d_f32_host(Enum.map(train_ns, & &1.vec), n, in_dim)
    y_tr = pack_2d_f32_host(Enum.map(train_ns, &[&1.prob]), n, 1)
    x_va_raw = pack_2d_f32_host(Enum.map(val_ns, & &1.vec), nv, in_dim)
    y_va = Enum.map(val_ns, &if(&1.prob >= 0.5, do: 1.0, else: 0.0))

    scaler = if init_nm, do: init_nm.scaler, else: fit_scaler(x_tr_raw)
    x_tr = apply_scaler_host(x_tr_raw, scaler)
    x_va = apply_scaler_host(x_va_raw, scaler)

    model = build_noul_model(in_dim)
    {init_fn, pred_fn} = Axon.build(model, compiler: EXLA)
    {opt_init, opt_update} = Polaris.Optimizers.adamw(learning_rate: 1.5e-3, decay: 5.0e-3)
    bs = min(batch_size, n)

    init_params =
      if init_nm,
        do: init_nm.params,
        else: init_fn.(Nx.slice_along_axis(x_tr, 0, bs, axis: 0), Axon.ModelState.empty())

    opt_state = opt_init.(init_params)

    step_fn =
      EXLA.jit(fn params, ost, xb, yb ->
        {loss, grads} =
          Nx.Defn.value_and_grad(params, fn p ->
            bce_weighted(pred_fn.(p, xb), yb, Nx.broadcast(1.0, {elem(Nx.shape(yb), 0)}))
          end)

        {updates, new_ost} = opt_update.(grads, ost, params)
        {Polaris.Updates.apply_updates(updates, params), new_ost, loss}
      end)

    {best_params, best_metrics} =
      Enum.reduce(1..epochs, {init_params, opt_state, init_params, %{logloss: 99.0}}, fn _ep,
                                                                                         {p, o,
                                                                                          bp, bm} ->
        batches = Enum.shuffle(0..(n - 1)) |> Enum.chunk_every(bs, bs, :discard)

        {p, o} =
          Enum.reduce(batches, {p, o}, fn b_idxs, {pp, oo} ->
            {p2, o2, _} =
              step_fn.(pp, oo, gather_host_rows(x_tr, b_idxs), gather_host_rows(y_tr, b_idxs))

            {p2, o2}
          end)

        vl = pred_fn.(p, x_va) |> Nx.squeeze(axes: [-1]) |> Nx.to_flat_list()
        m = binary_metrics(Enum.zip(Enum.map(vl, &sigmoid/1), y_va))
        if m.logloss < bm.logloss, do: {p, o, p, m}, else: {p, o, bp, bm}
      end)
      |> then(fn {_p, _o, bp, bm} -> {bp, bm} end)

    IO.puts(
      "  EntityLink Noul val: acc=#{Float.round(best_metrics.acc * 100, 2)}% | brier=#{Float.round(best_metrics.brier, 4)} (N=#{nv})"
    )

    {best_params, scaler, best_metrics}
  end

  # --- Loss / Metric Defns ---

  defnp bce_weighted(logits, targets, weights) do
    z = Nx.squeeze(logits, axes: [-1])
    y = Nx.squeeze(targets, axes: [-1])
    per_ex = Nx.max(z, 0.0) - z * y + Nx.log1p(Nx.exp(-Nx.abs(z)))
    Nx.sum(per_ex * weights) / Nx.max(Nx.sum(weights), 1.0e-6)
  end

  defnp masked_soft_ce(logits, mask, target_probs, weights) do
    masked = Nx.select(mask > 0.5, logits, -1.0e9)
    max_l = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
    shifted = masked - max_l
    log_z = Nx.log(Nx.sum(Nx.exp(shifted) * mask, axes: [-1], keep_axes: true) + 1.0e-9)
    log_p = shifted - log_z
    ce_per = -Nx.sum(target_probs * log_p * mask, axes: [-1])
    Nx.sum(ce_per * weights) / Nx.max(Nx.sum(weights), 1.0e-6)
  end

  defnp eval_policy_sums(logits, mask, target_probs) do
    masked = Nx.select(mask > 0.5, logits, -1.0e9)
    max_l = Nx.reduce_max(masked, axes: [-1], keep_axes: true)
    shifted = masked - max_l
    log_z = Nx.log(Nx.sum(Nx.exp(shifted) * mask, axes: [-1], keep_axes: true) + 1.0e-9)
    log_p = shifted - log_z

    safe_t = Nx.max(target_probs, 1.0e-9)
    kl_per = Nx.sum(target_probs * (Nx.log(safe_t) - log_p) * mask, axes: [-1])

    pred_top = Nx.argmax(masked, axis: -1)
    tgt_top = Nx.argmax(Nx.select(mask > 0.5, target_probs, -1.0), axis: -1)
    top1_sum = Nx.sum(Nx.as_type(pred_top == tgt_top, :f32))
    {Nx.sum(kl_per), top1_sum}
  end

  # --- Packing & Streaming Helpers (Host Nx.BinaryBackend -> Low RAM) ---

  defp chunk_value_rows(ds, spec) do
    w = Map.get(spec, :value_weight, 1.0)
    base = Map.get(ds, :entity_value_train, []) || []

    rows =
      if Map.get(spec, :include_val_in_train?, false),
        do: base ++ (Map.get(ds, :entity_value_val, []) || []),
        else: base

    Enum.map(rows, fn r -> Map.put(r, :weight, Map.get(r, :weight, 1.0) * w) end)
  end

  defp chunk_policy_rows(ds, spec) do
    ww = Map.get(spec, :policy_win_weight, 1.25)
    lw = Map.get(spec, :policy_loss_weight, 0.85)
    base = Map.get(ds, :entity_policy_train, []) || []

    rows =
      if Map.get(spec, :include_val_in_train?, false),
        do: base ++ (Map.get(ds, :entity_policy_val, []) || []),
        else: base

    Enum.map(rows, fn r -> Map.put(r, :weight, if(Map.get(r, :won?, false), do: ww, else: lw)) end)
  end

  defp pack_value_examples(examples, s_scaler, ent_vocab) do
    n = length(examples)
    s_dim = Features.state_dim()
    zero_es = List.duplicate(0.0, @e_stat_dim)

    {ga, esa, eia, ema, ya, wa} =
      Enum.reduce(examples, {[], [], [], [], [], []}, fn ex, {g, es, ei, em, y, w} ->
        std_s = standardize_vec(ex.s_vec, s_scaler)
        {es_b, ei_b, em_b} = pack_entity_slots_bin(ex.e_stats, ex.e_texts, ent_vocab, zero_es)

        {
          [vec_f32_bin(std_s) | g],
          [es_b | es],
          [ei_b | ei],
          [em_b | em],
          [<<ex.y * 1.0::float-32-native>> | y],
          [<<Map.get(ex, :weight, 1.0) * 1.0::float-32-native>> | w]
        }
      end)

    {
      ga
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, s_dim}),
      esa
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, @max_e, @e_stat_dim}),
      eia
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:s32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, @max_e}),
      ema
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, @max_e}),
      ya
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, 1}),
      wa
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
    }
  end

  defp pack_policy_examples(examples, s_scaler, o_scaler, ent_vocab, opt_vocab) do
    n = length(examples)
    s_dim = Features.state_dim()
    c_dim = Features.combined_dim()
    zero_es = List.duplicate(0.0, @e_stat_dim)
    zero_os = vec_f32_bin(List.duplicate(0.0, c_dim))

    {ga, esa, eia, ema, osa, oia, oma, lka, pa, wa} =
      Enum.reduce(examples, {[], [], [], [], [], [], [], [], [], []}, fn ex,
                                                                         {g, es, ei, em, os, oi,
                                                                          om, lk, p, w} ->
        std_s = standardize_vec(ex.s_vec, s_scaler)
        {es_b, ei_b, em_b} = pack_entity_slots_bin(ex.e_stats, ex.e_texts, ent_vocab, zero_es)

        k_eff = min(length(ex.opt_rows), @max_k)
        pad_k = @max_k - k_eff

        os_b =
          (ex.opt_rows
           |> Enum.take(k_eff)
           |> Enum.map(fn r -> r |> standardize_vec(o_scaler) |> vec_f32_bin() end)) ++
            List.duplicate(zero_os, pad_k)

        oi_b =
          (ex.opt_texts
           |> Enum.take(k_eff)
           |> Enum.map(fn t -> <<Map.get(opt_vocab, t, 0)::signed-32-native>> end)) ++
            List.duplicate(<<0::signed-32-native>>, pad_k)

        om_b =
          List.duplicate(<<1.0::float-32-native>>, k_eff) ++
            List.duplicate(<<0.0::float-32-native>>, pad_k)

        probs_k = Enum.take(ex.probs, k_eff)
        psum = Enum.sum(probs_k)

        pnorm =
          if psum > 0,
            do: Enum.map(probs_k, &(&1 / psum)),
            else: List.duplicate(1.0 / max(k_eff, 1), k_eff)

        p_b =
          Enum.map(pnorm, &<<&1 * 1.0::float-32-native>>) ++
            List.duplicate(<<0.0::float-32-native>>, pad_k)

        lk_b = pack_sparse_links_u8_bin(Map.get(ex, :opt_links, []), @max_k, @max_e)

        {
          [vec_f32_bin(std_s) | g],
          [es_b | es],
          [ei_b | ei],
          [em_b | em],
          [os_b | os],
          [oi_b | oi],
          [om_b | om],
          [lk_b | lk],
          [p_b | p],
          [<<Map.get(ex, :weight, 1.0) * 1.0::float-32-native>> | w]
        }
      end)

    {
      ga
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, s_dim}),
      esa
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, @max_e, @e_stat_dim}),
      eia
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:s32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, @max_e}),
      ema
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, @max_e}),
      osa
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, @max_k, c_dim}),
      oia
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:s32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, @max_k}),
      oma
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, @max_k}),
      lka
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:u8, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, @max_k, @max_e}),
      pa
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, @max_k}),
      wa
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
    }
  end

  defp pack_entity_slots_bin(e_stats, e_texts, vocab, zero_es) do
    k_eff = min(length(e_stats), @max_e)
    pad = @max_e - k_eff
    zero_bin = vec_f32_bin(zero_es)

    es_b =
      (e_stats |> Enum.take(k_eff) |> Enum.map(&vec_f32_bin/1)) ++ List.duplicate(zero_bin, pad)

    ei_b =
      (e_texts
       |> Enum.take(k_eff)
       |> Enum.map(fn t -> <<Map.get(vocab, t, 0)::signed-32-native>> end)) ++
        List.duplicate(<<0::signed-32-native>>, pad)

    em_b =
      List.duplicate(<<1.0::float-32-native>>, k_eff) ++
        List.duplicate(<<0.0::float-32-native>>, pad)

    {es_b, ei_b, em_b}
  end

  defp pack_sparse_links_u8_bin(sparse_links, max_k, max_e) do
    map =
      Enum.reduce(sparse_links, %{}, fn {k, e, mask}, acc ->
        if k >= 0 and k < max_k and e >= 0 and e < max_e do
          Map.put(acc, {k, e}, mask)
        else
          acc
        end
      end)

    for k <- 0..(max_k - 1), e <- 0..(max_e - 1), into: <<>> do
      <<Map.get(map, {k, e}, 0)::unsigned-8>>
    end
  end

  defp build_dense_links_tensor(sparse_links, max_k, max_e) do
    u8_bin = pack_sparse_links_u8_bin(sparse_links, max_k, max_e)

    u8_bin
    |> Nx.from_binary(:u8, backend: Nx.BinaryBackend)
    |> Nx.reshape({1, max_k, max_e})
    |> Nx.backend_transfer()
    |> unpack_links_u8()
  end

  defp pad_entities_live(enc, e_stats, e_texts) do
    k_eff = min(length(e_stats), @max_e)
    pad = @max_e - k_eff
    zero_s = List.duplicate(0.0, @e_stat_dim)
    zero_e = List.duplicate(0.0, @emb_dim)

    es = Enum.take(e_stats, k_eff) ++ List.duplicate(zero_s, pad)

    ee =
      (e_texts
       |> Enum.take(k_eff)
       |> then(fn ts -> if ts == [], do: [], else: BumblebeeBot.encode_texts(enc, ts) end)) ++
        List.duplicate(zero_e, pad)

    em = List.duplicate(1.0, k_eff) ++ List.duplicate(0.0, pad)
    {es, ee, em}
  end

  defp encode_vocab_cached(encoder, texts, cache_path) do
    uniq = texts |> Enum.uniq() |> Enum.sort()

    cache =
      if is_binary(cache_path) and File.exists?(cache_path) do
        cache_path |> File.read!() |> :erlang.binary_to_term()
      else
        %{}
      end

    missing = Enum.reject(uniq, &Map.has_key?(cache, &1))

    cache =
      if missing != [] do
        new_embs = BumblebeeBot.encode_texts(encoder, missing)

        updated =
          Enum.zip(missing, new_embs)
          |> Enum.reduce(cache, fn {t, emb}, acc -> Map.put(acc, t, emb) end)

        if is_binary(cache_path) do
          File.mkdir_p!(Path.dirname(cache_path))
          File.write!(cache_path, :erlang.term_to_binary(updated, [:compressed]))
        end

        updated
      else
        cache
      end

    # Index 0 = zero padding vector, indices 1..V = unique texts
    vocab = uniq |> Enum.with_index(1) |> Map.new()
    zero_row = vec_f32_bin(List.duplicate(0.0, @emb_dim))

    rows_bin =
      [zero_row | Enum.map(uniq, fn t -> vec_f32_bin(Map.fetch!(cache, t)) end)]
      |> IO.iodata_to_binary()

    table =
      rows_bin
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({length(uniq) + 1, @emb_dim})

    {vocab, table}
  end

  defp concat_packed_value(parts) do
    {
      concat_host_tensors(Enum.map(parts, &elem(&1, 0))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 1))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 2))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 3))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 4))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 5)))
    }
  end

  defp concat_packed_policy(parts) do
    {
      concat_host_tensors(Enum.map(parts, &elem(&1, 0))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 1))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 2))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 3))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 4))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 5))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 6))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 7))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 8))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 9)))
    }
  end

  defp concat_host_tensors([first | _] = ts) do
    type = Nx.type(first)
    tail_dims = first |> Nx.shape() |> Tuple.to_list() |> tl()
    total_n = Enum.reduce(ts, 0, fn t, acc -> acc + elem(Nx.shape(t), 0) end)
    bin = ts |> Enum.map(&Nx.to_binary/1) |> IO.iodata_to_binary()

    Nx.from_binary(bin, type, backend: Nx.BinaryBackend)
    |> Nx.reshape(List.to_tuple([total_n | tail_dims]))
  end

  defp gather_host_rows(host_t, idxs) do
    shape = Nx.shape(host_t)
    type = Nx.type(host_t)
    elem_bytes = div(elem(type, 1), 8)
    tail = shape |> Tuple.to_list() |> tl()
    row_elems = Enum.reduce(tail, 1, &*/2)
    row_bytes = row_elems * elem_bytes
    bin = Nx.to_binary(host_t)

    gathered =
      idxs
      |> Enum.map(fn i -> :binary.part(bin, i * row_bytes, row_bytes) end)
      |> IO.iodata_to_binary()

    Nx.from_binary(gathered, type, backend: Nx.BinaryBackend)
    |> Nx.reshape(List.to_tuple([length(idxs) | tail]))
    |> Nx.backend_transfer()
  end

  defp fit_scaler(host_x) do
    mean = Nx.mean(host_x, axes: [0])
    var = Nx.mean(Nx.pow(Nx.subtract(host_x, mean), 2), axes: [0])
    std = Nx.sqrt(Nx.add(var, 1.0e-6))
    %{mean: Nx.to_flat_list(mean), std: Nx.to_flat_list(std)}
  end

  defp apply_scaler_host(host_x, %{mean: m_l, std: s_l}) do
    m = Nx.tensor(m_l, type: :f32, backend: Nx.BinaryBackend)
    s = Nx.tensor(s_l, type: :f32, backend: Nx.BinaryBackend)
    Nx.divide(Nx.subtract(host_x, m), s)
  end

  defp standardize_vec(vec, %{mean: means, std: stds}) do
    Enum.zip_with([vec, means, stds], fn [v, m, s] -> (v - m) / s end)
  end

  defp pack_2d_f32_host(rows, n, d) do
    rows
    |> Enum.map(&vec_f32_bin/1)
    |> IO.iodata_to_binary()
    |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
    |> Nx.reshape({n, d})
  end

  defp pack_2d_f32(rows, n, d), do: pack_2d_f32_host(rows, n, d) |> Nx.backend_transfer()

  defp pack_3d_f32(mats, b, r, c) do
    mats
    |> Enum.map(fn m -> Enum.map(m, &vec_f32_bin/1) end)
    |> IO.iodata_to_binary()
    |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
    |> Nx.reshape({b, r, c})
    |> Nx.backend_transfer()
  end

  defp vec_f32_bin(list) do
    for v <- list, into: <<>>, do: <<v * 1.0::float-32-native>>
  end

  defp sigmoid(x) when x >= 0, do: 1.0 / (1.0 + :math.exp(-x))
  defp sigmoid(x), do: :math.exp(x) / (1.0 + :math.exp(x))

  defp softmax_list(xs) do
    m = Enum.max(xs)
    es = Enum.map(xs, &:math.exp(max(&1 - m, -30.0)))
    s = Enum.sum(es)
    Enum.map(es, &(&1 / s))
  end

  defp binary_metrics(pairs) do
    n = max(length(pairs), 1)

    {acc_s, brier_s, ll_s} =
      Enum.reduce(pairs, {0.0, 0.0, 0.0}, fn {p, y}, {a, b, l} ->
        pc = p |> max(1.0e-6) |> min(1.0 - 1.0e-6)
        hit = if (pc >= 0.5 and y >= 0.5) or (pc < 0.5 and y < 0.5), do: 1.0, else: 0.0

        {a + hit, b + (pc - y) * (pc - y),
         l - (y * :math.log(pc) + (1.0 - y) * :math.log(1.0 - pc))}
      end)

    %{acc: acc_s / n, brier: brier_s / n, logloss: ll_s / n, n: length(pairs)}
  end
end

defmodule PremeMl.EntityBot do
  @moduledoc """
  Rung 5 — Dual-Head Entity-Attention Transformer built with `Axon`, `Polaris`,
  `Bumblebee`, and `EXLA`.

  Addresses the core representation bottleneck of scalar-summary models by
  encoding up to `24` individual visible game entities (stack spells, non-basic
  battlefield permanents, viewer's hand cards, and key graveyard synergy cards)
  via static ETS-cached `all-MiniLM-L6-v2` universal rules-text embeddings plus
  `24`-dim live per-object state features:

    * **Entity-Attention Value Network (`V(s)`):** 2-layer Pre-LN Multi-Head
      Self-Attention (`4` heads, `D = 64`) over `[Global CLS State, 24 Entities]`
      predicting `P(win | s)` with static-padded `{16, ...}` batched EXLA
      evaluation for multi-ply ISMCTS.
    * **Entity-Cross-Attended Policy Network (`pi(a_1..a_K | s)`):** Encodes
      the live board/hand/stack/graveyard entities with 2-layer self-attention,
      lets every candidate option (`struct_x` + `opt_emb`) **cross-attend**
      directly to all `24` board entities, and applies masked mean+max
      Set-Context pooling across competing options.
    * **Binary (`noul`) MLP:** Self-contained head for mulligans/optional costs.

  Because static card rules-text embeddings hit a ~200-entry ETS cache at
  ~100% hit rate, live board-entity encoding costs ~0 ms of BERT time.
  """

  import Nx.Defn
  alias PremeMl.BumblebeeBot
  alias PremeMl.EntityFeatures
  alias PremeMl.Features

  @emb_dim 384
  @max_e EntityFeatures.max_entities()
  @e_stat_dim EntityFeatures.entity_stat_dim()
  @max_k 16

  # --- Model Definitions ---

  def build_value_model(state_dim \\ Features.state_dim(), opts \\ []) do
    d_model = Keyword.get(opts, :d_model, 64)
    num_heads = Keyword.get(opts, :num_heads, 4)
    num_layers = Keyword.get(opts, :num_layers, 2)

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
        "val_enc",
        d_model,
        num_heads,
        num_layers
      )

    Axon.layer(&pool_cls_and_entities/3, [tokens, full_mask], name: "val_pool")
    |> Axon.dense(d_model * 2)
    |> Axon.layer_norm()
    |> Axon.activation(:silu)
    |> Axon.dense(d_model)
    |> Axon.layer_norm()
    |> Axon.activation(:silu)
    |> Axon.dense(1)
  end

  def build_policy_model(state_dim \\ Features.state_dim(), max_k \\ @max_k, opts \\ []) do
    d_model = Keyword.get(opts, :d_model, 64)
    num_heads = Keyword.get(opts, :num_heads, 4)
    num_layers = Keyword.get(opts, :num_layers, 2)
    xattn_layers = Keyword.get(opts, :xattn_layers, 1)

    global_x = Axon.input("global_x", shape: {nil, state_dim})
    ent_stats = Axon.input("ent_stats", shape: {nil, @max_e, @e_stat_dim})
    ent_embs = Axon.input("ent_embs", shape: {nil, @max_e, @emb_dim})
    ent_mask = Axon.input("ent_mask", shape: {nil, @max_e})

    opt_struct = Axon.input("opt_struct", shape: {nil, max_k, Features.combined_dim()})
    opt_embs = Axon.input("opt_embs", shape: {nil, max_k, @emb_dim})
    opt_mask = Axon.input("opt_mask", shape: {nil, max_k})

    # 1. Encode all visible board/hand/stack/GY entities via Multi-Layer Self-Attention
    {ent_tokens, full_ent_mask} =
      build_entity_encoder(
        global_x,
        ent_stats,
        ent_embs,
        ent_mask,
        "pol_enc",
        d_model,
        num_heads,
        num_layers
      )

    # 2. Project each candidate option (structured + option rules/tactical text)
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

    # 3. Cross-Attention stack: every candidate option attends directly to all board/hand/stack/GY entities!
    opt_ctx =
      Enum.reduce(1..xattn_layers, opt_h, fn idx, acc ->
        name = if xattn_layers == 1, do: "pol_xattn", else: "pol_xattn_#{idx}"
        cross_attn_block(acc, ent_tokens, full_ent_mask, name, d_model, num_heads)
      end)

    # 4. Set-Context pooling across competing options K in the same decision
    opt_combined =
      Axon.concatenate([opt_ctx, opt_s_p], axis: -1)
      |> Axon.dense(d_model * 2)
      |> Axon.layer_norm()
      |> Axon.activation(:silu)

    Axon.layer(&set_context_concat/3, [opt_combined, opt_mask], name: "pol_set_ctx")
    |> Axon.dense(d_model * 2)
    |> Axon.layer_norm()
    |> Axon.activation(:silu)
    |> Axon.dense(d_model)
    |> Axon.activation(:silu)
    |> Axon.dense(1)
    |> Axon.nx(fn t -> Nx.squeeze(t, axes: [-1]) end)
  end

  def build_noul_model(in_dim \\ Features.state_dim() + 8) do
    Axon.input("x", shape: {nil, in_dim})
    |> Axon.dense(64)
    |> Axon.layer_norm()
    |> Axon.activation(:silu)
    |> Axon.dense(32)
    |> Axon.activation(:silu)
    |> Axon.dense(1)
  end

  # --- Shared Entity-Attention Encoder Blocks ---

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

    # Concatenate [CLS, E_1..E_24] -> {B, 25, D} and prepend mask 1.0 for CLS -> {B, 25}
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

  defp cross_attn_block(q_in, kv_in, kv_mask, prefix, d_model, num_heads) do
    qn = Axon.layer_norm(q_in, name: "#{prefix}_ln_q")
    kvn = Axon.layer_norm(kv_in, name: "#{prefix}_ln_kv")
    q = Axon.dense(qn, d_model, name: "#{prefix}_q")
    k = Axon.dense(kvn, d_model, name: "#{prefix}_k")
    v = Axon.dense(kvn, d_model, name: "#{prefix}_v")

    attn =
      Axon.layer(&multi_head_attn/5, [q, k, v, kv_mask],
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

  defnp pool_cls_and_entities(tokens, full_mask, _opts) do
    # tokens: {B, 25, D}, token 0 is CLS, tokens 1..24 are entities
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

  # --- Training (Index-Gathered Vocab Embeddings for Ultra-Low RAM & Fast CPU JIT) ---

  @doc """
  Trains all three heads (`value`, `policy`, `noul`) of `PremeMl.EntityBot`.

  `ds` must contain:
    * `:entity_value_train`, `:entity_value_val` — list of `%{s_vec, e_stats, e_texts, y, weight}`
    * `:entity_policy_train`, `:entity_policy_val` — list of `%{s_vec, e_stats, e_texts, opt_rows, opt_texts, probs, weight}`
    * `:noul_train`, `:noul_val` — standard noul examples

  Optionally accepts `:init_bundle` to warm-start from a prior generation during
  AlphaZero-style self-play Expert Iteration!
  """
  def train(encoder, ds, opts \\ []) do
    val_epochs = Keyword.get(opts, :value_epochs, 10)
    pol_epochs = Keyword.get(opts, :policy_epochs, 14)
    noul_epochs = Keyword.get(opts, :noul_epochs, 12)
    batch_size = Keyword.get(opts, :batch_size, 192)
    val_lr = Keyword.get(opts, :value_lr, 4.0e-4)
    pol_lr = Keyword.get(opts, :policy_lr, 8.0e-4)
    val_decay = Keyword.get(opts, :value_decay, 2.0e-2)
    pol_decay = Keyword.get(opts, :policy_decay, 1.0e-2)
    label_smooth = Keyword.get(opts, :label_smoothing, 0.03)
    vocab_cache_path = Keyword.get(opts, :vocab_cache_path)
    init_bundle = Keyword.get(opts, :init_bundle)

    arch =
      if init_bundle && Map.has_key?(init_bundle, :arch) do
        init_bundle.arch
      else
        [
          d_model: Keyword.get(opts, :d_model, 64),
          num_heads: Keyword.get(opts, :num_heads, 4),
          num_layers: Keyword.get(opts, :num_layers, 2),
          xattn_layers: Keyword.get(opts, :xattn_layers, 1)
        ]
      end

    IO.puts(
      "\n[EntityBot d=#{arch[:d_model]} h=#{arch[:num_heads]} L=#{arch[:num_layers]}+#{arch[:xattn_layers]}] Pre-encoding unique card & option rules-text vocabularies..."
    )

    t0 = System.monotonic_time(:millisecond)

    all_ent_texts =
      (ds.entity_value_train ++
         ds.entity_value_val ++ ds.entity_policy_train ++ ds.entity_policy_val)
      |> Enum.flat_map(& &1.e_texts)
      |> Enum.uniq()

    all_opt_texts =
      (ds.entity_policy_train ++ ds.entity_policy_val)
      |> Enum.flat_map(& &1.opt_texts)
      |> Enum.map(&BumblebeeBot.normalize_text/1)
      |> Enum.uniq()

    if vocab_cache_path && File.exists?(vocab_cache_path) do
      cached_map = vocab_cache_path |> File.read!() |> :erlang.binary_to_term()
      Enum.each(cached_map, fn {txt, vec} -> :ets.insert(encoder.cache, {txt, vec}) end)
      IO.puts("  Loaded #{map_size(cached_map)} cached text embeddings from #{vocab_cache_path}")
    end

    {ent_vocab_map, ent_vocab_tensor} = build_vocab_table(encoder, all_ent_texts)
    {opt_vocab_map, opt_vocab_tensor} = build_vocab_table(encoder, all_opt_texts)

    if vocab_cache_path do
      File.mkdir_p!(Path.dirname(vocab_cache_path))
      cache_map = :ets.tab2list(encoder.cache) |> Map.new()
      File.write!(vocab_cache_path, :erlang.term_to_binary(cache_map))
    end

    IO.puts(
      "  Encoded #{length(all_ent_texts)} unique card entities + #{length(all_opt_texts)} unique options in #{System.monotonic_time(:millisecond) - t0}ms"
    )

    IO.puts("[EntityBot] Training Entity-Attention Value Network (#{val_epochs} epochs)...")

    {val_params, val_scaler, val_metrics} =
      if val_epochs > 0 do
        IO.puts("[EntityBot] Training Entity-Attention Value Network (#{val_epochs} epochs)...")

        train_value(
          ds.entity_value_train,
          ds.entity_value_val,
          ent_vocab_map,
          ent_vocab_tensor,
          val_epochs,
          batch_size,
          val_lr,
          val_decay,
          label_smooth,
          arch,
          init_bundle && init_bundle.value
        )
      else
        IO.puts("[EntityBot] Skipping Value head (keeping init_bundle.value untouched)")
        {init_bundle.value.params, init_bundle.value.state_scaler, init_bundle.metrics.value}
      end

    IO.puts(
      "  Entity Value val: acc=#{Float.round(val_metrics.acc * 100, 2)}% | brier=#{Float.round(val_metrics.brier, 4)} | logloss=#{Float.round(val_metrics.logloss, 4)} (N=#{val_metrics.n})"
    )

    {pol_params, pol_s_scaler, pol_o_scaler, pol_metrics} =
      if pol_epochs > 0 do
        IO.puts(
          "[EntityBot] Training Entity-Cross-Attended Policy Network (#{pol_epochs} epochs)..."
        )

        train_policy(
          ds.entity_policy_train,
          ds.entity_policy_val,
          ent_vocab_map,
          ent_vocab_tensor,
          opt_vocab_map,
          opt_vocab_tensor,
          pol_epochs,
          batch_size,
          pol_lr,
          pol_decay,
          arch,
          init_bundle && init_bundle.policy
        )
      else
        IO.puts("[EntityBot] Skipping Policy head (keeping init_bundle.policy untouched)")

        {init_bundle.policy.params, init_bundle.policy.state_scaler,
         init_bundle.policy.opt_scaler, init_bundle.metrics.policy}
      end

    IO.puts(
      "  Entity Policy val: top1_match=#{Float.round(pol_metrics.top1 * 100, 2)}% | kl=#{Float.round(pol_metrics.kl, 4)} (N=#{pol_metrics.n} decisions)"
    )

    {noul_params, noul_scaler, noul_metrics} =
      if noul_epochs > 0 do
        IO.puts("[EntityBot] Training Binary (noul) MLP (#{noul_epochs} epochs)...")
        train_noul(ds.noul_train, ds.noul_val, noul_epochs, 128, init_bundle && init_bundle.noul)
      else
        IO.puts("[EntityBot] Skipping Noul head (keeping init_bundle.noul untouched)")
        {init_bundle.noul.params, init_bundle.noul.scaler, init_bundle.metrics.noul}
      end

    IO.puts(
      "  Entity Noul val: acc=#{Float.round(noul_metrics.acc * 100, 2)}% | brier=#{Float.round(noul_metrics.brier, 4)} (N=#{noul_metrics.n})"
    )

    %{
      kind: :entity_v2,
      arch: arch,
      repo: encoder.repo,
      max_e: @max_e,
      max_k: @max_k,
      value: %{params: val_params, state_scaler: val_scaler},
      policy: %{params: pol_params, state_scaler: pol_s_scaler, opt_scaler: pol_o_scaler},
      noul: %{params: noul_params, scaler: noul_scaler},
      metrics: %{value: val_metrics, policy: pol_metrics, noul: noul_metrics}
    }
  end

  @doc """
  Low-RAM streaming trainer for multi-thousand-game datasets split across `.etf`
  chunk files. Packs each chunk directly into compact `f32` `Nx.BinaryBackend`
  tensors and garbage-collects raw Elixir lists immediately (~10x lower peak RAM).

  Each entry in `chunk_specs` is a map:
    * `:path` — path to saved `PremeMl.Dataset` `.etf` file
    * `:value_weight` — scalar weight for value examples (default `1.0`)
    * `:include_policy?` — include policy examples from this chunk (default `true`)
    * `:policy_win_weight` — weight for winning-seat policy decisions (default `1.25`)
    * `:policy_loss_weight` — weight for losing-seat policy decisions (default `0.85`)
    * `:include_noul?` — include noul examples from this chunk (default `true`)
    * `:include_val_in_train?` — also include `:entity_value_val` (e.g. self-play, default `false`)
  """
  def train_from_chunks(encoder, chunk_specs, val_path, opts \\ []) do
    val_epochs = Keyword.get(opts, :value_epochs, 10)
    pol_epochs = Keyword.get(opts, :policy_epochs, 14)
    noul_epochs = Keyword.get(opts, :noul_epochs, 14)
    batch_size = Keyword.get(opts, :batch_size, 256)
    val_lr = Keyword.get(opts, :value_lr, 6.0e-4)
    pol_lr = Keyword.get(opts, :policy_lr, 1.0e-3)
    val_decay = Keyword.get(opts, :value_decay, 3.0e-2)
    pol_decay = Keyword.get(opts, :policy_decay, 1.5e-2)
    label_smooth = Keyword.get(opts, :label_smoothing, 0.04)
    vocab_cache_path = Keyword.get(opts, :vocab_cache_path)
    init_bundle = Keyword.get(opts, :init_bundle)

    arch =
      if init_bundle && Map.has_key?(init_bundle, :arch) do
        init_bundle.arch
      else
        [
          d_model: Keyword.get(opts, :d_model, 96),
          num_heads: Keyword.get(opts, :num_heads, 6),
          num_layers: Keyword.get(opts, :num_layers, 3),
          xattn_layers: Keyword.get(opts, :xattn_layers, 2)
        ]
      end

    IO.puts(
      "\n[EntityBot Streaming d=#{arch[:d_model]} h=#{arch[:num_heads]} L=#{arch[:num_layers]}+#{arch[:xattn_layers]}] Pass 1: scanning vocab & scalers across #{length(chunk_specs)} chunks..."
    )

    t0 = System.monotonic_time(:millisecond)

    if vocab_cache_path && File.exists?(vocab_cache_path) do
      cached_map = vocab_cache_path |> File.read!() |> :erlang.binary_to_term()
      Enum.each(cached_map, fn {txt, vec} -> :ets.insert(encoder.cache, {txt, vec}) end)
      IO.puts("  Loaded #{map_size(cached_map)} cached text embeddings from #{vocab_cache_path}")
    end

    # Pass 1: load validation file + each chunk once to gather vocab, scalers, and noul examples
    val_ds = PremeMl.Dataset.load!(val_path)

    init_ent_set =
      (val_ds.entity_value_val ++ val_ds.entity_policy_val)
      |> Enum.flat_map(& &1.e_texts)
      |> MapSet.new()

    init_opt_set =
      val_ds.entity_policy_val
      |> Enum.flat_map(& &1.opt_texts)
      |> Enum.map(&BumblebeeBot.normalize_text/1)
      |> MapSet.new()

    val_noul = val_ds.noul_val
    :erlang.garbage_collect()

    {ent_set, opt_set, val_scaler, pol_s_scaler, pol_o_scaler, noul_train} =
      Enum.reduce(
        chunk_specs,
        {init_ent_set, init_opt_set, init_bundle && init_bundle.value.state_scaler,
         init_bundle && init_bundle.policy.state_scaler,
         init_bundle && init_bundle.policy.opt_scaler, []},
        fn spec, {es, os, vs, pss, pos, ntr} ->
          ds = PremeMl.Dataset.load!(spec.path)

          v_list =
            if Map.get(spec, :include_val_in_train?, false),
              do: Map.get(ds, :entity_value_train, []) ++ Map.get(ds, :entity_value_val, []),
              else: Map.get(ds, :entity_value_train, [])

          p_list =
            if Map.get(spec, :include_policy?, true),
              do:
                Enum.filter(
                  Map.get(ds, :entity_policy_train, []),
                  &(length(&1.opt_rows) <= @max_k)
                ),
              else: []

          es2 =
            Enum.reduce(v_list, es, fn ex, acc ->
              Enum.reduce(ex.e_texts, acc, &MapSet.put(&2, &1))
            end)

          {es3, os2} =
            Enum.reduce(p_list, {es2, os}, fn ex, {ea, oa} ->
              ea2 = Enum.reduce(ex.e_texts, ea, &MapSet.put(&2, &1))

              oa2 =
                Enum.reduce(ex.opt_texts, oa, fn t, a ->
                  MapSet.put(a, BumblebeeBot.normalize_text(t))
                end)

              {ea2, oa2}
            end)

          vs2 =
            if vs do
              vs
            else
              v_list
              |> Enum.take(15_000)
              |> Enum.map(& &1.s_vec)
              |> then(&pack_2d_f32(&1, length(&1), Features.state_dim()))
              |> fit_scaler()
            end

          {pss2, pos2} =
            if pss && pos do
              {pss, pos}
            else
              ss =
                p_list
                |> Enum.take(10_000)
                |> Enum.map(& &1.s_vec)
                |> then(&pack_2d_f32(&1, length(&1), Features.state_dim()))
                |> fit_scaler()

              os_fit =
                p_list
                |> Enum.take(6_000)
                |> Enum.flat_map(& &1.opt_rows)
                |> then(&pack_2d_f32(&1, length(&1), Features.combined_dim()))
                |> fit_scaler()

              {ss, os_fit}
            end

          ntr2 =
            if Map.get(spec, :include_noul?, true),
              do: Map.get(ds, :noul_train, []) ++ ntr,
              else: ntr

          :erlang.garbage_collect()
          {es3, os2, vs2, pss2, pos2, ntr2}
        end
      )

    all_ent_texts = MapSet.to_list(ent_set)
    all_opt_texts = MapSet.to_list(opt_set)
    {ent_vocab_map, ent_vocab_tensor} = build_vocab_table(encoder, all_ent_texts)
    {opt_vocab_map, opt_vocab_tensor} = build_vocab_table(encoder, all_opt_texts)

    if vocab_cache_path do
      File.mkdir_p!(Path.dirname(vocab_cache_path))
      cache_map = :ets.tab2list(encoder.cache) |> Map.new()
      File.write!(vocab_cache_path, :erlang.term_to_binary(cache_map))
    end

    IO.puts(
      "  Encoded #{length(all_ent_texts)} unique entities + #{length(all_opt_texts)} unique options in #{System.monotonic_time(:millisecond) - t0}ms"
    )

    # Pass 2: stream-pack Value chunks into flat f32 binaries (~450 MB total) and train on GPU
    IO.puts("[EntityBot] Pass 2: streaming & binary-packing Value chunks...")

    val_ds_v = PremeMl.Dataset.load!(val_path)
    packed_va_v = pack_value_examples(val_ds_v.entity_value_val, val_scaler, ent_vocab_map)
    :erlang.garbage_collect()

    v_parts =
      Enum.map(chunk_specs, fn spec ->
        ds = PremeMl.Dataset.load!(spec.path)
        w = Map.get(spec, :value_weight, 1.0) * 1.0

        v_list =
          if(Map.get(spec, :include_val_in_train?, false),
            do: Map.get(ds, :entity_value_train, []) ++ Map.get(ds, :entity_value_val, []),
            else: Map.get(ds, :entity_value_train, [])
          )
          |> Enum.map(&Map.put(&1, :weight, w))

        packed = pack_value_examples(v_list, val_scaler, ent_vocab_map)
        :erlang.garbage_collect()
        packed
      end)

    packed_tr_v = concat_packed_value(v_parts)
    :erlang.garbage_collect()

    IO.puts(
      "[EntityBot] Training Entity-Attention Value Network (#{val_epochs} epochs, #{elem(Nx.shape(elem(packed_tr_v, 0)), 0)} train / #{elem(Nx.shape(elem(packed_va_v, 0)), 0)} val)..."
    )

    {val_params, val_scaler, val_metrics} =
      train_value_packed(
        val_scaler,
        packed_tr_v,
        packed_va_v,
        ent_vocab_tensor,
        val_epochs,
        batch_size,
        val_lr,
        val_decay,
        label_smooth,
        arch,
        init_bundle && init_bundle.value
      )

    IO.puts(
      "  Entity Value val: acc=#{Float.round(val_metrics.acc * 100, 2)}% | brier=#{Float.round(val_metrics.brier, 4)} | logloss=#{Float.round(val_metrics.logloss, 4)} (N=#{val_metrics.n})"
    )

    :erlang.garbage_collect()

    # Pass 3: stream-pack Policy chunks into flat f32 binaries (~1.1 GB total) and train on GPU
    IO.puts("[EntityBot] Pass 3: streaming & binary-packing Policy chunks...")

    val_ds_p = PremeMl.Dataset.load!(val_path)
    va_ok_p = Enum.filter(val_ds_p.entity_policy_val, &(length(&1.opt_rows) <= @max_k))

    packed_va_p =
      pack_policy_examples(va_ok_p, pol_s_scaler, pol_o_scaler, ent_vocab_map, opt_vocab_map)

    :erlang.garbage_collect()

    p_parts =
      chunk_specs
      |> Enum.filter(&Map.get(&1, :include_policy?, true))
      |> Enum.map(fn spec ->
        ds = PremeMl.Dataset.load!(spec.path)
        w_win = Map.get(spec, :policy_win_weight, 1.25) * 1.0
        w_loss = Map.get(spec, :policy_loss_weight, 0.85) * 1.0

        p_list =
          Map.get(ds, :entity_policy_train, [])
          |> Enum.filter(&(length(&1.opt_rows) <= @max_k))
          |> Enum.map(fn ex ->
            w = if Map.get(ex, :won?, true), do: w_win, else: w_loss
            Map.put(ex, :weight, w)
          end)

        packed =
          pack_policy_examples(p_list, pol_s_scaler, pol_o_scaler, ent_vocab_map, opt_vocab_map)

        :erlang.garbage_collect()
        packed
      end)

    packed_tr_p = concat_packed_policy(p_parts)
    :erlang.garbage_collect()

    IO.puts(
      "[EntityBot] Training Entity-Cross-Attended Policy Network (#{pol_epochs} epochs, #{elem(Nx.shape(elem(packed_tr_p, 0)), 0)} train / #{elem(Nx.shape(elem(packed_va_p, 0)), 0)} val)..."
    )

    {pol_params, pol_s_scaler, pol_o_scaler, pol_metrics} =
      train_policy_packed(
        pol_s_scaler,
        pol_o_scaler,
        packed_tr_p,
        packed_va_p,
        ent_vocab_tensor,
        opt_vocab_tensor,
        pol_epochs,
        batch_size,
        pol_lr,
        pol_decay,
        arch,
        init_bundle && init_bundle.policy
      )

    IO.puts(
      "  Entity Policy val: top1_match=#{Float.round(pol_metrics.top1 * 100, 2)}% | kl=#{Float.round(pol_metrics.kl, 4)} (N=#{pol_metrics.n} decisions)"
    )

    :erlang.garbage_collect()

    # Pass 4: Noul
    IO.puts(
      "[EntityBot] Pass 4: Training Binary (noul) MLP (#{noul_epochs} epochs, #{length(noul_train)} train)..."
    )

    init_noul =
      if Keyword.get(opts, :reset_noul?, false),
        do: nil,
        else: init_bundle && init_bundle.noul

    {noul_params, noul_scaler, noul_metrics} =
      train_noul(noul_train, val_noul, noul_epochs, 128, init_noul)

    IO.puts(
      "  Entity Noul val: acc=#{Float.round(noul_metrics.acc * 100, 2)}% | brier=#{Float.round(noul_metrics.brier, 4)} (N=#{noul_metrics.n})"
    )

    %{
      kind: :entity_v2,
      arch: arch,
      repo: encoder.repo,
      max_e: @max_e,
      max_k: @max_k,
      value: %{params: val_params, state_scaler: val_scaler},
      policy: %{params: pol_params, state_scaler: pol_s_scaler, opt_scaler: pol_o_scaler},
      noul: %{params: noul_params, scaler: noul_scaler},
      metrics: %{value: val_metrics, policy: pol_metrics, noul: noul_metrics}
    }
  end

  defp concat_packed_value(parts) do
    {
      concat_host_tensors(Enum.map(parts, &elem(&1, 0))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 1))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 2))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 3))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 4))),
      concat_host_tensors(Enum.map(parts, &elem(&1, 5))),
      []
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
      concat_host_tensors(Enum.map(parts, &elem(&1, 8)))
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

  def save!(bundle, path) do
    File.mkdir_p!(Path.dirname(path))
    portable = to_binary_backend(bundle)
    File.write!(path, :erlang.term_to_binary(portable, [:compressed]))
    :ok
  end

  def load!(path) do
    path |> File.read!() |> :erlang.binary_to_term() |> to_default_backend()
  end

  defp to_binary_backend(%Nx.Tensor{} = t), do: Nx.backend_copy(t, Nx.BinaryBackend)

  defp to_binary_backend(%Axon.ModelState{} = ms),
    do: %{ms | data: to_binary_backend(ms.data), state: to_binary_backend(ms.state)}

  defp to_binary_backend(m) when is_map(m),
    do: Map.new(m, fn {k, v} -> {k, to_binary_backend(v)} end)

  defp to_binary_backend(l) when is_list(l), do: Enum.map(l, &to_binary_backend/1)
  defp to_binary_backend(other), do: other

  defp to_default_backend(%Nx.Tensor{} = t), do: Nx.backend_transfer(t)

  defp to_default_backend(%Axon.ModelState{} = ms),
    do: %{ms | data: to_default_backend(ms.data), state: to_default_backend(ms.state)}

  defp to_default_backend(m) when is_map(m),
    do: Map.new(m, fn {k, v} -> {k, to_default_backend(v)} end)

  defp to_default_backend(l) when is_list(l), do: Enum.map(l, &to_default_backend/1)
  defp to_default_backend(other), do: other

  # --- Live Compiled Runtime & Batched Inference ---

  def compile_runtime(bundle, encoder) do
    arch = Map.get(bundle, :arch, d_model: 64, num_heads: 4, num_layers: 2, xattn_layers: 1)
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

  @doc "Predicts `P(win | proj, viewer_id)` using the Entity-Attention Value Network."
  def predict_value(rt, proj, viewer_id) do
    [p] = predict_value_projs_batch(rt, [{proj, viewer_id}])
    p
  end

  @doc """
  Static-padded (`{16, ...}`) batched Entity-Attention Value evaluation for
  multi-ply ISMCTS leaf states — compiles a single XLA kernel!
  """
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

    # Extract all states + entities and batch-encode any cache-miss card texts once
    extracted =
      Enum.map(proj_viewer_pairs, fn {proj, vid} ->
        s_vec = Features.state_features(proj, vid)
        {e_stats, e_texts} = EntityFeatures.extract_entities(proj, vid)
        {s_vec, e_stats, e_texts}
      end)

    all_texts = extracted |> Enum.flat_map(&elem(&1, 2)) |> Enum.uniq()
    if all_texts != [], do: _ = BumblebeeBot.encode_texts(enc, all_texts)

    extracted
    |> Enum.chunk_every(pad_to)
    |> Enum.flat_map(fn chunk ->
      k = length(chunk)
      pad_n = pad_to - k

      {gs_list, es_list, ee_list, em_list} =
        Enum.reduce(chunk, {[], [], [], []}, fn {s_vec, e_stats, e_texts}, {ga, esa, eea, ema} ->
          std_s = standardize_vec(s_vec, vm.state_scaler)
          {es_pad, ee_pad, em_pad} = pad_entities_live(enc, e_stats, e_texts)
          {[std_s | ga], [es_pad | esa], [ee_pad | eea], [em_pad | ema]}
        end)

      gs = Enum.reverse(gs_list) ++ List.duplicate(zero_s, pad_n)
      es = Enum.reverse(es_list) ++ List.duplicate(zero_es, pad_n)
      ee = Enum.reverse(ee_list) ++ List.duplicate(zero_ee, pad_n)
      em = Enum.reverse(em_list) ++ List.duplicate(zero_em, pad_n)

      inputs = %{
        "global_x" => pack_2d_f32(gs, pad_to, Features.state_dim()),
        "ent_stats" => pack_3d_f32(es, pad_to, @max_e, @e_stat_dim),
        "ent_embs" => pack_3d_f32(ee, pad_to, @max_e, @emb_dim),
        "ent_mask" => pack_2d_f32(em, pad_to, @max_e)
      }

      pred_fn.(vm.params, inputs)
      |> Nx.squeeze(axes: [-1])
      |> Nx.to_flat_list()
      |> Enum.take(k)
      |> Enum.map(&sigmoid/1)
    end)
  end

  @doc "Returns a `PremeAgents` `:local_scorer` backed by the Entity-Attention Transformer."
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

  @doc """
  Combines multiple compiled `EntityBot` runtimes (`[{rt, weight}, ...]`) via
  weighted log-probability (product-of-experts) pooling for choices and
  weighted probability averaging for `noul`/`score` questions.
  """
  def ensemble_scorer(weighted_rts) when is_list(weighted_rts) and weighted_rts != [] do
    norm_rts = normalize_weights(weighted_rts)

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
              probs = ensemble_score_choice(norm_rts, proj, viewer_id, kind, texts)
              {qk, %{"probabilities" => Enum.zip(keys, probs) |> Map.new()}}

            "noul" ->
              q_text = Map.get(q, "instructions", "")

              p =
                Enum.reduce(norm_rts, 0.0, fn {rt, w}, acc ->
                  acc + w * score_noul(rt, proj, viewer_id, kind, q_text)
                end)

              {qk, %{"noul" => p}}

            "score" ->
              q_text = Map.get(q, "instructions", "")

              p =
                Enum.reduce(norm_rts, 0.0, fn {rt, w}, acc ->
                  acc + w * score_noul(rt, proj, viewer_id, kind, q_text)
                end)

              {qk, %{"score" => PremeMl.prob_to_score(p)}}
          end
        end)

      {:ok, answers}
    end
  end

  @doc """
  Weighted ensemble value prediction over a batch of `{proj, viewer_id}` pairs.
  """
  def ensemble_value_projs_batch(weighted_rts, proj_viewer_pairs)
      when is_list(weighted_rts) and is_list(proj_viewer_pairs) do
    norm_rts = normalize_weights(weighted_rts)
    n = length(proj_viewer_pairs)

    Enum.reduce(norm_rts, List.duplicate(0.0, n), fn {rt, w}, acc ->
      preds = predict_value_projs_batch(rt, proj_viewer_pairs)
      Enum.zip_with(acc, preds, fn a, p -> a + w * p end)
    end)
  end

  def ensemble_score_choice(weighted_rts, proj, viewer_id, kind, opt_texts) do
    norm_rts = normalize_weights(weighted_rts)
    k = length(opt_texts)

    # Geometric mean in log-space (product of experts) preserves calibrated sharpness!
    log_sum =
      Enum.reduce(norm_rts, List.duplicate(0.0, k), fn {rt, w}, acc ->
        probs = score_choice(rt, proj, viewer_id, kind, opt_texts)
        Enum.zip_with(acc, probs, fn a, p -> a + w * :math.log(max(p, 1.0e-7)) end)
      end)

    softmax(log_sum)
  end

  @doc """
  Combines arbitrary heterogeneous `:local_scorer` functions (`[{scorer_fn, weight}, ...]`)
  via weighted log-probability (product-of-experts) pooling for `"choice"` questions
  and weighted probability averaging for `"noul"`/`"score"` questions — allowing
  cross-paradigm ensembles (e.g., Entity-Attention Transformers + Bumblebee Hybrid).
  """
  def blend_scorers(weighted_scorers) when is_list(weighted_scorers) and weighted_scorers != [] do
    norm = normalize_weights(weighted_scorers)

    fn req ->
      results =
        Enum.map(norm, fn {scorer, w} ->
          {:ok, ans} = scorer.(req)
          {ans, w}
        end)

      answers =
        Map.new(req.questions, fn {qk, q} ->
          case q["type"] do
            "choice" ->
              crit = q["criteria"] || %{}
              keys = crit |> Map.keys() |> Enum.sort()

              logits =
                Enum.map(keys, fn k ->
                  Enum.reduce(results, 0.0, fn {ans, w}, acc ->
                    probs_map = ans |> Map.fetch!(qk) |> Map.fetch!("probabilities")
                    p = Map.fetch!(probs_map, k)
                    acc + w * :math.log(max(p, 1.0e-7))
                  end)
                end)

              probs = softmax(logits)
              {qk, %{"probabilities" => Enum.zip(keys, probs) |> Map.new()}}

            "noul" ->
              p =
                Enum.reduce(results, 0.0, fn {ans, w}, acc ->
                  val = ans |> Map.fetch!(qk) |> Map.fetch!("noul")
                  acc + w * val
                end)

              {qk, %{"noul" => p}}

            "score" ->
              s =
                Enum.reduce(results, 0.0, fn {ans, w}, acc ->
                  val = ans |> Map.fetch!(qk) |> Map.fetch!("score")
                  acc + w * val
                end)

              {qk, %{"score" => s}}
          end
        end)

      {:ok, answers}
    end
  end

  defp normalize_weights(weighted_rts) do
    total = Enum.reduce(weighted_rts, 0.0, fn {_rt, w}, acc -> acc + w end)
    denom = max(total, 1.0e-9)
    Enum.map(weighted_rts, fn {rt, w} -> {rt, w / denom} end)
  end

  def score_choice(
        %{bundle: %{policy: pm, max_k: max_k}, encoder: enc, pol_pred: pred_fn},
        proj,
        viewer_id,
        kind,
        opt_texts
      ) do
    {s_vec, rows} = Features.featurize_options(proj, viewer_id, kind, opt_texts)
    {e_stats, e_texts} = EntityFeatures.extract_entities(proj, viewer_id)

    # Batch-encode all entity texts + option texts in one call (mostly ETS cache hits!)
    _ = BumblebeeBot.encode_texts(enc, e_texts ++ opt_texts)

    std_s = standardize_vec(s_vec, pm.state_scaler)
    {es_pad, ee_pad, em_pad} = pad_entities_live(enc, e_stats, e_texts)
    opt_vecs = BumblebeeBot.encode_texts(enc, opt_texts)

    zero_opt_row = List.duplicate(0.0, Features.combined_dim())
    zero_emb = List.duplicate(0.0, @emb_dim)

    global_t = pack_2d_f32([std_s], 1, Features.state_dim())
    es_t = pack_3d_f32([es_pad], 1, @max_e, @e_stat_dim)
    ee_t = pack_3d_f32([ee_pad], 1, @max_e, @emb_dim)
    em_t = pack_2d_f32([em_pad], 1, @max_e)

    score_chunk = fn chunk_rows, chunk_embs ->
      ck = length(chunk_rows)
      pad_n = max_k - ck
      std_rows = Enum.map(chunk_rows, &standardize_vec(&1, pm.opt_scaler))

      inputs = %{
        "global_x" => global_t,
        "ent_stats" => es_t,
        "ent_embs" => ee_t,
        "ent_mask" => em_t,
        "opt_struct" =>
          pack_3d_f32(
            [std_rows ++ List.duplicate(zero_opt_row, pad_n)],
            1,
            max_k,
            Features.combined_dim()
          ),
        "opt_embs" =>
          pack_3d_f32([chunk_embs ++ List.duplicate(zero_emb, pad_n)], 1, max_k, @emb_dim),
        "opt_mask" =>
          pack_2d_f32([List.duplicate(1.0, ck) ++ List.duplicate(0.0, pad_n)], 1, max_k)
      }

      pred_fn.(pm.params, inputs) |> Nx.squeeze(axes: [0]) |> Nx.to_flat_list() |> Enum.take(ck)
    end

    k = length(rows)

    logits =
      if k <= max_k do
        score_chunk.(rows, opt_vecs)
      else
        Enum.zip(Enum.chunk_every(rows, max_k), Enum.chunk_every(opt_vecs, max_k))
        |> Enum.flat_map(fn {rc, ec} -> score_chunk.(rc, ec) end)
      end

    softmax(logits)
  end

  def score_noul(%{bundle: %{noul: nm}, noul_pred: pred_fn}, proj, viewer_id, kind, q_text) do
    vec = Features.noul_features(proj, viewer_id, kind, q_text)
    x = standardize_vec(vec, nm.scaler) |> Nx.tensor(type: :f32) |> Nx.reshape({1, length(vec)})
    logit = pred_fn.(nm.params, x) |> Nx.squeeze() |> Nx.to_number()
    sigmoid(logit)
  end

  # --- Internal Training Loops ---

  defp build_vocab_table(encoder, uniq_texts) do
    # Index 0 is reserved for zero padding vector!
    vecs = if uniq_texts == [], do: [], else: BumblebeeBot.encode_texts(encoder, uniq_texts)
    zero_vec = List.duplicate(0.0, @emb_dim)

    vocab_map =
      uniq_texts
      |> Enum.with_index(1)
      |> Map.new()

    table = pack_2d_f32([zero_vec | vecs], length(uniq_texts) + 1, @emb_dim)
    {vocab_map, table}
  end

  defp train_value(
         train_ex,
         val_ex,
         ent_vocab_map,
         ent_vocab_tensor,
         epochs,
         batch_size,
         lr,
         decay,
         label_smooth,
         arch,
         init_vm
       ) do
    scaler =
      if init_vm do
        init_vm.state_scaler
      else
        train_ex
        |> Enum.take(15_000)
        |> Enum.map(& &1.s_vec)
        |> then(&pack_2d_f32(&1, length(&1), Features.state_dim()))
        |> fit_scaler()
      end

    packed_tr = pack_value_examples(train_ex, scaler, ent_vocab_map)
    packed_va = pack_value_examples(val_ex, scaler, ent_vocab_map)

    train_value_packed(
      scaler,
      packed_tr,
      packed_va,
      ent_vocab_tensor,
      epochs,
      batch_size,
      lr,
      decay,
      label_smooth,
      arch,
      init_vm
    )
  end

  defp train_value_packed(
         scaler,
         {tr_gx, tr_es, tr_eids, tr_em, tr_y, tr_w, _tr_yl},
         {va_gx, va_es, va_eids, va_em, _va_y, _va_w, va_y_list},
         ent_vocab_tensor,
         epochs,
         batch_size,
         lr,
         decay,
         label_smooth,
         arch,
         init_vm
       ) do
    model = build_value_model(Features.state_dim(), arch)
    {init_fn, pred_fn} = Axon.build(model, compiler: EXLA)

    n = elem(Nx.shape(tr_gx), 0)
    bs = min(batch_size, n)
    num_batches = div(n, bs)
    total_steps = max(epochs * num_batches, 1)
    lr_sched = Polaris.Schedules.cosine_decay(lr, decay_steps: total_steps, alpha: 0.08)
    {opt_init, opt_update} = Polaris.Optimizers.adamw(learning_rate: lr_sched, decay: decay)

    init_params =
      if init_vm do
        init_vm.params
      else
        init_in = %{
          "global_x" => Nx.slice_along_axis(tr_gx, 0, bs, axis: 0),
          "ent_stats" => Nx.slice_along_axis(tr_es, 0, bs, axis: 0),
          "ent_embs" =>
            Nx.take(ent_vocab_tensor, Nx.slice_along_axis(tr_eids, 0, bs, axis: 0), axis: 0),
          "ent_mask" => Nx.slice_along_axis(tr_em, 0, bs, axis: 0)
        }

        init_fn.(init_in, Axon.ModelState.empty())
      end

    opt_state = opt_init.(init_params)

    smooth_f = label_smooth * 1.0

    step_fn =
      EXLA.jit(fn params, ost, gx, es, eids, em, yb, wb, vocab ->
        e_embs = Nx.take(vocab, eids, axis: 0)
        yb_smooth = Nx.add(Nx.multiply(yb, 1.0 - smooth_f), 0.5 * smooth_f)

        {loss, grads} =
          Nx.Defn.value_and_grad(params, fn p ->
            logits =
              pred_fn.(p, %{
                "global_x" => gx,
                "ent_stats" => es,
                "ent_embs" => e_embs,
                "ent_mask" => em
              })

            weighted_bce_with_logits(logits, yb_smooth, wb)
          end)

        {updates, new_ost} = opt_update.(grads, ost, params)
        {Polaris.Updates.apply_updates(updates, params), new_ost, loss}
      end)

    eval_batch_fn =
      EXLA.jit(fn params, gx, es, eids, em, vocab ->
        e_embs = Nx.take(vocab, eids, axis: 0)

        pred_fn.(params, %{
          "global_x" => gx,
          "ent_stats" => es,
          "ent_embs" => e_embs,
          "ent_mask" => em
        })
        |> Nx.squeeze(axes: [-1])
      end)

    nv = elem(Nx.shape(va_gx), 0)
    val_bs = 256

    {best_params, best_metrics} =
      Enum.reduce(
        1..epochs,
        {init_params, opt_state, init_params, %{logloss: 99.0, acc: 0.0, brier: 1.0, n: nv}},
        fn ep, {params, ost, bp, bm} ->
          batches = Enum.shuffle(0..(n - 1)) |> Enum.chunk_every(bs, bs, :discard)

          {params, ost, ls} =
            batches
            |> Enum.with_index()
            |> Enum.reduce({params, ost, 0.0}, fn {b_idxs, b}, {p, o, acc} ->
              {p2, o2, loss} =
                step_fn.(
                  p,
                  o,
                  gather_host_rows(tr_gx, b_idxs),
                  gather_host_rows(tr_es, b_idxs),
                  gather_host_rows(tr_eids, b_idxs),
                  gather_host_rows(tr_em, b_idxs),
                  gather_host_rows(tr_y, b_idxs),
                  gather_host_rows(tr_w, b_idxs),
                  ent_vocab_tensor
                )

              l_num = Nx.to_number(loss)
              if rem(b, 20) == 19, do: :erlang.garbage_collect()
              {p2, o2, acc + l_num}
            end)

          :erlang.garbage_collect()

          val_logits =
            eval_in_chunks(nv, val_bs, fn st, len ->
              eval_batch_fn.(
                params,
                Nx.slice_along_axis(va_gx, st, len, axis: 0),
                Nx.slice_along_axis(va_es, st, len, axis: 0),
                Nx.slice_along_axis(va_eids, st, len, axis: 0),
                Nx.slice_along_axis(va_em, st, len, axis: 0),
                ent_vocab_tensor
              )
              |> Nx.to_flat_list()
            end)

          m = binary_metrics(Enum.zip(Enum.map(val_logits, &sigmoid/1), va_y_list))

          if rem(ep, 2) == 0 or ep == 1 or ep == epochs do
            IO.puts(
              "    [ent val ep #{ep}/#{epochs}] tr_loss=#{Float.round(ls / max(num_batches, 1), 4)} | val_acc=#{Float.round(m.acc * 100, 2)}% | val_brier=#{Float.round(m.brier, 4)} | val_ll=#{Float.round(m.logloss, 4)}"
            )
          end

          if m.logloss < bm.logloss, do: {params, ost, params, m}, else: {params, ost, bp, bm}
        end
      )
      |> then(fn {_p, _o, bp, bm} -> {bp, bm} end)

    {best_params, scaler, best_metrics}
  end

  defp train_policy(
         train_ex,
         val_ex,
         ent_vocab_map,
         ent_vocab_tensor,
         opt_vocab_map,
         opt_vocab_tensor,
         epochs,
         batch_size,
         lr,
         decay,
         arch,
         init_pm
       ) do
    tr_ok = Enum.filter(train_ex, &(length(&1.opt_rows) <= @max_k))
    va_ok = Enum.filter(val_ex, &(length(&1.opt_rows) <= @max_k))

    {s_scaler, o_scaler} =
      if init_pm do
        {init_pm.state_scaler, init_pm.opt_scaler}
      else
        ss =
          tr_ok
          |> Enum.take(10_000)
          |> Enum.map(& &1.s_vec)
          |> then(&pack_2d_f32(&1, length(&1), Features.state_dim()))
          |> fit_scaler()

        os =
          tr_ok
          |> Enum.take(6_000)
          |> Enum.flat_map(& &1.opt_rows)
          |> then(&pack_2d_f32(&1, length(&1), Features.combined_dim()))
          |> fit_scaler()

        {ss, os}
      end

    IO.puts(
      "    Binary-packing #{length(tr_ok)} train + #{length(va_ok)} val entity policy decisions..."
    )

    packed_tr = pack_policy_examples(tr_ok, s_scaler, o_scaler, ent_vocab_map, opt_vocab_map)
    packed_va = pack_policy_examples(va_ok, s_scaler, o_scaler, ent_vocab_map, opt_vocab_map)

    train_policy_packed(
      s_scaler,
      o_scaler,
      packed_tr,
      packed_va,
      ent_vocab_tensor,
      opt_vocab_tensor,
      epochs,
      batch_size,
      lr,
      decay,
      arch,
      init_pm
    )
  end

  defp train_policy_packed(
         s_scaler,
         o_scaler,
         {tr_gx, tr_es, tr_eids, tr_em, tr_os, tr_oids, tr_om, tr_p, tr_w},
         {va_gx, va_es, va_eids, va_em, va_os, va_oids, va_om, va_p, _va_w},
         ent_vocab_tensor,
         opt_vocab_tensor,
         epochs,
         batch_size,
         lr,
         decay,
         arch,
         init_pm
       ) do
    model = build_policy_model(Features.state_dim(), @max_k, arch)
    {init_fn, pred_fn} = Axon.build(model, compiler: EXLA)

    n = elem(Nx.shape(tr_gx), 0)
    bs = min(batch_size, n)
    num_batches = div(n, bs)
    total_steps = max(epochs * num_batches, 1)
    lr_sched = Polaris.Schedules.cosine_decay(lr, decay_steps: total_steps, alpha: 0.08)
    {opt_init, opt_update} = Polaris.Optimizers.adamw(learning_rate: lr_sched, decay: decay)

    init_params =
      if init_pm do
        init_pm.params
      else
        init_in = %{
          "global_x" => Nx.slice_along_axis(tr_gx, 0, bs, axis: 0),
          "ent_stats" => Nx.slice_along_axis(tr_es, 0, bs, axis: 0),
          "ent_embs" =>
            Nx.take(ent_vocab_tensor, Nx.slice_along_axis(tr_eids, 0, bs, axis: 0), axis: 0),
          "ent_mask" => Nx.slice_along_axis(tr_em, 0, bs, axis: 0),
          "opt_struct" => Nx.slice_along_axis(tr_os, 0, bs, axis: 0),
          "opt_embs" =>
            Nx.take(opt_vocab_tensor, Nx.slice_along_axis(tr_oids, 0, bs, axis: 0), axis: 0),
          "opt_mask" => Nx.slice_along_axis(tr_om, 0, bs, axis: 0)
        }

        init_fn.(init_in, Axon.ModelState.empty())
      end

    opt_state = opt_init.(init_params)

    step_fn =
      EXLA.jit(fn params, ost, gx, es, eids, em, os, oids, om, pb, wb, evocab, ovocab ->
        e_embs = Nx.take(evocab, eids, axis: 0)
        o_embs = Nx.take(ovocab, oids, axis: 0)

        {loss, grads} =
          Nx.Defn.value_and_grad(params, fn p ->
            logits =
              pred_fn.(p, %{
                "global_x" => gx,
                "ent_stats" => es,
                "ent_embs" => e_embs,
                "ent_mask" => em,
                "opt_struct" => os,
                "opt_embs" => o_embs,
                "opt_mask" => om
              })

            masked_soft_ce(logits, om, pb, wb)
          end)

        {updates, new_ost} = opt_update.(grads, ost, params)
        {Polaris.Updates.apply_updates(updates, params), new_ost, loss}
      end)

    eval_batch_fn =
      EXLA.jit(fn params, gx, es, eids, em, os, oids, om, pb, evocab, ovocab ->
        e_embs = Nx.take(evocab, eids, axis: 0)
        o_embs = Nx.take(ovocab, oids, axis: 0)

        logits =
          pred_fn.(params, %{
            "global_x" => gx,
            "ent_stats" => es,
            "ent_embs" => e_embs,
            "ent_mask" => em,
            "opt_struct" => os,
            "opt_embs" => o_embs,
            "opt_mask" => om
          })

        eval_policy_sums(logits, om, pb)
      end)

    nv = elem(Nx.shape(va_gx), 0)
    val_bs = 256

    {best_params, best_metrics} =
      Enum.reduce(
        1..epochs,
        {init_params, opt_state, init_params, %{kl: 99.0, top1: 0.0, n: nv}},
        fn ep, {params, ost, bp, bm} ->
          batches = Enum.shuffle(0..(n - 1)) |> Enum.chunk_every(bs, bs, :discard)

          {params, ost, ls} =
            batches
            |> Enum.with_index()
            |> Enum.reduce({params, ost, 0.0}, fn {b_idxs, b}, {p, o, acc} ->
              {p2, o2, loss} =
                step_fn.(
                  p,
                  o,
                  gather_host_rows(tr_gx, b_idxs),
                  gather_host_rows(tr_es, b_idxs),
                  gather_host_rows(tr_eids, b_idxs),
                  gather_host_rows(tr_em, b_idxs),
                  gather_host_rows(tr_os, b_idxs),
                  gather_host_rows(tr_oids, b_idxs),
                  gather_host_rows(tr_om, b_idxs),
                  gather_host_rows(tr_p, b_idxs),
                  gather_host_rows(tr_w, b_idxs),
                  ent_vocab_tensor,
                  opt_vocab_tensor
                )

              l_num = Nx.to_number(loss)
              if rem(b, 20) == 19, do: :erlang.garbage_collect()
              {p2, o2, acc + l_num}
            end)

          :erlang.garbage_collect()

          {kl_sum, top1_sum} =
            eval_sums_in_chunks(nv, val_bs, fn st, len ->
              {klt, t1t} =
                eval_batch_fn.(
                  params,
                  Nx.slice_along_axis(va_gx, st, len, axis: 0),
                  Nx.slice_along_axis(va_es, st, len, axis: 0),
                  Nx.slice_along_axis(va_eids, st, len, axis: 0),
                  Nx.slice_along_axis(va_em, st, len, axis: 0),
                  Nx.slice_along_axis(va_os, st, len, axis: 0),
                  Nx.slice_along_axis(va_oids, st, len, axis: 0),
                  Nx.slice_along_axis(va_om, st, len, axis: 0),
                  Nx.slice_along_axis(va_p, st, len, axis: 0),
                  ent_vocab_tensor,
                  opt_vocab_tensor
                )

              {Nx.to_number(klt), Nx.to_number(t1t)}
            end)

          m = %{kl: kl_sum / max(nv, 1), top1: top1_sum / max(nv, 1), n: nv}

          if rem(ep, 2) == 0 or ep == 1 or ep == epochs do
            IO.puts(
              "    [ent pol ep #{ep}/#{epochs}] tr_ce=#{Float.round(ls / max(num_batches, 1), 4)} | val_top1=#{Float.round(m.top1 * 100, 2)}% | val_kl=#{Float.round(m.kl, 4)}"
            )
          end

          if m.kl < bm.kl, do: {params, ost, params, m}, else: {params, ost, bp, bm}
        end
      )
      |> then(fn {_p, _o, bp, bm} -> {bp, bm} end)

    {best_params, s_scaler, o_scaler, best_metrics}
  end

  defp gather_host_rows(tensor, idx_list) do
    bin = Nx.to_binary(tensor)
    type = Nx.type(tensor)
    elem_bytes = div(elem(type, 1), 8)
    tail_dims = tensor |> Nx.shape() |> Tuple.to_list() |> tl()
    row_elems = Enum.reduce(tail_dims, 1, &(&1 * &2))
    row_bytes = row_elems * elem_bytes

    out_bin =
      for i <- idx_list, into: <<>> do
        :binary.part(bin, i * row_bytes, row_bytes)
      end

    Nx.from_binary(out_bin, type, backend: Nx.BinaryBackend)
    |> Nx.reshape(List.to_tuple([length(idx_list) | tail_dims]))
  end

  defp train_noul(train_ns, val_ns, epochs, batch_size, init_nm) do
    in_dim = length(hd(train_ns).vec)
    n = length(train_ns)
    nv = length(val_ns)
    x_tr_raw = pack_2d_f32(Enum.map(train_ns, & &1.vec), n, in_dim)
    y_tr = pack_2d_f32(Enum.map(train_ns, &[&1.prob]), n, 1)
    x_va_raw = pack_2d_f32(Enum.map(val_ns, & &1.vec), nv, in_dim)
    y_va = Enum.map(val_ns, &if(&1.prob >= 0.5, do: 1.0, else: 0.0))

    scaler = if init_nm, do: init_nm.scaler, else: fit_scaler(x_tr_raw)
    x_tr = apply_scaler(x_tr_raw, scaler)
    x_va = apply_scaler(x_va_raw, scaler)

    model = build_noul_model(in_dim)
    {init_fn, pred_fn} = Axon.build(model, compiler: EXLA)
    {opt_init, opt_update} = Polaris.Optimizers.adamw(learning_rate: 2.0e-3, decay: 3.0e-3)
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
            logits = pred_fn.(p, xb)
            bce_with_logits(logits, yb)
          end)

        {updates, new_ost} = opt_update.(grads, ost, params)
        {Polaris.Updates.apply_updates(updates, params), new_ost, loss}
      end)

    num_batches = div(n, bs)

    {best_params, best_metrics} =
      Enum.reduce(1..epochs, {init_params, opt_state, init_params, %{logloss: 99.0}}, fn _ep,
                                                                                         {params,
                                                                                          ost, bp,
                                                                                          bm} ->
        perm = pack_s32(Enum.shuffle(0..(n - 1)))
        x_shuf = Nx.take(x_tr, perm, axis: 0)
        y_shuf = Nx.take(y_tr, perm, axis: 0)

        {params, ost} =
          Enum.reduce(0..(num_batches - 1), {params, ost}, fn b, {p, o} ->
            st = b * bs

            {p2, o2, _} =
              step_fn.(
                p,
                o,
                Nx.slice_along_axis(x_shuf, st, bs, axis: 0),
                Nx.slice_along_axis(y_shuf, st, bs, axis: 0)
              )

            {p2, o2}
          end)

        val_logits = pred_fn.(params, x_va) |> Nx.squeeze(axes: [-1]) |> Nx.to_flat_list()
        m = binary_metrics(Enum.zip(Enum.map(val_logits, &sigmoid/1), y_va))
        if m.logloss < bm.logloss, do: {params, ost, params, m}, else: {params, ost, bp, bm}
      end)
      |> then(fn {_p, _o, bp, bm} -> {bp, bm} end)

    {best_params, scaler, best_metrics}
  end

  # --- Defn Loss & Metric Kernels ---

  defnp bce_with_logits(logits, targets) do
    pos = Nx.max(logits, 0.0)
    Nx.mean(pos - logits * targets + Nx.log1p(Nx.exp(-Nx.abs(logits))))
  end

  defnp weighted_bce_with_logits(logits, targets, weights) do
    pos = Nx.max(logits, 0.0)
    per_ex = Nx.squeeze(pos - logits * targets + Nx.log1p(Nx.exp(-Nx.abs(logits))), axes: [-1])
    Nx.sum(per_ex * weights) / Nx.max(Nx.sum(weights), 1.0)
  end

  defnp masked_soft_ce(logits, mask, target_probs, weights) do
    masked_logits = Nx.select(mask > 0.5, logits, -1.0e9)
    max_l = Nx.reduce_max(masked_logits, axes: [-1], keep_axes: true)
    shifted = masked_logits - max_l

    log_z =
      Nx.log(Nx.sum(Nx.select(mask > 0.5, Nx.exp(shifted), 0.0), axes: [-1], keep_axes: true))

    log_probs = shifted - log_z

    ce_per_dec = -Nx.sum(Nx.select(mask > 0.5, target_probs * log_probs, 0.0), axes: [-1])
    Nx.sum(ce_per_dec * weights) / Nx.max(Nx.sum(weights), 1.0)
  end

  defnp eval_policy_sums(logits, mask, target_probs) do
    masked_logits = Nx.select(mask > 0.5, logits, -1.0e9)
    max_l = Nx.reduce_max(masked_logits, axes: [-1], keep_axes: true)
    shifted = masked_logits - max_l

    log_z =
      Nx.log(Nx.sum(Nx.select(mask > 0.5, Nx.exp(shifted), 0.0), axes: [-1], keep_axes: true))

    log_probs = shifted - log_z

    safe_tp = Nx.max(target_probs, 1.0e-7)

    kl_terms =
      Nx.select(
        mask > 0.5 and target_probs > 1.0e-7,
        target_probs * (Nx.log(safe_tp) - log_probs),
        0.0
      )

    kl_sum = Nx.sum(kl_terms)
    pred_top = Nx.argmax(masked_logits, axis: -1)
    true_top = Nx.argmax(Nx.select(mask > 0.5, target_probs, -1.0), axis: -1)
    top1_sum = Nx.sum(Nx.as_type(Nx.equal(pred_top, true_top), :f32))
    {kl_sum, top1_sum}
  end

  # --- Binary Packing Helpers ---

  defp pack_value_examples(examples, scaler, ent_vocab_map) do
    n = length(examples)
    s_dim = Features.state_dim()
    zero_es_bin = :binary.copy(<<0.0::float-native-32>>, @e_stat_dim)
    means = scaler.mean
    stds = scaler.std

    {ga, esa, eia, ema, ya, wa, y_list} =
      Enum.reduce(examples, {[], [], [], [], [], [], []}, fn ex,
                                                             {ga, esa, eia, ema, ya, wa, yl} ->
        {es_bin, eids_bin, em_bin} =
          pack_single_entities(ex.e_stats, ex.e_texts, ent_vocab_map, zero_es_bin)

        g_bin = std_row_to_bin(ex.s_vec, means, stds)
        y = ex.y * 1.0
        w = Map.get(ex, :weight, 1.0) * 1.0

        {[g_bin | ga], [es_bin | esa], [eids_bin | eia], [em_bin | ema],
         [<<y::float-native-32>> | ya], [<<w::float-native-32>> | wa], [y | yl]}
      end)

    gx =
      ga
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, s_dim})

    es =
      esa
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, @max_e, @e_stat_dim})

    eids =
      eia
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:s32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, @max_e})

    em =
      ema
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, @max_e})

    yt =
      ya
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, 1})

    wt =
      wa
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)

    {gx, es, eids, em, yt, wt, Enum.reverse(y_list)}
  end

  # Clean helper returning tensor yt + float list separately for train vs val
  defp pack_policy_examples(decs, s_scaler, o_scaler, ent_vocab_map, opt_vocab_map) do
    n = length(decs)
    s_dim = Features.state_dim()
    c_dim = Features.combined_dim()
    zero_es_bin = :binary.copy(<<0.0::float-native-32>>, @e_stat_dim)
    zero_orow_bin = :binary.copy(<<0.0::float-native-32>>, c_dim)
    sm = s_scaler.mean
    ss = s_scaler.std
    om = o_scaler.mean
    os_std = o_scaler.std

    {ga, esa, eia, ema, osa, oia, oma, pa, wa} =
      Enum.reduce(decs, {[], [], [], [], [], [], [], [], []}, fn dec,
                                                                 {ga, esa, eia, ema, osa, oia,
                                                                  oma, pa, wa} ->
        {es_bin, eids_bin, em_bin} =
          pack_single_entities(dec.e_stats, dec.e_texts, ent_vocab_map, zero_es_bin)

        g_bin = std_row_to_bin(dec.s_vec, sm, ss)
        k = length(dec.opt_rows)
        pad_n = @max_k - k

        orows_bin = Enum.map(dec.opt_rows, &std_row_to_bin(&1, om, os_std))
        pad_orows = if pad_n > 0, do: :binary.copy(zero_orow_bin, pad_n), else: <<>>

        oids_bin =
          for(
            t <- dec.opt_texts,
            into: <<>>,
            do: <<Map.get(opt_vocab_map, BumblebeeBot.normalize_text(t), 0)::signed-native-32>>
          ) <>
            :binary.copy(<<0::signed-native-32>>, pad_n)

        om_bin =
          :binary.copy(<<1.0::float-native-32>>, k) <>
            :binary.copy(<<0.0::float-native-32>>, pad_n)

        prob_bin =
          for(pr <- dec.probs, into: <<>>, do: <<pr::float-native-32>>) <>
            :binary.copy(<<0.0::float-native-32>>, pad_n)

        w = Map.get(dec, :weight, if(Map.get(dec, :won?, true), do: 1.25, else: 0.85)) * 1.0

        {[g_bin | ga], [es_bin | esa], [eids_bin | eia], [em_bin | ema],
         [[orows_bin, pad_orows] | osa], [oids_bin | oia], [om_bin | oma], [prob_bin | pa],
         [<<w::float-native-32>> | wa]}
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

  defp pack_single_entities(e_stats, e_texts, vocab_map, zero_es_bin) do
    ke = min(length(e_stats), @max_e)
    pad_e = @max_e - ke

    es_bins =
      e_stats
      |> Enum.take(ke)
      |> Enum.map(fn row -> for v <- row, into: <<>>, do: <<v::float-native-32>> end)

    pad_es = if pad_e > 0, do: :binary.copy(zero_es_bin, pad_e), else: <<>>

    eids_bin =
      e_texts
      |> Enum.take(ke)
      |> Enum.into(<<>>, fn t -> <<Map.get(vocab_map, t, 0)::signed-native-32>> end)
      |> then(&(&1 <> :binary.copy(<<0::signed-native-32>>, pad_e)))

    em_bin =
      :binary.copy(<<1.0::float-native-32>>, ke) <>
        :binary.copy(<<0.0::float-native-32>>, pad_e)

    {[es_bins, pad_es], eids_bin, em_bin}
  end

  defp pad_entities_live(encoder, e_stats, e_texts) do
    ke = min(length(e_stats), @max_e)
    pad_e = @max_e - ke
    zero_es = List.duplicate(0.0, @e_stat_dim)
    zero_ee = List.duplicate(0.0, @emb_dim)

    embs =
      if ke == 0,
        do: [],
        else: BumblebeeBot.encode_texts(encoder, Enum.take(e_texts, ke))

    {
      Enum.take(e_stats, ke) ++ List.duplicate(zero_es, pad_e),
      embs ++ List.duplicate(zero_ee, pad_e),
      List.duplicate(1.0, ke) ++ List.duplicate(0.0, pad_e)
    }
  end

  defp eval_in_chunks(0, _chunk_size, _fun), do: []

  defp eval_in_chunks(total, chunk_size, fun) do
    0..(total - 1)//chunk_size
    |> Enum.flat_map(fn st ->
      len = min(chunk_size, total - st)
      fun.(st, len)
    end)
  end

  defp eval_sums_in_chunks(0, _chunk_size, _fun), do: {0.0, 0.0}

  defp eval_sums_in_chunks(total, chunk_size, fun) do
    0..(total - 1)//chunk_size
    |> Enum.reduce({0.0, 0.0}, fn st, {a1, a2} ->
      len = min(chunk_size, total - st)
      {v1, v2} = fun.(st, len)
      {a1 + v1, a2 + v2}
    end)
  end

  defp fit_scaler(x_tensor) do
    mean = Nx.mean(x_tensor, axes: [0])
    var = Nx.variance(x_tensor, axes: [0])
    std = Nx.sqrt(Nx.add(var, 1.0e-6))

    %{
      mean: Nx.to_flat_list(mean),
      std: Nx.to_flat_list(std) |> Enum.map(&if abs(&1) < 1.0e-5, do: 1.0, else: &1)
    }
  end

  defp apply_scaler(x_tensor, %{mean: m, std: s}) do
    Nx.divide(Nx.subtract(x_tensor, Nx.tensor(m, type: :f32)), Nx.tensor(s, type: :f32))
  end

  defp standardize_vec(vec, %{mean: m, std: s}), do: std_loop(vec, m, s)
  defp std_loop([], _, _), do: []
  defp std_loop([x | xr], [m | mr], [s | sr]), do: [(x - m) / s | std_loop(xr, mr, sr)]

  defp std_row_to_bin(row, means, stds), do: std_bin_loop(row, means, stds, <<>>)
  defp std_bin_loop([], _, _, acc), do: acc

  defp std_bin_loop([x | xr], [m | mr], [s | sr], acc) do
    v = (x - m) / s
    std_bin_loop(xr, mr, sr, <<acc::binary, v::float-native-32>>)
  end

  defp pack_2d_f32(rows, n, d) do
    bin =
      rows
      |> Enum.map(fn row -> for v <- row, into: <<>>, do: <<v::float-native-32>> end)
      |> IO.iodata_to_binary()

    Nx.from_binary(bin, :f32) |> Nx.reshape({n, d})
  end

  defp pack_3d_f32(mat_list, n, k, d) do
    bin =
      mat_list
      |> Enum.map(fn rows ->
        Enum.map(rows, fn row -> for v <- row, into: <<>>, do: <<v::float-native-32>> end)
      end)
      |> IO.iodata_to_binary()

    Nx.from_binary(bin, :f32) |> Nx.reshape({n, k, d})
  end

  defp pack_s32(ints) do
    bin = for i <- ints, into: <<>>, do: <<i::signed-native-32>>
    Nx.from_binary(bin, :s32, backend: Nx.BinaryBackend)
  end

  defp binary_metrics(pairs) do
    n = length(pairs)

    if n == 0 do
      %{acc: 0.0, brier: 0.0, logloss: 0.0, n: 0}
    else
      {a, b, l} =
        Enum.reduce(pairs, {0, 0.0, 0.0}, fn {p, y}, {aa, bb, ll} ->
          pc = p |> max(1.0e-6) |> min(1.0 - 1.0e-6)
          hit = if (pc >= 0.5 and y >= 0.5) or (pc < 0.5 and y < 0.5), do: 1, else: 0

          {aa + hit, bb + (pc - y) * (pc - y),
           ll - (y * :math.log(pc) + (1.0 - y) * :math.log(1.0 - pc))}
        end)

      %{acc: a / n, brier: b / n, logloss: l / n, n: n}
    end
  end

  defp sigmoid(z) do
    zc = z |> max(-25.0) |> min(25.0)
    1.0 / (1.0 + :math.exp(-zc))
  end

  defp softmax(logits) do
    m = Enum.max(logits)
    exps = Enum.map(logits, &:math.exp(max(&1 - m, -30.0)))
    s = Enum.sum(exps)
    Enum.map(exps, &(&1 / s))
  end
end

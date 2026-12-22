defmodule PremeMl.NativeNN.Model do
  @moduledoc """
  Shared-trunk Relational Entity Graph-Transformer + Value head in Axon/Nx.Defn
  operating directly on `PremeMl.NativeNN.Tensorizer` tensors.

  Architecture:
    1. Edge-biased multi-head self-attention across `[GLOBAL, ME, OPP, cards...]`
       (every visible card attends to every other visible card, with learned
       per-head additive logit bias from the 14 directed engine edge channels).
    2. Post-trunk LayerNorm + Zone-aware pooling (separate masked mean/max
       pools for active zones, hand, and graveyard/exile to prevent graveyard
       dilution).
    3. Residual Value head `V(s)` (also buildable standalone via `build_value_model/1`
       sharing identical trunk parameter names for fast batched Search leaf eval).
    4. Policy head: scatter-free exact `src`/`dst` node gather + bilinear
       `h_src * h_dst` interaction + board cross-attention + cross-action
       self-attention across all competing legal moves.
  """

  import Nx.Defn
  alias PremeMl.NativeNN.Tensorizer

  @presets %{
    tiny: %{d_model: 64, num_heads: 4, num_layers: 2},
    base: %{d_model: 128, num_heads: 8, num_layers: 3}
  }

  def preset(name) when is_map_key(@presets, name), do: Map.fetch!(@presets, name)

  def config(opts \\ []) do
    base =
      case Keyword.get(opts, :preset, :base) do
        name when is_atom(name) -> preset(name)
        map when is_map(map) -> map
      end

    %{
      d_model: Keyword.get(opts, :d_model, base.d_model),
      num_heads: Keyword.get(opts, :num_heads, base.num_heads),
      num_layers: Keyword.get(opts, :num_layers, base.num_layers),
      dropout: Keyword.get(opts, :dropout, Map.get(base, :dropout, 0.0)) * 1.0
    }
  end

  @doc """
  Builds the joint Policy + Value Axon model returning
  `Axon.container(%{policy_logits: logits, value_logit: value_logit})`.
  """
  def build_policy_value_model(opts \\ []) do
    cfg = config(opts)
    d = cfg.d_model
    h = cfg.num_heads
    drop = Map.get(cfg, :dropout, 0.0)

    {nodes_norm, node_mask, state_ctx, value_logit} = build_trunk(cfg)

    act_x = Axon.input("act_x", shape: {nil, nil, Tensorizer.act_dim()})
    act_mask = Axon.input("act_mask", shape: {nil, nil})
    src_idx = Axon.input("src_idx", shape: {nil, nil})
    src_valid = Axon.input("src_valid", shape: {nil, nil})
    dst_idx = Axon.input("dst_idx", shape: {nil, nil})
    dst_valid = Axon.input("dst_valid", shape: {nil, nil})

    act_h =
      act_x
      |> Axon.dense(d, name: "nt_pol_act_proj")
      |> Axon.layer_norm(name: "nt_pol_act_ln")
      |> Axon.activation(:silu)

    gathered =
      Axon.layer(
        &gather_src_dst_and_ctx/7,
        [nodes_norm, src_idx, src_valid, dst_idx, dst_valid, state_ctx],
        name: "nt_pol_gather"
      )

    opt_h0 =
      Axon.concatenate([act_h, gathered], axis: -1)
      |> Axon.dense(d, name: "nt_pol_fuse")
      |> Axon.layer_norm(name: "nt_pol_fuse_ln")
      |> Axon.activation(:silu)
      |> maybe_dropout(drop, "nt_pol_fuse_drop")
      |> mask_seq(act_mask, "nt_pol_fuse_mask")

    # 1-layer Board Cross-Attention: each candidate queries all contextualized board nodes
    opt_h1 = cross_attn_block(opt_h0, nodes_norm, act_mask, node_mask, "nt_pol_xattn", d, h)

    # 1-layer Cross-Action Self-Attention: competing legal moves compare against each other
    opt_h2 = action_self_attn_block(opt_h1, act_mask, "nt_pol_act_sa", d, h)

    policy_logits =
      opt_h2
      |> Axon.layer_norm(name: "nt_pol_out_ln")
      |> Axon.dense(div(d, 2), name: "nt_pol_out_1")
      |> Axon.activation(:silu)
      |> Axon.dense(1, name: "nt_pol_out_2")
      |> Axon.nx(fn t -> Nx.squeeze(t, axes: [-1]) end, name: "nt_pol_squeeze")

    Axon.container(%{policy_logits: policy_logits, value_logit: value_logit})
  end

  @doc """
  Builds the standalone Value-only Axon model sharing exact trunk and value-head
  layer names (`"nt_..."`) with `build_policy_value_model/1` so the same trained
  parameter map evaluates leaves independently of action bucket size `A`.
  """
  def build_value_model(opts \\ []) do
    cfg = config(opts)
    {_nodes_norm, _node_mask, _state_ctx, value_logit} = build_trunk(cfg)
    value_logit
  end

  # --- Shared Trunk ---

  defp build_trunk(%{d_model: d, num_heads: h, num_layers: num_layers} = cfg) do
    drop = Map.get(cfg, :dropout, 0.0)
    global_x = Axon.input("global_x", shape: {nil, Tensorizer.global_dim()})
    node_x = Axon.input("node_x", shape: {nil, nil, Tensorizer.node_dim()})
    node_mask = Axon.input("node_mask", shape: {nil, nil})
    active_mask = Axon.input("active_mask", shape: {nil, nil})
    hand_mask = Axon.input("hand_mask", shape: {nil, nil})
    gy_mask = Axon.input("gy_mask", shape: {nil, nil})
    edge_u16 = Axon.input("edge_u16", shape: {nil, nil, nil})

    global_proj =
      global_x
      |> Axon.dense(d, name: "nt_global_proj")
      |> Axon.layer_norm(name: "nt_global_ln")
      |> Axon.activation(:silu)

    node_proj =
      node_x
      |> Axon.dense(d, name: "nt_node_proj")
      |> Axon.layer_norm(name: "nt_node_ln")
      |> Axon.activation(:silu)

    # Inject global projection into slot 0 ([GLOBAL]) and zero padded nodes
    seq0 =
      Axon.layer(&inject_global_slot0/4, [node_proj, global_proj, node_mask],
        name: "nt_inject_global"
      )

    edge_bits = Axon.nx(edge_u16, &unpack_edge_u16/1, name: "nt_unpack_edges")

    seq =
      Enum.reduce(1..num_layers, seq0, fn idx, acc ->
        edge_self_attn_block(acc, node_mask, edge_bits, "nt_sa#{idx}", d, h, drop)
      end)

    # Post-trunk LayerNorm keeps node embeddings bounded before pooling & bilinear gather
    nodes_norm =
      seq
      |> Axon.layer_norm(name: "nt_post_ln")
      |> mask_seq(node_mask, "nt_post_mask")

    pooled_raw =
      Axon.layer(
        &zone_aware_pool/5,
        [nodes_norm, active_mask, hand_mask, gy_mask],
        name: "nt_zone_pool"
      )

    state_ctx =
      pooled_raw
      |> Axon.dense(d * 2, name: "nt_pool_fc1")
      |> Axon.layer_norm(name: "nt_pool_ln1")
      |> Axon.activation(:silu)
      |> maybe_dropout(drop, "nt_pool_drop1")
      |> Axon.dense(d, name: "nt_pool_fc2")
      |> Axon.layer_norm(name: "nt_pool_ln2")
      |> Axon.activation(:silu)

    # Value head with dedicated residual global branch
    g_val =
      global_x
      |> Axon.dense(d, name: "nt_val_g1")
      |> Axon.layer_norm(name: "nt_val_gln1")
      |> Axon.activation(:silu)

    value_logit =
      Axon.concatenate([state_ctx, g_val], axis: -1)
      |> Axon.dense(d, name: "nt_val_fc1")
      |> Axon.layer_norm(name: "nt_val_ln1")
      |> Axon.activation(:silu)
      |> maybe_dropout(drop, "nt_val_drop1")
      |> Axon.dense(div(d, 2), name: "nt_val_fc2")
      |> Axon.activation(:silu)
      |> maybe_dropout(drop, "nt_val_drop2")
      |> Axon.dense(1, name: "nt_val_out")
      |> Axon.nx(fn t -> Nx.squeeze(t, axes: [-1]) end, name: "nt_val_squeeze")

    {nodes_norm, node_mask, state_ctx, value_logit}
  end

  # --- Transformer Blocks ---

  defp edge_self_attn_block(x, mask, edge_bits, prefix, d, num_heads, drop) do
    xn = Axon.layer_norm(x, name: "#{prefix}_ln1")
    q = Axon.dense(xn, d, name: "#{prefix}_q")
    k = Axon.dense(xn, d, name: "#{prefix}_k")
    v = Axon.dense(xn, d, name: "#{prefix}_v")
    eb = Axon.dense(edge_bits, num_heads, name: "#{prefix}_eb")

    attn =
      Axon.layer(&biased_mha/6, [q, k, v, mask, eb],
        name: "#{prefix}_mha",
        num_heads: num_heads
      )
      |> Axon.dense(d, name: "#{prefix}_out")

    h1 = Axon.add(x, attn) |> mask_seq(mask, "#{prefix}_m1")

    ff =
      h1
      |> Axon.layer_norm(name: "#{prefix}_ln2")
      |> Axon.dense(d * 2, name: "#{prefix}_ff1")
      |> Axon.activation(:silu)
      |> maybe_dropout(drop, "#{prefix}_drop")
      |> Axon.dense(d, name: "#{prefix}_ff2")

    Axon.add(h1, ff) |> mask_seq(mask, "#{prefix}_m2")
  end

  defp maybe_dropout(layer, rate, name) when is_number(rate) and rate > 0.0 do
    Axon.dropout(layer, rate: rate, name: name)
  end

  defp maybe_dropout(layer, _rate, _name), do: layer

  defp cross_attn_block(q_in, kv_in, q_mask, kv_mask, prefix, d, num_heads) do
    qn = Axon.layer_norm(q_in, name: "#{prefix}_ln_q")
    kvn = Axon.layer_norm(kv_in, name: "#{prefix}_ln_kv")
    q = Axon.dense(qn, d, name: "#{prefix}_q")
    k = Axon.dense(kvn, d, name: "#{prefix}_k")
    v = Axon.dense(kvn, d, name: "#{prefix}_v")

    attn =
      Axon.layer(&standard_mha/5, [q, k, v, kv_mask],
        name: "#{prefix}_mha",
        num_heads: num_heads
      )
      |> Axon.dense(d, name: "#{prefix}_out")

    h1 = Axon.add(q_in, attn) |> mask_seq(q_mask, "#{prefix}_m1")

    ff =
      h1
      |> Axon.layer_norm(name: "#{prefix}_ln2")
      |> Axon.dense(d * 2, name: "#{prefix}_ff1")
      |> Axon.activation(:silu)
      |> Axon.dense(d, name: "#{prefix}_ff2")

    Axon.add(h1, ff) |> mask_seq(q_mask, "#{prefix}_m2")
  end

  defp action_self_attn_block(x, mask, prefix, d, num_heads) do
    xn = Axon.layer_norm(x, name: "#{prefix}_ln1")
    q = Axon.dense(xn, d, name: "#{prefix}_q")
    k = Axon.dense(xn, d, name: "#{prefix}_k")
    v = Axon.dense(xn, d, name: "#{prefix}_v")

    attn =
      Axon.layer(&standard_mha/5, [q, k, v, mask],
        name: "#{prefix}_mha",
        num_heads: num_heads
      )
      |> Axon.dense(d, name: "#{prefix}_out")

    h1 = Axon.add(x, attn) |> mask_seq(mask, "#{prefix}_m1")

    ff =
      h1
      |> Axon.layer_norm(name: "#{prefix}_ln2")
      |> Axon.dense(d * 2, name: "#{prefix}_ff1")
      |> Axon.activation(:silu)
      |> Axon.dense(d, name: "#{prefix}_ff2")

    Axon.add(h1, ff) |> mask_seq(mask, "#{prefix}_m2")
  end

  defp mask_seq(seq, mask, name) do
    Axon.layer(&apply_seq_mask/3, [seq, mask], name: name)
  end

  # --- Defn Kernels ---

  defnp apply_seq_mask(x, mask, _opts) do
    x * Nx.new_axis(mask, -1)
  end

  defnp inject_global_slot0(node_proj, global_proj, node_mask, _opts) do
    {_b, n, _d} = Nx.shape(node_proj)
    slot0 = Nx.equal(Nx.iota({1, n, 1}), 0) |> Nx.as_type(:f32)
    injected = node_proj + Nx.new_axis(global_proj, 1) * slot0
    injected * Nx.new_axis(node_mask, -1)
  end

  defnp unpack_edge_u16(u16) do
    # u16: {B, N, N} (:u16) -> {B, N, N, 14} (:f32)
    shifts = Nx.iota({1, 1, 1, 14}, type: :u16)
    Nx.as_type(Nx.bitwise_and(Nx.right_shift(Nx.new_axis(u16, -1), shifts), 1) > 0, :f32)
  end

  defnp biased_mha(q, k, v, key_mask, edge_bias, opts) do
    num_heads = opts[:num_heads]
    {b, lq, d} = Nx.shape(q)
    {_, lk, _} = Nx.shape(k)
    dh = div(d, num_heads)

    q_h = q |> Nx.reshape({b, lq, num_heads, dh}) |> Nx.transpose(axes: [0, 2, 1, 3])
    k_h = k |> Nx.reshape({b, lk, num_heads, dh}) |> Nx.transpose(axes: [0, 2, 1, 3])
    v_h = v |> Nx.reshape({b, lk, num_heads, dh}) |> Nx.transpose(axes: [0, 2, 1, 3])

    scale = Nx.sqrt(Nx.as_type(dh, :f32))
    # edge_bias: {B, N, N, H} -> {B, H, N, N}; added BEFORE key masking!
    eb_h = Nx.transpose(edge_bias, axes: [0, 3, 1, 2])
    scores = Nx.dot(q_h, [3], [0, 1], k_h, [3], [0, 1]) / scale + eb_h

    m = Nx.reshape(key_mask, {b, 1, 1, lk})
    masked_scores = Nx.select(Nx.broadcast(m > 0.5, Nx.shape(scores)), scores, -1.0e9)

    max_s = stop_grad(Nx.reduce_max(masked_scores, axes: [-1], keep_axes: true))
    exps = Nx.exp(masked_scores - max_s) * Nx.broadcast(m, Nx.shape(scores))
    weights = exps / Nx.max(Nx.sum(exps, axes: [-1], keep_axes: true), 1.0e-9)

    out_h = Nx.dot(weights, [3], [0, 1], v_h, [2], [0, 1])
    out_h |> Nx.transpose(axes: [0, 2, 1, 3]) |> Nx.reshape({b, lq, d})
  end

  defnp standard_mha(q, k, v, key_mask, opts) do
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

    max_s = stop_grad(Nx.reduce_max(masked_scores, axes: [-1], keep_axes: true))
    exps = Nx.exp(masked_scores - max_s) * Nx.broadcast(m, Nx.shape(scores))
    weights = exps / Nx.max(Nx.sum(exps, axes: [-1], keep_axes: true), 1.0e-9)

    out_h = Nx.dot(weights, [3], [0, 1], v_h, [2], [0, 1])
    out_h |> Nx.transpose(axes: [0, 2, 1, 3]) |> Nx.reshape({b, lq, d})
  end

  defnp zone_aware_pool(nodes, active_mask, hand_mask, gy_mask, _opts) do
    tok_g = Nx.slice_along_axis(nodes, 0, 1, axis: 1) |> Nx.squeeze(axes: [1])
    tok_me = Nx.slice_along_axis(nodes, 1, 1, axis: 1) |> Nx.squeeze(axes: [1])
    tok_opp = Nx.slice_along_axis(nodes, 2, 1, axis: 1) |> Nx.squeeze(axes: [1])

    {act_mean, act_max} = safe_masked_mean_max(nodes, active_mask)
    {hnd_mean, hnd_max} = safe_masked_mean_max(nodes, hand_mask)
    {gy_mean, gy_max} = safe_masked_mean_max(nodes, gy_mask)

    Nx.concatenate(
      [tok_g, tok_me, tok_opp, act_mean, act_max, hnd_mean, hnd_max, gy_mean, gy_max],
      axis: -1
    )
  end

  defnp safe_masked_mean_max(nodes, mask) do
    {_b, n, _d} = Nx.shape(nodes)
    m3 = Nx.new_axis(mask, -1)
    cnt = Nx.sum(m3, axes: [1])
    mean_v = Nx.sum(nodes * m3, axes: [1]) / Nx.max(cnt, 1.0)

    # Use stop_grad(argmax) one-hot gather instead of differentiating through
    # Nx.reduce_max (avoids Nx grad's `0/0 = NaN` when XLA CUDA fuses LayerNorm
    # differently between `x` and `reduce_max(x)`). Forward value is bit-identical.
    neg_inf = Nx.broadcast(-1.0e9, Nx.shape(nodes))
    masked_n = Nx.select(Nx.broadcast(m3 > 0.5, Nx.shape(nodes)), nodes, neg_inf)
    argmax_idx = stop_grad(Nx.argmax(masked_n, axis: 1, keep_axis: true))
    slot_iota = Nx.iota({1, n, 1}, type: Nx.type(argmax_idx))
    one_hot_max = Nx.as_type(Nx.equal(slot_iota, argmax_idx), :f32)
    max_v = Nx.sum(nodes * one_hot_max * m3, axes: [1])
    {mean_v, max_v}
  end

  defnp gather_src_dst_and_ctx(
          nodes_norm,
          src_idx,
          src_valid,
          dst_idx,
          dst_valid,
          state_ctx,
          _opts
        ) do
    # Scatter-free one-hot gather: {B, A, N} x {B, N, D} -> {B, A, D}
    {b, n, d} = Nx.shape(nodes_norm)
    {_, a} = Nx.shape(src_idx)
    iota = Nx.iota({1, 1, n}, type: :s32)

    src_oh =
      Nx.as_type(Nx.equal(Nx.new_axis(src_idx, -1), iota), :f32) * Nx.new_axis(src_valid, -1)

    dst_oh =
      Nx.as_type(Nx.equal(Nx.new_axis(dst_idx, -1), iota), :f32) * Nx.new_axis(dst_valid, -1)

    h_src = Nx.dot(src_oh, [2], [0], nodes_norm, [1], [0])
    h_dst = Nx.dot(dst_oh, [2], [0], nodes_norm, [1], [0])
    h_prod = h_src * h_dst
    ctx_b = Nx.broadcast(Nx.new_axis(state_ctx, 1), {b, a, d})

    Nx.concatenate([h_src, h_dst, h_prod, ctx_b], axis: -1)
  end
end

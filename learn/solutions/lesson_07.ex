defmodule PremeMl.Learn.Lesson07 do
  @moduledoc """
  Reference solution for Lesson 07 — Structural Grounding & Option-to-Entity Link Transformers (`EntityLinkBot`).
  """

  import Nx.Defn

  @spec compute_option_entity_links_sparse([String.t()], [String.t()], [atom()], pos_integer()) ::
          [{non_neg_integer(), non_neg_integer(), non_neg_integer()}]
  def compute_option_entity_links_sparse(option_texts, safe_names, zone_tags, max_k \\ 16) do
    ent_info =
      safe_names
      |> Enum.zip(zone_tags)
      |> Enum.with_index()
      |> Enum.flat_map(fn {{name, ztag}, e_idx} ->
        down = name |> to_string() |> String.trim() |> String.downcase()
        if String.length(down) >= 3, do: [{e_idx, down, ztag}], else: []
      end)

    if ent_info == [] do
      []
    else
      option_texts
      |> Enum.take(max_k)
      |> Enum.with_index()
      |> Enum.flat_map(fn {opt_text, k_idx} ->
        opt_down = opt_text |> to_string() |> String.downcase()
        {prefix, suffix, explicit_target_opt?} = split_action_target(opt_down)

        hand_cast_opt? =
          String.starts_with?(opt_down, "cast ") or String.starts_with?(opt_down, "play ")

        Enum.flat_map(ent_info, fn {e_idx, name_down, ztag} ->
          if String.contains?(opt_down, name_down) do
            in_pre? = String.contains?(prefix, name_down)
            in_suf? = String.contains?(suffix, name_down)

            is_tgt? = in_suf? or (explicit_target_opt? and in_pre?)
            is_src? = in_pre? and not explicit_target_opt?
            is_hcast? = ztag == :my_hand and is_src? and hand_cast_opt?

            mask =
              1 +
                if(is_src?, do: 2, else: 0) +
                if(is_tgt?, do: 4, else: 0) +
                if(is_hcast?, do: 8, else: 0)

            [{k_idx, e_idx, mask}]
          else
            []
          end
        end)
      end)
    end
  end

  @spec pack_links_u8(
          [{non_neg_integer(), non_neg_integer(), non_neg_integer()}],
          pos_integer(),
          pos_integer()
        ) :: Nx.Tensor.t()
  def pack_links_u8(sparse_links, max_k, max_e) do
    map =
      Enum.reduce(sparse_links, %{}, fn {k, e, m}, acc ->
        if k < max_k and e < max_e,
          do: Map.update(acc, {k, e}, m, &Bitwise.bor(&1, m)),
          else: acc
      end)

    bin =
      for k <- 0..(max_k - 1), e <- 0..(max_e - 1), into: <<>> do
        <<Map.get(map, {k, e}, 0)::unsigned-8>>
      end

    Nx.from_binary(bin, :u8) |> Nx.reshape({1, max_k, max_e})
  end

  @spec unpack_links_u8(Nx.Tensor.t()) :: Nx.Tensor.t()
  defn unpack_links_u8(u8_masks) do
    b0 = Nx.as_type(Nx.bitwise_and(u8_masks, 1) > 0, :f32)
    b1 = Nx.as_type(Nx.bitwise_and(u8_masks, 2) > 0, :f32)
    b2 = Nx.as_type(Nx.bitwise_and(u8_masks, 4) > 0, :f32)
    b3 = Nx.as_type(Nx.bitwise_and(u8_masks, 8) > 0, :f32)
    Nx.stack([b0, b1, b2, b3], axis: -1)
  end

  @spec link_multi_head_attn(
          Nx.Tensor.t(),
          Nx.Tensor.t(),
          Nx.Tensor.t(),
          Nx.Tensor.t(),
          Nx.Tensor.t(),
          keyword()
        ) :: Nx.Tensor.t()
  defn link_multi_head_attn(q, k, v, key_mask, link_bias_e, opts \\ [num_heads: 4]) do
    num_heads = opts[:num_heads]
    {b, lq, d} = Nx.shape(q)
    {_, lk, _} = Nx.shape(k)
    dh = div(d, num_heads)

    q_h = q |> Nx.reshape({b, lq, num_heads, dh}) |> Nx.transpose(axes: [0, 2, 1, 3])
    k_h = k |> Nx.reshape({b, lk, num_heads, dh}) |> Nx.transpose(axes: [0, 2, 1, 3])
    v_h = v |> Nx.reshape({b, lk, num_heads, dh}) |> Nx.transpose(axes: [0, 2, 1, 3])

    scale = Nx.sqrt(Nx.as_type(dh, :f32))
    scores = Nx.dot(q_h, [3], [0, 1], k_h, [3], [0, 1]) / scale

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

  @spec gather_linked_entities(Nx.Tensor.t(), Nx.Tensor.t()) :: Nx.Tensor.t()
  defn gather_linked_entities(ent_tokens, opt_links) do
    {_, total_len, _} = Nx.shape(ent_tokens)
    max_e = total_len - 1
    ents = Nx.slice_along_axis(ent_tokens, 1, max_e, axis: 1)

    src_w = Nx.slice_along_axis(opt_links, 1, 1, axis: 3) |> Nx.squeeze(axes: [3])
    tgt_w = Nx.slice_along_axis(opt_links, 2, 1, axis: 3) |> Nx.squeeze(axes: [3])

    src_norm = src_w / Nx.max(Nx.sum(src_w, axes: [-1], keep_axes: true), 1.0)
    tgt_norm = tgt_w / Nx.max(Nx.sum(tgt_w, axes: [-1], keep_axes: true), 1.0)

    src_ctx = Nx.dot(src_norm, [2], [0], ents, [1], [0])
    tgt_ctx = Nx.dot(tgt_norm, [2], [0], ents, [1], [0])
    Nx.concatenate([src_ctx, tgt_ctx], axis: -1)
  end

  defp split_action_target(opt_down) do
    cond do
      String.starts_with?(opt_down, "target:") or String.starts_with?(opt_down, "target ") or
          String.starts_with?(opt_down, "choose ") ->
        {opt_down, opt_down, true}

      true ->
        case Regex.split(
               ~r/\s+(?:targeting|target|->|blocking|block|onto|with|on)\s+/,
               opt_down,
               parts: 2
             ) do
          [pre, suf] -> {pre, suf, false}
          _ -> {opt_down, "", false}
        end
    end
  end
end

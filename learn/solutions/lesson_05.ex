defmodule PremeMl.Learn.Lesson05 do
  @moduledoc """
  Reference solution for Lesson 05 — Entity-Attention Transformers (`EntityFeatures` & `EntityBot`).
  """

  import Nx.Defn

  @spec entity_text(atom(), map(), String.t()) :: String.t()
  def entity_text(zone_tag, obj, viewer_id) do
    hidden_morph? =
      Map.get(obj, :face_down?, false) == true and
        zone_tag in [:opp_bf, :stack_opp] and
        Map.get(obj, :controller_id) != viewer_id

    if hidden_morph? do
      "creature face-down 2/2"
    else
      types =
        (Map.get(obj, :types, []) || [])
        |> Enum.map(&to_string/1)
        |> Enum.join(" ")

      subtypes =
        (Map.get(obj, :subtypes, []) || [])
        |> Enum.take(3)
        |> Enum.map(&to_string/1)
        |> Enum.join(" ")

      kws =
        (Map.get(obj, :keywords, []) || [])
        |> Enum.map(&kw_name/1)
        |> Enum.uniq()
        |> Enum.join(" ")

      ab_text =
        (Map.get(obj, :abilities, []) || [])
        |> Enum.reject(&Map.get(&1, :from_keyword?, false))
        |> Enum.map(&to_string(Map.get(&1, :text, "")))
        |> Enum.reject(&(&1 == ""))
        |> Enum.join(" / ")

      card_name = to_string(Map.get(obj, :name, ""))

      clean_ab =
        if card_name != "" and String.length(card_name) >= 3 do
          String.replace(ab_text, card_name, "CARD")
        else
          ab_text
        end

      [types, subtypes, kws, clean_ab]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join(" | ")
      |> String.replace(~r/\s+/, " ")
      |> String.trim()
      |> String.slice(0, 220)
    end
  end

  @spec multi_head_attn(Nx.Tensor.t(), Nx.Tensor.t(), Nx.Tensor.t(), Nx.Tensor.t(), keyword()) ::
          Nx.Tensor.t()
  defn multi_head_attn(q, k, v, key_mask, opts \\ [num_heads: 4]) do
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

  @spec pool_cls_and_entities(Nx.Tensor.t(), Nx.Tensor.t()) :: Nx.Tensor.t()
  defn pool_cls_and_entities(tokens, full_mask) do
    {_, total_len, _} = Nx.shape(tokens)
    max_e = total_len - 1

    cls = Nx.slice_along_axis(tokens, 0, 1, axis: 1) |> Nx.squeeze(axes: [1])
    ents = Nx.slice_along_axis(tokens, 1, max_e, axis: 1)
    emask = Nx.slice_along_axis(full_mask, 1, max_e, axis: 1)

    m3 = Nx.new_axis(emask, -1)
    denom = Nx.max(Nx.sum(m3, axes: [1]), 1.0)
    mean_e = Nx.sum(ents * m3, axes: [1]) / denom

    neg_inf = Nx.broadcast(-1.0e9, Nx.shape(ents))
    masked_max = Nx.select(Nx.broadcast(m3 > 0.5, Nx.shape(ents)), ents, neg_inf)
    has_any = Nx.sum(m3, axes: [1]) > 0.5
    raw_max = Nx.reduce_max(masked_max, axes: [1])
    max_e_vec = Nx.select(Nx.broadcast(has_any, Nx.shape(raw_max)), raw_max, 0.0)

    Nx.concatenate([cls, mean_e, max_e_vec], axis: -1)
  end

  @spec build_vocab_lookup([{String.t(), [float()]}], pos_integer()) :: {map(), Nx.Tensor.t()}
  def build_vocab_lookup(entries, emb_dim) do
    zero_vec = List.duplicate(0.0, emb_dim)

    vocab_map =
      entries
      |> Enum.with_index(1)
      |> Map.new(fn {{txt, _vec}, idx} -> {txt, idx} end)

    rows = [zero_vec | Enum.map(entries, &elem(&1, 1))]
    n = length(rows)

    bin =
      rows
      |> Enum.map(fn row -> for v <- row, into: <<>>, do: <<v * 1.0::float-native-32>> end)
      |> IO.iodata_to_binary()

    table = Nx.from_binary(bin, :f32) |> Nx.reshape({n, emb_dim})
    {vocab_map, table}
  end

  @spec gather_embeddings(Nx.Tensor.t(), Nx.Tensor.t()) :: Nx.Tensor.t()
  def gather_embeddings(vocab_tensor, id_tensor) do
    Nx.take(vocab_tensor, Nx.as_type(id_tensor, :s32), axis: 0)
  end

  defp kw_name(kw) when is_atom(kw), do: Atom.to_string(kw)
  defp kw_name({kw, _}) when is_atom(kw), do: Atom.to_string(kw)
  defp kw_name(other), do: to_string(other)
end

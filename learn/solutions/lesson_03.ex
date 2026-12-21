defmodule PremeMl.Learn.Lesson03 do
  @moduledoc """
  Reference solution for Lesson 03 — Pretrained Embeddings, Cosine Similarity & ETS Memoization (`BumblebeeBot`).
  """

  import Nx.Defn

  @spec masked_mean_pool_l2(Nx.Tensor.t(), Nx.Tensor.t()) :: Nx.Tensor.t()
  defn masked_mean_pool_l2(hidden_states, attn_mask) do
    m3 = Nx.new_axis(attn_mask, -1)
    denom = Nx.max(Nx.sum(m3, axes: [1]), 1.0)
    pooled = Nx.sum(hidden_states * m3, axes: [1]) / denom
    norm = Nx.sqrt(Nx.max(Nx.sum(pooled * pooled, axes: [-1], keep_axes: true), 1.0e-12))
    pooled / norm
  end

  @spec fuse_text_embeddings(Nx.Tensor.t(), Nx.Tensor.t(), Nx.Tensor.t(), Nx.Tensor.t()) ::
          Nx.Tensor.t()
  defn fuse_text_embeddings(obs_e, opt_e, obs_p, opt_p) do
    {b, k, _} = Nx.shape(opt_e)
    obs_e_3 = Nx.broadcast(Nx.new_axis(obs_e, 1), {b, k, Nx.axis_size(obs_e, 1)})
    cos_sim = Nx.sum(obs_e_3 * opt_e, axes: [-1], keep_axes: true)

    obs_p_3 = Nx.broadcast(Nx.new_axis(obs_p, 1), {b, k, Nx.axis_size(obs_p, 1)})
    Nx.concatenate([opt_p, obs_p_3, cos_sim], axis: -1)
  end

  @spec normalize_text(String.t() | any(), pos_integer()) :: String.t()
  def normalize_text(txt, max_chars \\ 320)

  def normalize_text(txt, max_chars) when is_binary(txt) do
    txt
    |> String.replace(~r/\[#\d+\]\s*/, "")
    |> String.replace(~r/\s+/, " ")
    |> String.trim()
    |> String.slice(0, max_chars)
  end

  def normalize_text(_, _), do: ""

  @spec memoized_encode(:ets.tid(), ([String.t()] -> [[float()]]), [String.t()]) :: [[float()]]
  def memoized_encode(cache, encode_batch_fn, texts) when is_list(texts) do
    normed = Enum.map(texts, &normalize_text/1)

    missing =
      normed
      |> Enum.uniq()
      |> Enum.reject(&(:ets.lookup(cache, &1) != []))

    if missing != [] do
      vecs = encode_batch_fn.(missing)

      Enum.zip(missing, vecs)
      |> Enum.each(fn {txt, vec} -> :ets.insert(cache, {txt, vec}) end)
    end

    Enum.map(normed, fn txt ->
      [{^txt, vec}] = :ets.lookup(cache, txt)
      vec
    end)
  end
end

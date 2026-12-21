defmodule PremeMl.Learn.Lesson03 do
  @moduledoc """
  Lesson 03 Exercises — Pretrained Embeddings, Cosine Similarity & ETS Memoization (`BumblebeeBot`).

  Run the checker with:

      mix preme_ml.learn --lesson 3
  """

  @doc """
  Computes masked mean pooling across sequence axis `1` of `hidden_states`
  (`{B, L, D}`) using `attn_mask` (`{B, L}` with `1.0` for real tokens and
  `0.0` for padding), followed by L2 normalization along axis `-1`:

      pooled = sum(hidden_states * mask, axis: 1) / max(sum(mask, axis: 1), 1.0)
      norm = sqrt(max(sum(pooled * pooled, axis: -1, keep_axes: true), 1.0e-12))
      out = pooled / norm

  Returns `{B, D}` tensor where every non-zero row has Euclidean norm `1.0`.
  """
  @spec masked_mean_pool_l2(Nx.Tensor.t(), Nx.Tensor.t()) :: Nx.Tensor.t()
  def masked_mean_pool_l2(_hidden_states, _attn_mask) do
    raise "TODO: implement Lesson03.masked_mean_pool_l2/2 (hint: use defn)"
  end

  @doc """
  Fuses L2-normalized observation embeddings `obs_e` (`{B, E}`), option
  embeddings `opt_e` (`{B, K, E}`), projected observation features `obs_p`
  (`{B, D_obs}`), and projected option features `opt_p` (`{B, K, D_opt}`):

    1. Broadcast `obs_e` to `{B, K, E}` and compute exact cosine similarity
       `cos_sim = sum(obs_e_3 * opt_e, axes: [-1], keep_axes: true)` (`{B, K, 1}`)
    2. Broadcast `obs_p` to `{B, K, D_obs}`
    3. Concatenate `[opt_p, obs_p_3, cos_sim]` along axis `-1` -> `{B, K, D_opt + D_obs + 1}`
  """
  @spec fuse_text_embeddings(Nx.Tensor.t(), Nx.Tensor.t(), Nx.Tensor.t(), Nx.Tensor.t()) ::
          Nx.Tensor.t()
  def fuse_text_embeddings(_obs_e, _opt_e, _obs_p, _opt_p) do
    raise "TODO: implement Lesson03.fuse_text_embeddings/4 (hint: use defn)"
  end

  @doc """
  Normalizes card/option text for high ETS cache hit rates:
    1. Strip `[#<digits>]` (and any trailing spaces after it)
    2. Collapse consecutive whitespace to a single space
    3. Trim leading/trailing whitespace
    4. Slice to `max_chars` (default `320`)
  """
  @spec normalize_text(String.t() | any(), pos_integer()) :: String.t()
  def normalize_text(_txt, _max_chars \\ 320) do
    raise "TODO: implement Lesson03.normalize_text/2"
  end

  @doc """
  ETS-memoized batch text encoder:
    1. Normalize every string in `texts` with `normalize_text/1`
    2. Find unique normalized strings NOT yet present in `cache` (an ETS `:set` table)
    3. If `missing != []`, call `encode_batch_fn.(missing)` (which returns a list of
       vectors aligned with `missing`) and insert `{norm_txt, vec}` into `cache`
    4. Return the list of vectors corresponding to the original `texts` order!
  """
  @spec memoized_encode(:ets.tid(), ([String.t()] -> [[float()]]), [String.t()]) :: [[float()]]
  def memoized_encode(_cache, _encode_batch_fn, _texts) do
    raise "TODO: implement Lesson03.memoized_encode/3"
  end
end

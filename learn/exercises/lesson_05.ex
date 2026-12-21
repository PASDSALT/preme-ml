defmodule PremeMl.Learn.Lesson05 do
  @moduledoc """
  Lesson 05 Exercises — Entity-Attention Transformers (`EntityFeatures` & `EntityBot`).

  Run the checker with:

      mix preme_ml.learn --lesson 5
  """

  @doc """
  Builds a universal, card-name-free, morph-safe rules-text signature for `obj`:

    * If `obj.face_down? == true`, `zone_tag in [:opp_bf, :stack_opp]`, and
      `obj.controller_id != viewer_id`, return `"creature face-down 2/2"`.
    * Otherwise extract:
      - `types` joined by `" "`
      - first 3 `subtypes` joined by `" "`
      - unique `keywords` (handling atom `kw` or tuple `{kw, _}`) joined by `" "`
      - non-empty ability `:text` entries from `abilities` where `from_keyword? != true`,
        joined by `" / "`, replacing `obj.name` (when length >= 3) with `"CARD"`
    * Join non-empty sections with `" | "`, collapse whitespace, trim, slice to 220 chars.
  """
  @spec entity_text(atom(), map(), String.t()) :: String.t()
  def entity_text(_zone_tag, _obj, _viewer_id) do
    raise "TODO: implement Lesson05.entity_text/3"
  end

  @doc """
  Scaled Dot-Product Multi-Head Attention supporting BOTH Self-Attention (`lq == lk`)
  and Cross-Attention (`lq != lk`):

    * `q`: `{B, lq, D}`
    * `k`: `{B, lk, D}`
    * `v`: `{B, lk, D}`
    * `key_mask`: `{B, lk}` (`1.0` valid, `0.0` padded)
    * `opts`: keyword list containing `num_heads: H` (where `rem(D, H) == 0`)

  Computes `softmax((Q_h K_h^T) / sqrt(D/H) + mask) V_h` and returns `{B, lq, D}`.
  """
  @spec multi_head_attn(Nx.Tensor.t(), Nx.Tensor.t(), Nx.Tensor.t(), Nx.Tensor.t(), keyword()) ::
          Nx.Tensor.t()
  def multi_head_attn(_q, _k, _v, _key_mask, _opts) do
    raise "TODO: implement Lesson05.multi_head_attn/5 (hint: use defn)"
  end

  @doc """
  Pools `[CLS, E_1..E_max]` (`tokens`: `{B, 1 + E, D}`, `full_mask`: `{B, 1 + E}`)
  into `{B, 3 * D}` by concatenating `[cls, mean_e, max_e]`:

    * `cls` = token index `0` (`{B, D}`)
    * `mean_e` = masked mean across entities `1..E` (clamped denom `>= 1.0`)
    * `max_e` = masked max across entities `1..E` (masking invalid slots with `-1.0e9`),
      returning `0.0` (NOT `-1.0e9`!) when an example has zero valid entities!
  """
  @spec pool_cls_and_entities(Nx.Tensor.t(), Nx.Tensor.t()) :: Nx.Tensor.t()
  def pool_cls_and_entities(_tokens, _full_mask) do
    raise "TODO: implement Lesson05.pool_cls_and_entities/2 (hint: use defn)"
  end

  @doc """
  Builds an index-gathered vocabulary lookup table from `entries` (`[{text, vec}, ...]`)
  with embedding dimension `emb_dim`:

    * Index `0` is reserved for the all-zeros padding vector (`List.duplicate(0.0, emb_dim)`).
    * Entries map to indices `1..length(entries)`.
    * Returns `{vocab_map, vocab_tensor}` where `vocab_tensor` has shape
      `{length(entries) + 1, emb_dim}` (`:f32`).
  """
  @spec build_vocab_lookup([{String.t(), [float()]}], pos_integer()) :: {map(), Nx.Tensor.t()}
  def build_vocab_lookup(_entries, _emb_dim) do
    raise "TODO: implement Lesson05.build_vocab_lookup/2"
  end

  @doc """
  Materializes embeddings `{B, L, D}` from `vocab_tensor` (`{V + 1, D}`) and
  integer token IDs `id_tensor` (`{B, L}`, `:s32`) using `Nx.take/3`.
  """
  @spec gather_embeddings(Nx.Tensor.t(), Nx.Tensor.t()) :: Nx.Tensor.t()
  def gather_embeddings(_vocab_tensor, _id_tensor) do
    raise "TODO: implement Lesson05.gather_embeddings/2"
  end
end

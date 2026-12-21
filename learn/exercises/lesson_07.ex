defmodule PremeMl.Learn.Lesson07 do
  @moduledoc """
  Lesson 07 Exercises — Structural Grounding & Option-to-Entity Link Transformers (`EntityLinkBot`).

  Run the checker with:

      mix preme_ml.learn --lesson 7
  """

  @doc """
  Computes sparse structural Option-to-Entity links `[{k_idx, e_idx, bitmask}]`
  strictly via runtime string matching against visible `safe_names` (ignoring
  any name with `String.length(trimmed) < 3`, such as `""` for hidden morphs!):

    * Split downcased `opt_text` into `{prefix, suffix, explicit_target_opt?}`:
      - If it starts with `"target:"`, `"target "`, or `"choose "`:
        `{opt_down, opt_down, true}`
      - Otherwise split on first match of
        `~r/\\s+(?:targeting|target|->|blocking|block|onto|with|on)\\s+/` (`parts: 2`)
    * For each `(opt_idx, ent_idx)` where `String.contains?(opt_down, name_down)`:
      - bit 0 (`1`): `mentioned?` (always `1`)
      - bit 1 (`2`): `is_source?` (`in_prefix? and not explicit_target_opt?`)
      - bit 2 (`4`): `is_target?` (`in_suffix? or (explicit_target_opt? and in_prefix?)`)
      - bit 3 (`8`): `is_hand_cast?` (`zone_tag == :my_hand and is_source? and (starts with "cast " or "play ")`)
  """
  @spec compute_option_entity_links_sparse([String.t()], [String.t()], [atom()], pos_integer()) ::
          [{non_neg_integer(), non_neg_integer(), non_neg_integer()}]
  def compute_option_entity_links_sparse(_option_texts, _safe_names, _zone_tags, _max_k \\ 16) do
    raise "TODO: implement Lesson07.compute_option_entity_links_sparse/4"
  end

  @doc """
  Packs sparse `[{k, e, mask}]` tuples into a compact `{1, max_k, max_e}` `:u8` tensor
  (unmentioned slots = `0`).
  """
  @spec pack_links_u8(
          [{non_neg_integer(), non_neg_integer(), non_neg_integer()}],
          pos_integer(),
          pos_integer()
        ) ::
          Nx.Tensor.t()
  def pack_links_u8(_sparse_links, _max_k, _max_e) do
    raise "TODO: implement Lesson07.pack_links_u8/3"
  end

  @doc """
  Unpacks `{B, K, E}` `:u8` 4-bit masks into `{B, K, E, 4}` `:f32` flags inside `defn`
  using `Nx.bitwise_and/2` (`1, 2, 4, 8`) and `Nx.stack(..., axis: -1)`.
  """
  @spec unpack_links_u8(Nx.Tensor.t()) :: Nx.Tensor.t()
  def unpack_links_u8(_u8_masks) do
    raise "TODO: implement Lesson07.unpack_links_u8/1 (hint: use defn)"
  end

  @doc """
  Link-Biased Multi-Head Cross-Attention:
    * `q`: `{B, K, D}`
    * `k`, `v`: `{B, 1 + E, D}` (index 0 = `[CLS]`, indices `1..E` = entities)
    * `key_mask`: `{B, 1 + E}`
    * `link_bias_e`: `{B, K, E, H}` per-head additive logit bias for entity slots
    * `opts`: `[num_heads: H]`

  Prepends a zero bias `{B, H, K, 1}` for the `[CLS]` token, adds `full_lb` to
  scaled dot-product `scores` before `-1.0e9` masking and softmax, and returns `{B, K, D}`.
  """
  @spec link_multi_head_attn(
          Nx.Tensor.t(),
          Nx.Tensor.t(),
          Nx.Tensor.t(),
          Nx.Tensor.t(),
          Nx.Tensor.t(),
          keyword()
        ) :: Nx.Tensor.t()
  def link_multi_head_attn(_q, _k, _v, _key_mask, _link_bias_e, _opts) do
    raise "TODO: implement Lesson07.link_multi_head_attn/6 (hint: use defn)"
  end

  @doc """
  Explicit Source & Target Linked-Entity Context Gather:
    * `ent_tokens`: `{B, 1 + E, D}` (index 0 = `[CLS]`, indices `1..E` = entities)
    * `opt_links`: `{B, K, E, 4}` (`[mentioned?, is_source?, is_target?, is_hand_cast?]`)

  Normalizes `src_w` (channel 1) and `tgt_w` (channel 2) by `max(sum, 1.0)` so
  unlinked options (like `"Pass priority"`) safely yield `0.0`, gathers
  `src_ctx` and `tgt_ctx` (`{B, K, D}` each) via `Nx.dot`, and returns
  `Nx.concatenate([src_ctx, tgt_ctx], axis: -1)` (`{B, K, 2 * D}`).
  """
  @spec gather_linked_entities(Nx.Tensor.t(), Nx.Tensor.t()) :: Nx.Tensor.t()
  def gather_linked_entities(_ent_tokens, _opt_links) do
    raise "TODO: implement Lesson07.gather_linked_entities/2 (hint: use defn)"
  end
end

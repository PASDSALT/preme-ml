defmodule PremeMl.Learn.Lesson00 do
  @moduledoc """
  Lesson 00 Exercises — Foundations, Features, Leakage Prevention & Nx Binary Packing.

  Run the checker with:

      mix preme_ml.learn --lesson 0

  Compare your work against `learn/solutions/lesson_00.ex` when done.
  """

  @doc """
  Computes the dot product, Euclidean L2 norms (`||a||_2`, `||b||_2`), and
  cosine similarity `dot / max(norm_a * norm_b, 1.0e-12)` for two equal-length
  float vectors `a` and `b`.

  Returns `%{dot: float(), norm_a: float(), norm_b: float(), cosine: float()}`.
  """
  @spec dot_and_cosine([number()], [number()]) :: map()
  def dot_and_cosine(_a, _b) do
    raise "TODO: implement Lesson00.dot_and_cosine/2"
  end

  @doc """
  Implements 2D matrix multiplication (`{M, K}` x `{K, N}` -> `{M, N}`) from
  scratch as a grid of dot products (every row of `a` dotted with every column
  of `b`). Hint: transpose `b` into its list of columns first!
  """
  @spec matmul_from_dots([[number()]], [[number()]]) :: [[float()]]
  def matmul_from_dots(_a, _b) do
    raise "TODO: implement Lesson00.matmul_from_dots/2"
  end

  @doc """
  Extracts a strictly hidden-information-safe 8-float board summary vector from
  `proj` from `viewer_id`'s perspective:

    1. `clamp(my_life / 20.0, -0.5, 2.5)`
    2. `clamp(opp_life / 20.0, -0.5, 2.5)`
    3. `clamp((my_life - opp_life) / 20.0, -2.0, 2.0)`
    4. `clamp(my_creatures / 8.0, 0.0, 2.5)`
    5. `clamp(opp_creatures / 8.0, 0.0, 2.5)`
    6. `clamp(my_hand_count / 7.0, 0.0, 2.0)`
    7. `clamp(opp_hand_count / 7.0, 0.0, 2.0)`
    8. `is_my_turn` (`1.0` if `proj.active_player_id == viewer_id`, else `0.0`)

  Hidden-information invariant:
    * `player.hand` may be a list of cards OR `%{count: n}`.
    * NEVER inspect opponent hand card contents — only count them!
    * Count creatures on `proj.battlefield` where `:creature in (obj.types || [])`.
  """
  @spec safe_state_summary(map(), String.t()) :: [float()]
  def safe_state_summary(_proj, _viewer_id) do
    raise "TODO: implement Lesson00.safe_state_summary/2"
  end

  @doc """
  Appends within-decision relative deltas (`val - mean`) for every column of
  each option vector in `opt_vecs`.

  For example, given `[[1.0, 4.0], [3.0, 2.0]]`:
    * Column means are `[2.0, 3.0]`
    * Relative deltas are `[[-1.0, 1.0], [1.0, -1.0]]`
    * Returned combined vectors are `[[1.0, 4.0, -1.0, 1.0], [3.0, 2.0, 1.0, -1.0]]`
  """
  @spec relative_option_features([[float()]]) :: [[float()]]
  def relative_option_features(_opt_vecs) do
    raise "TODO: implement Lesson00.relative_option_features/1"
  end

  @doc """
  Partitions a list of beat/example maps (each containing `:game_id`) into
  `%{train: [...], val: [...]}` strictly by whole game ID using
  `:erlang.phash2(ex.game_id, val_mod) == 0` for `:val`, preserving order
  within each split.
  """
  @spec split_by_game([map()], pos_integer()) :: %{train: [map()], val: [map()]}
  def split_by_game(_examples, _val_mod \\ 10) do
    raise "TODO: implement Lesson00.split_by_game/2"
  end

  @doc """
  Avoids the temporal leakage trap!

  Given `initial_proj` and a list of `beats` where each beat is
  `%{decision: dec, projection: post_proj}`, returns a list of
  `{pre_proj, dec}` pairs where each decision is paired with the projection
  *before* that beat executed (skipping beats where `decision` is `nil` or
  `pre_proj` is `nil`). If `beat.projection` is `nil`, carry forward `prev_proj`.
  """
  @spec extract_pre_decision_pairs(map(), [map()]) :: [{map(), map()}]
  def extract_pre_decision_pairs(_initial_proj, _beats) do
    raise "TODO: implement Lesson00.extract_pre_decision_pairs/2"
  end

  @doc """
  Packs a non-empty 2D list of numbers (`rows x cols`) into a `:f32` `Nx.Tensor`
  of shape `{rows, cols}` via native 32-bit float binary packing
  (`<<v * 1.0::float-native-32>>` + `Nx.from_binary/2` + `Nx.reshape/2`).
  """
  @spec pack_f32_matrix([[number()]]) :: Nx.Tensor.t()
  def pack_f32_matrix(_rows) do
    raise "TODO: implement Lesson00.pack_f32_matrix/1"
  end
end

defmodule PremeMl.Learn.Lesson04 do
  @moduledoc """
  Lesson 04 Exercises — Tactical Search, Quiescence, Logit Fusion & Combat Minimax (`IsmctsBot`).

  Run the checker with:

      mix preme_ml.learn --lesson 4
  """

  @doc """
  Returns `true` if `state` (`%{stack: list(), pending_prompt: term(), phase: atom(), turn_number: integer()}`)
  is quiescent (settled) under `stop_rule` relative to `start_turn`:

    * Must ALWAYS have `state.stack == []` and `state.pending_prompt == nil`
    * `:stack_clear` -> `true`
    * `:post_combat` -> `state.phase != :combat or state.turn_number > start_turn`
    * `:turn_advance` -> `state.turn_number > start_turn`
  """
  @spec settled?(map(), integer(), :stack_clear | :post_combat | :turn_advance) :: boolean()
  def settled?(_state, _start_turn, _stop_rule) do
    raise "TODO: implement Lesson04.settled?/3"
  end

  @doc """
  Determines whether `IsmctsBot` should trigger tactical search for a decision.

  `decision` map:
    `%{kind: atom(), proj: %{stack: list(), phase: atom(), players: map()}, prior_probs: %{key => float()}}`

  `cfg` map:
    `%{mode: :tactical | :full, confidence_skip: float(), low_life_main?: boolean()}`

  Rules:
    * Must have `map_size(prior_probs) >= 2`
    * In `:full` mode, eligible kinds are `[:priority, :attackers, :blockers, :targets]`
    * In `:tactical` mode:
      - `:attackers`, `:blockers`, `:targets` are eligible
      - `:priority` is eligible if stack is non-empty, `phase == :combat`, OR
        (`cfg.low_life_main?` and any player has `life <= 6`)
      - Other kinds are not eligible
    * Confidence gate: let `max_p = max(prior_probs)`. Return `true` if
      `max_p < cfg.confidence_skip`, OR if (`kind in [:attackers, :blockers]` or
      any player has `life <= 6`) and `max_p < 0.98`.
  """
  @spec should_search?(map(), map()) :: boolean()
  def should_search?(_decision, _cfg) do
    raise "TODO: implement Lesson04.should_search?/2"
  end

  @doc """
  Fuses `prior_probs` (`%{key => p}`) with search values `q_by_key` (`%{key => q}`)
  using `cfg` (`%{prior_weight: float(), value_weight: float()}`):

    * If `map_size(q_by_key) < 2`, return `prior_probs` unchanged.
    * Let `min_q = Enum.min(Map.values(q_by_key))`. Unsearched keys inherit `min_q`.
    * Clamp `q` to `[0.01, 0.99]` and compute `v_logit = log(q_clamped / (1.0 - q_clamped))`.
    * Add `terminal_bonus`: `+6.0` if `k` was searched and `q >= 0.99`,
      `-6.0` if `k` was searched and `q <= 0.01`, else `0.0`.
    * `logit_k = cfg.prior_weight * log(max(p, 1.0e-4)) + cfg.value_weight * v_logit + terminal_bonus`
    * Return overflow-safe softmax probabilities as `%{key => prob}`.
  """
  @spec fuse_prior_and_value(map(), map(), map()) :: map()
  def fuse_prior_and_value(_prior_probs, _q_by_key, _cfg) do
    raise "TODO: implement Lesson04.fuse_prior_and_value/3"
  end

  @doc """
  Aggregates combat-minimax leaves `[{cand_key, world_idx, value}, ...]` into
  `%{cand_key => q}`:

    1. Within each `{cand_key, world_idx}` group, take `Enum.min(values)`
       (opponent picks their best blocking response in that world!).
    2. Across all worlds for each `cand_key`, take the arithmetic mean.
  """
  @spec aggregate_minimax_worlds([{term(), integer(), float()}]) :: map()
  def aggregate_minimax_worlds(_leaves) do
    raise "TODO: implement Lesson04.aggregate_minimax_worlds/1"
  end
end

defmodule PremeMl.Learn.Lesson08 do
  @moduledoc """
  Lesson 08 Exercises — Zero-Imitation Pure RL (`PureRl`).

  Run the checker with:

      mix preme_ml.learn --lesson 8
  """

  @doc """
  Applies deterministic Gumbel-Max noise perturbation to `probs` using uniform
  draws `us` (`u in (0, 1)`) and temperature `temp >= 0.0`:

    * For each `{p, u}`:
      - clamp `u` to `[1.0e-7, 1.0 - 1.0e-7]`
      - `g = -:math.log(-:math.log(u))`
      - `logit = :math.log(max(p, 1.0e-5)) + temp * g`
    * Return overflow-safe softmax probabilities summing to `1.0`.
  """
  @spec gumbel_perturb([float()], [float()], float()) :: [float()]
  def gumbel_perturb(_probs, _us, _temp) do
    raise "TODO: implement Lesson08.gumbel_perturb/3"
  end

  @doc """
  Computes Counterfactual Advantage-Weighted Regression (AWR) `{target_probs, weight}`:

    * `adv = y - v_hat`
    * `one_hot`: `0.94 + 0.06 / k` at `chosen_idx`, `0.06 / k` elsewhere
    * `anti_chosen` (when `k > 1`): `0.06 / k` at `chosen_idx`, `0.94 / (k - 1) + 0.06 / k` elsewhere
      (if `k == 1`, fall back to `one_hot`)
    * If `adv >= 0.0`:
      return `{one_hot, clamp(:math.exp(beta * adv), 0.75, 4.0)}`
    * If `adv < 0.0`:
      return `{anti_chosen, clamp(0.45 * abs(adv), 0.08, 0.65)}`
  """
  @spec counterfactual_awr_target(pos_integer(), non_neg_integer(), float(), float(), float()) ::
          {[float()], float()}
  def counterfactual_awr_target(_k, _chosen_idx, _y, _v_hat, _beta \\ 2.2) do
    raise "TODO: implement Lesson08.counterfactual_awr_target/5"
  end

  @doc """
  Blends tactical search targets with Counterfactual AWR targets when
  `use_search_targets?` AND `searched?` are both true:

    * Blended probs: `0.70 * search_p + 0.30 * awr_p` elementwise
    * Blended weight: `clamp(:math.exp(1.2 * adv), 0.45, 2.5)`

  Otherwise returns `{awr_probs, awr_w}` unchanged.
  """
  @spec blend_search_and_awr([float()], {[float()], float()}, float(), keyword()) ::
          {[float()], float()}
  def blend_search_and_awr(_search_probs, _awr_pair, _adv, _opts) do
    raise "TODO: implement Lesson08.blend_search_and_awr/4"
  end

  @doc """
  60/40 historical self-play league opponent selector:
    * If `league_rts != []` and `rem(pair_idx + matchup_idx, 5) in [3, 4]`,
      pick `Enum.at(league_rts, rem(seed, length(league_rts)))`.
    * Otherwise return `current_rt`.
  """
  @spec select_league_opponent(term(), [term()], integer(), integer(), integer()) :: term()
  def select_league_opponent(_current_rt, _league_rts, _pair_idx, _matchup_idx, _seed) do
    raise "TODO: implement Lesson08.select_league_opponent/5"
  end

  @doc """
  Strict tactical-only search gate for Pure RL (preventing the empty-stack main-phase
  "pass forever" collapse!):
    * Returns `true` for `:attackers`, `:blockers`, `:targets`.
    * For `:priority`, returns `true` ONLY if `proj.stack` is non-empty OR `proj.phase == :combat`.
    * Returns `false` for everything else (including empty-stack `:precombat_main` / `:postcombat_main`).
  """
  @spec tactical_only_search?(atom(), map()) :: boolean()
  def tactical_only_search?(_kind, _proj) do
    raise "TODO: implement Lesson08.tactical_only_search?/2"
  end
end

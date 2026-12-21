defmodule PremeMl.Learn.Lesson08 do
  @moduledoc """
  Reference solution for Lesson 08 — Zero-Imitation Pure RL (`PureRl`).
  """

  @spec gumbel_perturb([float()], [float()], float()) :: [float()]
  def gumbel_perturb(probs, us, temp) do
    logits =
      Enum.zip_with(probs, us, fn p, u ->
        uc = u |> max(1.0e-7) |> min(1.0 - 1.0e-7)
        g = -:math.log(-:math.log(uc))
        :math.log(max(p, 1.0e-5)) + temp * g
      end)

    max_l = Enum.max(logits)
    exps = Enum.map(logits, &:math.exp(max(&1 - max_l, -30.0)))
    sum_e = Enum.sum(exps) |> max(1.0e-12)
    Enum.map(exps, &(&1 / sum_e))
  end

  @spec counterfactual_awr_target(pos_integer(), non_neg_integer(), float(), float(), float()) ::
          {[float()], float()}
  def counterfactual_awr_target(k, chosen_idx, y, v_hat, beta \\ 2.2) do
    adv = y - v_hat

    one_hot =
      for i <- 0..(k - 1) do
        if i == chosen_idx, do: 0.94 + 0.06 / k, else: 0.06 / k
      end

    anti_chosen =
      if k > 1 do
        other_p = 0.94 / (k - 1) + 0.06 / k

        for i <- 0..(k - 1) do
          if i == chosen_idx, do: 0.06 / k, else: other_p
        end
      else
        one_hot
      end

    if adv >= 0.0 do
      {one_hot, :math.exp(beta * adv) |> max(0.75) |> min(4.0)}
    else
      {anti_chosen, (0.45 * abs(adv)) |> max(0.08) |> min(0.65)}
    end
  end

  @spec blend_search_and_awr([float()], {[float()], float()}, float(), keyword()) ::
          {[float()], float()}
  def blend_search_and_awr(search_probs, {awr_probs, awr_w}, adv, opts) do
    if Keyword.get(opts, :use_search_targets?, false) and Keyword.get(opts, :searched?, false) do
      blended = Enum.zip_with(search_probs, awr_probs, fn sp, ap -> 0.70 * sp + 0.30 * ap end)
      w = :math.exp(1.2 * adv) |> max(0.45) |> min(2.5)
      {blended, w}
    else
      {awr_probs, awr_w}
    end
  end

  @spec select_league_opponent(term(), [term()], integer(), integer(), integer()) :: term()
  def select_league_opponent(current_rt, league_rts, pair_idx, matchup_idx, seed) do
    if league_rts != [] and rem(pair_idx + matchup_idx, 5) in [3, 4] do
      Enum.at(league_rts, rem(seed, length(league_rts)))
    else
      current_rt
    end
  end

  @spec tactical_only_search?(atom(), map()) :: boolean()
  def tactical_only_search?(kind, proj) do
    cond do
      kind in [:attackers, :blockers, :targets] ->
        true

      kind == :priority ->
        (Map.get(proj || %{}, :stack, []) || []) != [] or Map.get(proj || %{}, :phase) == :combat

      true ->
        false
    end
  end
end

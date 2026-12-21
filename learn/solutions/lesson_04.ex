defmodule PremeMl.Learn.Lesson04 do
  @moduledoc """
  Reference solution for Lesson 04 — Tactical Search, Quiescence, Logit Fusion & Combat Minimax (`IsmctsBot`).
  """

  @spec settled?(map(), integer(), :stack_clear | :post_combat | :turn_advance) :: boolean()
  def settled?(state, start_turn, stop_rule) do
    stack_empty? = (Map.get(state, :stack, []) || []) == []
    no_prompt? = Map.get(state, :pending_prompt) == nil

    stack_empty? and no_prompt? and
      case stop_rule do
        :stack_clear ->
          true

        :post_combat ->
          Map.get(state, :phase) != :combat or Map.get(state, :turn_number, 0) > start_turn

        :turn_advance ->
          Map.get(state, :turn_number, 0) > start_turn
      end
  end

  @spec should_search?(map(), map()) :: boolean()
  def should_search?(%{kind: kind, proj: proj, prior_probs: prior_probs}, cfg) do
    low_life? = low_life_position?(proj)

    eligible? =
      case cfg.mode do
        :full ->
          kind in [:priority, :attackers, :blockers, :targets]

        :tactical ->
          cond do
            kind in [:attackers, :blockers, :targets] ->
              true

            kind == :priority ->
              stack_nonempty? = (Map.get(proj, :stack, []) || []) != []
              in_combat? = Map.get(proj, :phase) == :combat
              stack_nonempty? or in_combat? or (cfg.low_life_main? and low_life?)

            true ->
              false
          end
      end

    if eligible? and map_size(prior_probs) >= 2 do
      max_p = prior_probs |> Map.values() |> Enum.max()
      in_combat_or_low? = kind in [:attackers, :blockers] or low_life?
      max_p < cfg.confidence_skip or (in_combat_or_low? and max_p < 0.98)
    else
      false
    end
  end

  @spec fuse_prior_and_value(map(), map(), map()) :: map()
  def fuse_prior_and_value(prior_probs, q_by_key, cfg) do
    if map_size(q_by_key) < 2 do
      prior_probs
    else
      min_q = q_by_key |> Map.values() |> Enum.min()

      logits =
        Map.new(prior_probs, fn {k, p} ->
          q = Map.get(q_by_key, k, min_q)
          q_clamped = q |> max(0.01) |> min(0.99)
          v_logit = :math.log(q_clamped / (1.0 - q_clamped))

          terminal_bonus =
            cond do
              Map.has_key?(q_by_key, k) and q >= 0.99 -> 6.0
              Map.has_key?(q_by_key, k) and q <= 0.01 -> -6.0
              true -> 0.0
            end

          p_logit = :math.log(max(p, 1.0e-4))
          {k, cfg.prior_weight * p_logit + cfg.value_weight * v_logit + terminal_bonus}
        end)

      max_l = logits |> Map.values() |> Enum.max()
      exps = Map.new(logits, fn {k, l} -> {k, :math.exp(max(l - max_l, -30.0))} end)
      sum_e = exps |> Map.values() |> Enum.sum()
      Map.new(exps, fn {k, e} -> {k, e / sum_e} end)
    end
  end

  @spec aggregate_minimax_worlds([{term(), integer(), float()}]) :: map()
  def aggregate_minimax_worlds(leaves) do
    leaves
    |> Enum.group_by(fn {k, w, _v} -> {k, w} end, &elem(&1, 2))
    |> Enum.map(fn {{k, _w}, vs} -> {k, Enum.min(vs)} end)
    |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
    |> Map.new(fn {k, w_vals} -> {k, Enum.sum(w_vals) / length(w_vals)} end)
  end

  defp low_life_position?(proj) do
    players = Map.get(proj || %{}, :players, %{})

    Enum.any?(Map.values(players), fn p ->
      life = Map.get(p, :life, 20)
      is_number(life) and life <= 6
    end)
  end
end

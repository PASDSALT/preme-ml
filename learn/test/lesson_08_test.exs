defmodule PremeMl.Learn.Lesson08Test do
  use ExUnit.Case, async: true

  alias PremeMl.Learn.Lesson08

  test "gumbel_perturb returns original probs at temp=0 and perturbs validly at temp>0" do
    probs = [0.7, 0.2, 0.1]
    us = [0.2, 0.9, 0.5]

    same = Lesson08.gumbel_perturb(probs, us, 0.0)

    for {a, e} <- Enum.zip(same, probs) do
      assert_in_delta a, e, 1.0e-5
    end

    # With u=0.9 on option 1 (high Gumbel draw +2.25) and temp=1.0, option 1 leaps ahead!
    perturbed = Lesson08.gumbel_perturb(probs, us, 1.0)
    assert_in_delta Enum.sum(perturbed), 1.0, 1.0e-6
    assert Enum.at(perturbed, 1) > Enum.at(perturbed, 0)
  end

  test "counterfactual_awr_target reinforces winning surprises and shifts mass off losing moves" do
    # Huge positive surprise: v_hat=0.20, won (y=1.0) -> adv=+0.80
    {p_win, w_win} = Lesson08.counterfactual_awr_target(4, 1, 1.0, 0.20, 2.2)
    assert_in_delta Enum.sum(p_win), 1.0, 1.0e-6
    assert_in_delta Enum.at(p_win, 1), 0.955, 1.0e-5
    assert w_win > 3.5 and w_win <= 4.0

    # Huge negative surprise: v_hat=0.75, lost (y=0.0) -> adv=-0.75
    {p_loss, w_loss} = Lesson08.counterfactual_awr_target(4, 1, 0.0, 0.75, 2.2)
    assert_in_delta Enum.sum(p_loss), 1.0, 1.0e-6
    assert_in_delta Enum.at(p_loss, 1), 0.015, 1.0e-5
    assert_in_delta Enum.at(p_loss, 0), 0.94 / 3 + 0.015, 1.0e-5
    assert_in_delta w_loss, 0.45 * 0.75, 1.0e-5
  end

  test "blend_search_and_awr blends 70/30 only when both use_search_targets? and searched? are true" do
    awr = {[0.9, 0.1], 1.5}
    search = {[0.2, 0.8], nil} |> elem(0)

    assert Lesson08.blend_search_and_awr(search, awr, 0.5,
             use_search_targets?: false,
             searched?: true
           ) == awr

    assert Lesson08.blend_search_and_awr(search, awr, 0.5,
             use_search_targets?: true,
             searched?: false
           ) == awr

    {ps, w} =
      Lesson08.blend_search_and_awr(search, awr, 0.5, use_search_targets?: true, searched?: true)

    assert_in_delta Enum.at(ps, 0), 0.70 * 0.2 + 0.30 * 0.9, 1.0e-6
    assert_in_delta Enum.at(ps, 1), 0.70 * 0.8 + 0.30 * 0.1, 1.0e-6
    assert_in_delta w, :math.exp(0.6), 1.0e-5
  end

  test "select_league_opponent schedules 60% self-play and 40% historical league checkpoints" do
    league = [:gen1, :gen2, :gen3]
    opps = for p <- 1..10, do: Lesson08.select_league_opponent(:gen4, league, p, 0, p)

    self_count = Enum.count(opps, &(&1 == :gen4))
    hist_count = Enum.count(opps, &(&1 in league))
    assert self_count == 6
    assert hist_count == 4
    assert Lesson08.select_league_opponent(:gen1, [], 3, 0, 99) == :gen1
  end

  test "tactical_only_search? blocks empty-stack main phase to prevent pass-forever collapse" do
    assert Lesson08.tactical_only_search?(:attackers, %{stack: [], phase: :combat})
    assert Lesson08.tactical_only_search?(:blockers, %{stack: [], phase: :combat})
    assert Lesson08.tactical_only_search?(:targets, %{stack: [], phase: :precombat_main})
    assert Lesson08.tactical_only_search?(:priority, %{stack: [:bolt], phase: :precombat_main})
    assert Lesson08.tactical_only_search?(:priority, %{stack: [], phase: :combat})

    # Crucial guard: empty-stack main phase MUST be false!
    refute Lesson08.tactical_only_search?(:priority, %{stack: [], phase: :precombat_main})
    refute Lesson08.tactical_only_search?(:priority, %{stack: [], phase: :postcombat_main})
    refute Lesson08.tactical_only_search?(:mulligan_bottom, %{stack: [], phase: :pregame})
  end
end

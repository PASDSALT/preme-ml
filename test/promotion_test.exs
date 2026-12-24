defmodule PremeMl.PromotionTest do
  use ExUnit.Case, async: true
  alias PremeMl.NativeNN.{ExpertIteration, Match}

  defp match(keys, points) do
    scores = for seed <- keys, do: %{id: :deck, seed: seed, points: points}
    %{pair_scores: scores, games_failed: 0, pairs_ahead: length(scores), pairs_behind: 0}
  end

  defp matches(n) do
    %{head: match(1..n, 2), candidate: match(1..n, 1), incumbent: match(1..n, 1)}
  end

  defp decide(results, n) do
    ExpertIteration.decide_promotion(results, %{
      scheduled: n,
      min_completion: 0.9,
      promotion_alpha: 0.05,
      max_heuristic_drop: 5
    })
  end

  test "upper tail includes the observed count, even when behind" do
    assert Match.one_sided_sign_p(0, 0) == 1
    assert Match.one_sided_sign_p(5, 0) == 1 / 32
    assert Match.one_sided_sign_p(3, 1) == 5 / 16
    assert Match.one_sided_sign_p(1, 3) == 15 / 16
    assert Match.exact_sign_p(3, 1) == 10 / 16
  end

  test "large sign tests scale the exact binomial sum before division" do
    assert_in_delta Match.one_sided_sign_p(600, 424), 2.105661787006681e-8, 1.0e-20
    assert_in_delta Match.exact_sign_p(600, 424), 4.211323574013362e-8, 1.0e-20
    assert_in_delta Match.one_sided_sign_p(1000, 1000), 0.5089195055729272, 1.0e-15
    assert Match.exact_sign_p(1000, 1000) == 1.0
  end

  test "one failure anywhere vetoes a clean win" do
    good = matches(100)
    assert decide(good, 100).promoted?

    for key <- Map.keys(good) do
      assert decide(put_in(good, [key, :games_failed], 1), 100).reason == :failed_games
    end
  end

  test "90 complete pairs per hundred required in every match" do
    good = matches(100)

    for key <- Map.keys(good) do
      assert decide(Map.put(good, key, match(1..90, if(key == :head, do: 2, else: 1))), 100).promoted?
      assert decide(Map.put(good, key, match(1..89, 2)), 100).reason == :incomplete_pairs
    end
  end

  test "compare only completed deals with the same seed and matchup" do
    good = matches(100)
    candidate = match(1..90, 1)
    incumbent = match(1..100, 1)
    extra = match(91..100, 0)

    candidate = %{
      candidate
      | pair_scores: candidate.pair_scores ++ Enum.map(extra.pair_scores, &%{&1 | id: :other})
    }

    results = %{good | candidate: candidate, incumbent: incumbent}
    assert %{promoted?: true, shared_pairs: 90, drop: +0.0} = decide(results, 100)

    assert %{reason: :insufficient_shared_pairs, shared_pairs: 89} =
             decide(%{results | incumbent: match(2..100, 1)}, 100)
  end

  test "81 of 140 passes, 80 fails, ties do not count" do
    good = matches(140)

    for {ahead, behind, pass} <- [
          {81, 59, true},
          {80, 60, false},
          {0, 140, false},
          {0, 0, false},
          {4, 0, false},
          {5, 0, true}
        ] do
      head = %{good.head | pairs_ahead: ahead, pairs_behind: behind}
      assert decide(%{good | head: head}, 140).promoted? == pass
    end
  end

  test "five percentage points down passes, 5.1 and a collapse fail" do
    good = matches(500)

    for losses <- [50, 51, 500] do
      scores =
        Enum.map(good.candidate.pair_scores, fn row ->
          if row.seed <= losses, do: %{row | points: 0}, else: row
        end)

      result = decide(put_in(good.candidate.pair_scores, scores), 500)
      assert result.drop == losses / 10
      assert result.reason == if(losses == 50, do: :promoted, else: :heuristic_regression)
    end
  end

  test "invalid limits fail before self-play" do
    for option <- [
          eval_pairs: 0,
          eval_pairs_total: 4,
          eval_pairs_total: 5.1,
          min_completion: 0,
          min_completion: 1.1,
          promotion_alpha: 0,
          promotion_alpha: 1,
          max_heuristic_drop: -1,
          max_heuristic_drop: 101
        ] do
      assert_raise ArgumentError, fn -> ExpertIteration.run(nil, [:deck], [option]) end
    end
  end
end

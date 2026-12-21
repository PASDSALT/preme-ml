defmodule PremeMl.Learn.Lesson09Test do
  use ExUnit.Case, async: true

  alias PremeMl.Learn.Lesson09

  test "mirror_sweep_summary counts W-L-D and exact 2-0 mirror sweeps" do
    results = [
      # Matchup 1, pair 1: A sweeps (2-0)
      %{matchup_id: "m1", pair_idx: 1, winner_side: "A"},
      %{matchup_id: "m1", pair_idx: 1, winner_side: "A"},
      # Matchup 1, pair 2: Split (1-1) -> 0 sweeps
      %{matchup_id: "m1", pair_idx: 2, winner_side: "A"},
      %{matchup_id: "m1", pair_idx: 2, winner_side: "B"},
      # Matchup 2, pair 1: B sweeps (0-2)
      %{matchup_id: "m2", pair_idx: 1, winner_side: "B"},
      %{matchup_id: "m2", pair_idx: 1, winner_side: "B"},
      # Matchup 2, pair 2: Win + Draw -> 0 sweeps
      %{matchup_id: "m2", pair_idx: 2, winner_side: "A"},
      %{matchup_id: "m2", pair_idx: 2, winner_side: "D"}
    ]

    s = Lesson09.mirror_sweep_summary(results)
    assert s.wins_a == 4
    assert s.wins_b == 3
    assert s.draws == 1
    assert s.win_pct == 57.1
    assert s.sweeps_a == 1
    assert s.sweeps_b == 1
  end

  test "fair_coin_exact_prob and mcnemar_exact_p compute exact log-space probabilities at n=200" do
    assert_in_delta Lesson09.fair_coin_exact_prob(13, 2), 78.0 / 8192.0, 1.0e-6
    assert_in_delta Lesson09.fair_coin_exact_prob(200, 100), 0.056348479, 1.0e-5

    assert Lesson09.mcnemar_exact_p(0, 0) == 1.0
    assert_in_delta Lesson09.mcnemar_exact_p(5, 5), 1.0, 1.0e-6
    assert_in_delta Lesson09.mcnemar_exact_p(10, 0), 2.0 / 1024.0, 1.0e-6
    # Super-Teacher's actual 11-2 sweep result -> p = 0.02246
    assert_in_delta Lesson09.mcnemar_exact_p(11, 2), 0.0224609, 1.0e-5

    # Large n=200 (120 vs 80) MUST NOT overflow float64!
    p_large = Lesson09.mcnemar_exact_p(120, 80)
    assert p_large > 0.001 and p_large < 0.01
  end

  test "card_impact_report computes 17Lands OH WR, GIH WR, GND WR, IWD, Play%, and AvgT" do
    games = [
      %{
        outcome: :win,
        oh_cards: MapSet.new(["Bolt", "Bear"]),
        gih_cards: MapSet.new(["Bolt", "Bear"]),
        played_turns: %{"Bolt" => 1, "Bear" => 2}
      },
      %{
        outcome: :win,
        oh_cards: MapSet.new(["Bolt"]),
        gih_cards: MapSet.new(["Bolt"]),
        played_turns: %{"Bolt" => 3}
      },
      %{
        outcome: :loss,
        oh_cards: MapSet.new(["Bear"]),
        gih_cards: MapSet.new(["Bear"]),
        played_turns: %{"Bear" => 2}
      },
      %{outcome: :loss, oh_cards: MapSet.new([]), gih_cards: MapSet.new([]), played_turns: %{}},
      # Draws must be excluded from win-rate calculations!
      %{
        outcome: :draw,
        oh_cards: MapSet.new(["Bolt"]),
        gih_cards: MapSet.new(["Bolt"]),
        played_turns: %{"Bolt" => 1}
      }
    ]

    report = Lesson09.card_impact_report(["Bolt", "Bear"], games)
    [first, second] = report

    # Bolt: GIH 2-0 (100.0%), GND 0-2 (0.0%), IWD = +100.0 -> sorted first!
    assert first.card == "Bolt"
    assert first.oh_n == 2 and first.oh_wr == 100.0
    assert first.gih_n == 2 and first.gih_wr == 100.0
    assert first.gnd_n == 2 and first.gnd_wr == 0.0
    assert first.iwd == 100.0
    assert first.played_pct == 100.0
    assert first.avg_first_turn == 2.0

    # Bear: GIH 1-1 (50.0%), GND 1-1 (50.0%), IWD = 0.0
    assert second.card == "Bear"
    assert second.iwd == 0.0
    assert second.avg_first_turn == 2.0
  end

  test "gather_host_rows slices rank-3 f32 and rank-2 u8 BinaryBackend tensors cleanly" do
    # Rank-3 f32 tensor: {4, 2, 2}
    t_f32 =
      Nx.iota({4, 2, 2}, type: :f32, backend: Nx.BinaryBackend)

    g_f32 = Lesson09.gather_host_rows(t_f32, [3, 0, 2])
    assert Nx.shape(g_f32) == {3, 2, 2}
    assert Nx.type(g_f32) == {:f, 32}
    assert Nx.to_flat_list(g_f32[[0, .., ..]]) == [12.0, 13.0, 14.0, 15.0]
    assert Nx.to_flat_list(g_f32[[1, .., ..]]) == [0.0, 1.0, 2.0, 3.0]
    assert Nx.to_flat_list(g_f32[[2, .., ..]]) == [8.0, 9.0, 10.0, 11.0]

    # Rank-2 u8 tensor: {3, 3}
    t_u8 = Nx.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], type: :u8, backend: Nx.BinaryBackend)
    g_u8 = Lesson09.gather_host_rows(t_u8, [2, 0])
    assert Nx.type(g_u8) == {:u, 8}
    assert Nx.shape(g_u8) == {2, 3}
    assert Nx.to_flat_list(g_u8) == [7, 8, 9, 1, 2, 3]
  end
end

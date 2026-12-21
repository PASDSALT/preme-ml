defmodule PremeMl.Learn.Lesson00Test do
  use ExUnit.Case, async: true

  alias PremeMl.Learn.Lesson00

  test "dot_and_cosine measures lengths and angles (same, orthogonal, opposite)" do
    r1 = Lesson00.dot_and_cosine([3.0, 4.0], [3.0, 4.0])
    assert_in_delta r1.norm_a, 5.0, 1.0e-6
    assert_in_delta r1.dot, 25.0, 1.0e-6
    assert_in_delta r1.cosine, 1.0, 1.0e-6

    r_ortho = Lesson00.dot_and_cosine([1.0, 2.0, 2.0], [2.0, -1.0, 0.0])
    assert_in_delta r_ortho.norm_a, 3.0, 1.0e-6
    assert_in_delta r_ortho.dot, 0.0, 1.0e-6
    assert_in_delta r_ortho.cosine, 0.0, 1.0e-6

    r_opp = Lesson00.dot_and_cosine([1.0, -2.0], [-2.0, 4.0])
    assert_in_delta r_opp.cosine, -1.0, 1.0e-6
  end

  test "matmul_from_dots matches Nx.dot exactly" do
    a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    b = [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]

    out = Lesson00.matmul_from_dots(a, b)
    assert out == [[58.0, 64.0], [139.0, 154.0]]
    assert out == Nx.dot(Nx.tensor(a, type: :f32), Nx.tensor(b, type: :f32)) |> Nx.to_list()
  end

  test "safe_state_summary extracts 8 normalized floats and never leaks opponent hand" do
    base_proj = %{
      active_player_id: "seat1",
      battlefield: [
        %{controller_id: "seat1", types: [:creature]},
        %{controller_id: "seat1", types: [:artifact, :creature]},
        %{controller_id: "seat1", types: [:land]},
        %{controller_id: "seat2", types: [:creature]}
      ],
      players: %{
        "seat1" => %{life: 16, hand: [%{name: "Bolt"}, %{name: "Mountain"}]},
        "seat2" => %{life: 20, hand: [%{name: "Secret Dragon", mana_value: 9}]}
      }
    }

    v_broadcast = Lesson00.safe_state_summary(base_proj, "seat1")
    assert length(v_broadcast) == 8
    assert Enum.all?(v_broadcast, &is_float/1)

    expected = [16 / 20, 20 / 20, -4 / 20, 2 / 8, 1 / 8, 2 / 7, 1 / 7, 1.0]

    for {actual, exp} <- Enum.zip(v_broadcast, expected) do
      assert_in_delta actual, exp, 1.0e-6
    end

    # Swapping opponent's hidden card or replacing with %{count: 1} MUST produce bit-for-bit identical output
    v_scoped =
      Lesson00.safe_state_summary(
        put_in(base_proj, [:players, "seat2", :hand], %{count: 1}),
        "seat1"
      )

    v_alt_card =
      Lesson00.safe_state_summary(
        put_in(base_proj, [:players, "seat2", :hand], [%{name: "Island", mana_value: 0}]),
        "seat1"
      )

    assert v_broadcast == v_scoped
    assert v_broadcast == v_alt_card

    # Extreme life totals must clamp cleanly
    extreme = put_in(base_proj, [:players, "seat1", :life], 999)
    [clamped_life | _] = Lesson00.safe_state_summary(extreme, "seat1")
    assert_in_delta clamped_life, 2.5, 1.0e-6
  end

  test "relative_option_features appends zero-sum within-decision deltas" do
    rows = Lesson00.relative_option_features([[1.0, 4.0], [3.0, 2.0]])
    assert rows == [[1.0, 4.0, -1.0, 1.0], [3.0, 2.0, 1.0, -1.0]]
    assert Lesson00.relative_option_features([]) == []
  end

  test "split_by_game keeps every beat of the same game in one split" do
    examples =
      for g <- 1..40, beat <- 1..3 do
        %{game_id: "match-g#{g}", beat: beat}
      end

    %{train: tr, val: va} = Lesson00.split_by_game(examples, 5)
    assert length(tr) + length(va) == length(examples)
    assert tr != [] and va != []

    tr_games = tr |> Enum.map(& &1.game_id) |> MapSet.new()
    va_games = va |> Enum.map(& &1.game_id) |> MapSet.new()
    assert MapSet.disjoint?(tr_games, va_games)
  end

  test "extract_pre_decision_pairs threads prev_proj to prevent temporal leakage" do
    init = %{turn: 1, tag: :before_b1}

    beats = [
      %{decision: %{id: :d1}, projection: %{turn: 1, tag: :after_b1}},
      %{decision: nil, projection: %{turn: 2, tag: :after_b2}},
      %{decision: %{id: :d3}, projection: nil},
      %{decision: %{id: :d4}, projection: %{turn: 3, tag: :after_b4}}
    ]

    pairs = Lesson00.extract_pre_decision_pairs(init, beats)

    assert pairs == [
             {%{turn: 1, tag: :before_b1}, %{id: :d1}},
             {%{turn: 2, tag: :after_b2}, %{id: :d3}},
             {%{turn: 2, tag: :after_b2}, %{id: :d4}}
           ]
  end

  test "pack_f32_matrix builds an exact {rows, cols} f32 Nx.Tensor" do
    t = Lesson00.pack_f32_matrix([[1, 2.5, -3], [0, 4.25, 8]])
    assert Nx.type(t) == {:f, 32}
    assert Nx.shape(t) == {2, 3}
    assert Nx.to_flat_list(t) == [1.0, 2.5, -3.0, 0.0, 4.25, 8.0]
  end
end

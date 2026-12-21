defmodule PremeMl.Learn.Lesson06Test do
  use ExUnit.Case, async: true

  alias PremeMl.Learn.Lesson06

  test "select_puct_child balances exploration and flips value for opponent nodes" do
    children = %{
      a: %{n: 10.0, w: 2.0, vl: 0.0, p: 0.5},
      b: %{n: 10.0, w: 8.0, vl: 0.0, p: 0.5}
    }

    # Viewer maximizes Q -> picks :b (q=0.8)
    assert {:b, _} =
             Lesson06.select_puct_child(
               %{actor: "seat1", visits: 20.0, children: children},
               "seat1",
               1.25
             )

    # Opponent minimizes viewer's Q (maximizes 1 - Q) -> picks :a (1 - 0.2 = 0.8)
    assert {:a, _} =
             Lesson06.select_puct_child(
               %{actor: "seat2", visits: 20.0, children: children},
               "seat1",
               1.25
             )

    # Unvisited high-prior child beats visited mediocre child via exploration bonus
    exp_children = %{
      tried: %{n: 8.0, w: 4.4, vl: 0.0, p: 0.4},
      fresh: %{n: 0.0, w: 0.0, vl: 0.0, p: 0.6}
    }

    assert {:fresh, _} =
             Lesson06.select_puct_child(
               %{actor: "seat1", visits: 8.0, children: exp_children},
               "seat1",
               1.25
             )
  end

  test "apply_virtual_loss fans out waves and backprop cleanly restores vl while accumulating w/n" do
    tree = %{
      :root => %{
        actor: "seat1",
        visits: 2.0,
        children: %{
          a: %{n: 1.0, w: 0.6, vl: 0.0, p: 0.5},
          b: %{n: 1.0, w: 0.6, vl: 0.0, p: 0.5}
        }
      },
      {:root, :a} => %{
        actor: "seat2",
        visits: 1.0,
        children: %{
          blk: %{n: 1.0, w: 0.6, vl: 0.0, p: 1.0}
        }
      }
    }

    t1 =
      tree
      |> Lesson06.apply_virtual_loss(:root, :a, 0.18)
      |> Lesson06.apply_virtual_loss({:root, :a}, :blk, 0.18)

    # Because :a now has vl=0.18, its Q drops from 0.60 to 0.60/1.18 = 0.508 -> next sim picks :b!
    assert {:b, _} = Lesson06.select_puct_child(t1[:root], "seat1", 1.25)

    # Backprop weight=1.25, value=0.80, vl=0.18
    t2 = Lesson06.backprop(t1, [{:root, :a}, {{:root, :a}, :blk}], 1.25, 0.80, 0.18)
    assert_in_delta t2[:root].visits, 3.25, 1.0e-6
    assert_in_delta t2[:root].children[:a].vl, 0.0, 1.0e-6
    assert_in_delta t2[:root].children[:a].n, 2.25, 1.0e-6
    assert_in_delta t2[:root].children[:a].w, 1.60, 1.0e-6
    assert_in_delta t2[{:root, :a}].children[:blk].vl, 0.0, 1.0e-6
  end

  test "world_belief_weight boosts instant/flash worlds only when opponent holds open mana" do
    w_inst = %{opp_hand: [%{types: [:instant], keywords: []}]}
    w_flash = %{opp_hand: [%{types: [:creature], keywords: [:flash]}]}
    w_sorc = %{opp_hand: [%{types: [:sorcery], keywords: []}]}

    assert Lesson06.world_belief_weight(w_inst, false) == 1.0
    assert Lesson06.world_belief_weight(w_sorc, false) == 1.0
    assert Lesson06.world_belief_weight(w_inst, true) == 1.25
    assert Lesson06.world_belief_weight(w_flash, true) == 1.25
    assert Lesson06.world_belief_weight(w_sorc, true) == 0.85
  end

  test "blend_choice_probs performs Product-of-Experts log-probability pooling" do
    p1 = %{"a" => 0.8, "b" => 0.2}
    p2 = %{"a" => 0.2, "b" => 0.8}

    # Exact odds check: 4^0.75 * (1/4)^0.25 = 2.0 -> P(a) = 2/3, P(b) = 1/3!
    blended = Lesson06.blend_choice_probs([{p1, 3.0}, {p2, 1.0}])
    assert_in_delta blended["a"], 2.0 / 3.0, 1.0e-5
    assert_in_delta blended["b"], 1.0 / 3.0, 1.0e-5

    # Expert veto check: near-zero probability in one model strongly suppresses option
    veto =
      Lesson06.blend_choice_probs([
        {%{"a" => 0.001, "b" => 0.999}, 0.5},
        {%{"a" => 0.5, "b" => 0.5}, 0.5}
      ])

    assert veto["a"] < 0.05
  end
end

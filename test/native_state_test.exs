defmodule PremeMl.NativeStateTest do
  use ExUnit.Case, async: true
  alias PremeMl.{Dataset, EntityFeatures, NativeState, NativeTransition}

  defp request do
    card = %{
      object_id: 42,
      owner_id: "a",
      controller_id: "a",
      name: "Counterspell",
      mana_value: 2,
      mana_cost: %{U: 2},
      types: [:instant],
      abilities: [],
      keywords: [],
      face_down?: false
    }

    hidden = %{
      card
      | object_id: 70,
        owner_id: "b",
        controller_id: "b",
        name: "Secret",
        face_down?: true
    }

    players = %{
      "a" => %{hand: [card], life: 20, graveyard: [%{card | object_id: 55}]},
      "b" => %{hand: [hidden], life: 20, graveyard: []}
    }

    proj = %{
      players: players,
      battlefield: [hidden],
      stack: [],
      combat: nil,
      viewer_id: "a",
      active_player_id: "a",
      turn_order: ["a", "b"],
      turn_number: 3,
      phase: :precombat_main,
      step: nil
    }

    %{
      proj: proj,
      ctx: %{deck_cards: [%{card: "Counterspell", count: 4}]},
      kind: :priority,
      observation: "",
      items: [
        {"o000", {:cast_spell, 42, %{using: :normal}}, "Cast: [#42] Counterspell",
         "Cast Counterspell"},
        {"o001", :pass_priority, "Pass priority", "Pass priority"}
      ]
    }
  end

  test "engine ID selects the copy in hand regardless of formatting" do
    r = request()
    g = NativeState.graph(r)
    assert {:cast_spell, [42], [], _} = g.actions["o000"]
    assert g.nodes[42].zone == :hand and g.nodes[55].zone == :graveyard
    assert g.library["Counterspell"] == 2
    changed = Enum.map(r.items, fn {k, v, _, _} -> {k, v, "changed", "changed"} end)
    assert NativeState.rows(r) == NativeState.rows(%{r | items: changed})

    assert [{0, 0, 11}, {1, 0, 11}] =
             EntityFeatures.compute_option_entity_links_sparse(
               ["Cast: [#42] Counterspell", "Cast [#42] Counterspell"],
               ["Counterspell"],
               [:my_hand]
             )
  end

  test "private cards and face-down identity cannot affect the graph" do
    r = request()

    changed =
      r
      |> put_in([:proj, :players, "b", :hand], [%{name: "Other"}])
      |> update_in([:proj, :battlefield], fn [c] ->
        [%{c | name: "Other", mana_value: 7, abilities: [%{text: "Draw five"}]}]
      end)

    assert NativeState.graph(r) == NativeState.graph(changed)
    refute inspect(NativeState.graph(r)) =~ "Secret"
    assert NativeTransition.previews(r) == %{}
  end

  test "typed attack, block and target choices retain pairings" do
    assert {:target, [], [9], _} = NativeState.action(:targets, {:object, 9})
    assert {:attack, [4], ["b"], _} = NativeState.action(:attackers, %{4 => {:player, "b"}})
    plan = %{4 => [9], 7 => [3]}
    assert {:block, _, _, ^plan} = NativeState.action(:blockers, plan)
  end

  test "indexed probabilities override display order and partial or malformed maps fail closed" do
    crit = Map.new(0..10, fn i -> {"o#{i}", "attack #{i}"} end)
    probs = Map.new(crit, fn {k, _} -> {k, if(k == "o9", do: 1.0, else: 0.0)} end)
    trace = %{options: [], choice_probabilities: probs}
    assert {:ok, pairs} = Dataset.align_choice(crit, trace)
    assert length(pairs) == 11
    assert {"attack 9", 1.0} in pairs

    for bad <- [
          nil,
          %{},
          Map.delete(probs, "o1"),
          Map.put(probs, "o1", nil),
          Map.put(probs, "o1", -1)
        ] do
      assert :skip = Dataset.align_choice(crit, %{trace | choice_probabilities: bad})
    end

    assert :skip =
             Dataset.align_choice(%{"k" => "Pass priority"}, %{
               options: [%{label: "Pass priority", prob: 1.0}]
             })
  end

  test "key-based choice_probabilities aligns duplicate labels and >8 options" do
    items =
      for i <- 0..10 do
        {"o#{String.pad_leading(Integer.to_string(i), 3, "0")}", {:target, i}, "Target Scholar",
         "Scholar (20 life)"}
      end

    probs = Map.new(items, fn {k, _, _, _} -> {k, if(k == "o010", do: 0.7, else: 0.03)} end)

    assert {:ok, aligned} = NativeState.choice_probabilities(items, probs)
    assert map_size(aligned) == 11
    assert aligned["o010"] == 0.7
    assert :ambiguous = NativeState.choice_probabilities(items, Map.delete(probs, "o000"))
    assert :ambiguous = NativeState.choice_probabilities(items, Map.put(probs, "o000", -0.1))

    # Legacy labels/2 still refuses duplicates and partial lists
    r_items = request().items

    [a, b] =
      opts = [%{label: "Pass priority", prob: 0.1}, %{label: "Cast Counterspell", prob: 0.9}]

    assert {:ok, %{"o000" => 0.9, "o001" => 0.1}} = NativeState.labels(r_items, opts)
    assert :ambiguous = NativeState.labels(r_items, [a, a])
    assert :ambiguous = NativeState.labels(r_items, [b])
  end

  test "a recorded public sickness flag is restored by object ID only" do
    p = request().proj
    assert Dataset.decision_projection(p, %{}) == p
    annotated = Dataset.decision_projection(p, %{summoning_sick_ids: [70]})
    assert hd(annotated.battlefield).summoning_sick?
    refute Map.has_key?(hd(p.battlefield), :summoning_sick?)
  end

  test "entity text ignores keyword enumeration order" do
    c = hd(request().proj.players["a"].hand)
    a = EntityFeatures.entity_text(:my_hand, %{c | keywords: [:haste, :trample]}, "a")
    b = EntityFeatures.entity_text(:my_hand, %{c | keywords: [:trample, :haste]}, "a")
    assert a == b
  end

  test "v2 joins an indexed cast to one copy and never substitutes a graveyard copy" do
    names = ["Counterspell", "Counterspell"]
    zones = [:my_gy, :my_hand]
    texts = ["Cast: [#42] Counterspell", "Cast [#81] Counterspell"]
    assert [{0, 1, 11}] == EntityFeatures.indexed_links(texts, names, zones, [55, 42], 16)
    assert [] == EntityFeatures.indexed_links(texts, ["Counterspell"], [:my_gy], [55], 16)
  end
end

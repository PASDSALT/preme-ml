defmodule PremeMl.NativeTest do
  use ExUnit.Case, async: true
  alias PremeMl.Native
  alias PremeMl.Native.{State, Ranker}
  alias Preme.{CardDefinition, CardStore}

  defp card(id) do
    %{
      object_id: id,
      controller_id: :a,
      owner_id: :a,
      name: "Same",
      types: [:creature],
      power: 2,
      toughness: 2,
      keywords: [],
      mana_cost: %{U: 2},
      abilities: [%{kind: :activated, text: "never score this"}]
    }
  end

  defp view do
    p = %{
      life: 20,
      counters: %{},
      mana_pool: %{U: 1},
      graveyard: [],
      library: %{count: 45},
      hand: []
    }

    %{
      viewer_id: :a,
      active_player_id: :a,
      priority_player_id: :a,
      phase: :combat,
      step: :declare_attackers,
      turn_number: 3,
      combat: nil,
      stack: [],
      players: %{a: %{p | hand: Enum.map(1..8, &card/1)}, b: %{p | hand: %{count: 3}}},
      battlefield: Enum.map(9..43, &card/1),
      pending_prompt: nil
    }
  end

  defp ctx(scorer) do
    {Native, ctx} = Native.seat(scorer)
    Map.put(ctx, :card_store, CardStore.new([]))
  end

  test "graph is independent of display text and hidden cards with no entity cap" do
    v = view()
    store = CardStore.new([])
    graph = State.build(v, [], store)
    assert map_size(graph.nodes) == 43
    assert graph.nodes[1].mana_cost == %{U: 2}
    assert graph.players.a.mana_pool == %{U: 1}

    altered =
      v
      |> put_in([:players, :b, :hand], [card(92), card(93), card(94)])
      |> put_in([:players, :b, :library], %{count: 45, cards: [card(95)]})
      |> Map.update!(:battlefield, fn cards ->
        Enum.map(cards, &%{&1 | name: "Other", abilities: [%{kind: :activated, text: "new"}]})
      end)

    assert graph == State.build(altered, [], store)
  end

  test "typed effects and combat, attachment and stack relations preserve endpoints" do
    defn = %CardDefinition{
      name: "Same",
      oracle_id: "x",
      layout: "normal",
      abilities: [%{kind: :spell, effect: {:damage, :target, 3}, text: "ignored"}]
    }

    v = %{
      view()
      | battlefield: [
          Map.put(card(9), :attached_to, 10),
          card(10),
          Map.put(card(11), :face_down?, true)
        ],
        combat: %{
          attackers: [
            %{attacker_id: 10, blocked_by: [11], blocked?: true, target: %{player_id: :b}}
          ]
        },
        stack: [Map.put(card(12), :stack_info, %{targets: [%{object_id: 11}]})]
    }

    g = State.build(v, [], CardStore.new([defn]))
    assert g.nodes[11].printed == []
    assert g.nodes[10].printed == [%{kind: :spell, effect: {:damage, :target, 3}}]
    assert {9, :attached_to, {:object, 10}} in g.edges
    assert {11, :blocks, {:object, 10}} in g.edges
    assert {12, :targets, {:object, 11}} in g.edges
    assert {10, :attacks, {:player, :b}} in g.edges
  end

  test "same-name objects and modes survive reordering and more than 16 options" do
    chosen = {:cast_spell, 8, %{using: :flashback}}
    actions = [:pass_priority, chosen | Enum.map(1..22, &{:cast_spell, &1, %{using: :normal}})]
    f = fn r -> Enum.map(r.actions, fn x -> if x == chosen, do: 2, else: -1 end) end

    for legal <- [actions, Enum.reverse(actions)] do
      assert {^chosen, _} = Native.choose_action(view(), legal, [], ctx(f))
    end

    assert_raise ArgumentError, fn ->
      Native.choose_action(view(), actions, [], ctx(fn _ -> [1] end))
    end
  end

  test "target and ordered card answers return original IDs, selected without replacement" do
    f = fn r -> Enum.with_index(r.actions, fn _, i -> i end) end

    p = %{
      id: 1,
      kind: :choose_targets,
      options: %{legal_targets: [{:object, 1}, {:object, 2}], max_targets: 1}
    }

    assert {[{:object, 2}], _} = Native.answer_prompt(view(), p, [], ctx(f))
    p = %{id: 2, kind: :order_library_cards, options: %{cards: [card(3), card(4), card(5)]}}
    assert {[5, 4, 3], _} = Native.answer_prompt(view(), p, [], ctx(f))
  end

  defp decks do
    land = %CardDefinition{
      oracle_id: "l",
      name: "Source",
      layout: "normal",
      supported?: true,
      types: [:land],
      supertypes: [:basic],
      subtypes: ["Island"]
    }

    creatures =
      for i <- 1..9 do
        %CardDefinition{
          oracle_id: "c#{i}",
          name: "Body #{i}",
          layout: "normal",
          supported?: true,
          types: [:creature],
          power: 3,
          toughness: 2,
          mana_value: 1,
          mana_cost: %{generic: 1}
        }
      end

    deck = List.duplicate(land, 24) ++ Enum.flat_map(creatures, &List.duplicate(&1, 4))
    {CardStore.new([land | creatures]), %{a: deck, b: deck}}
  end

  test "record, round-trip, train, play and reject truncated games" do
    {store, ds} = decks()
    teachers = %{a: :teacher, b: :teacher}

    assert {:ok, %{rows: [_ | _] = rows}} =
             Native.record(store, ds, teachers, seed: 44, max_turns: 60)

    assert rows == :erlang.binary_to_term(:erlang.term_to_binary(rows), [:safe])
    model = Ranker.fit(rows)
    assert map_size(model.weights) > 0

    assert %{status: :finished, findings: [], audit_flags: [], prompt_retries: 0} =
             Native.play(store, ds, %{a: Native.seat(model), b: Native.seat(:teacher)},
               seed: 88,
               max_turns: 60
             )

    game =
      Native.play(store, ds, %{a: Native.seat(:teacher), b: Native.seat(:teacher)},
        seed: 88,
        max_turns: 60
      )

    digest = CardStore.snapshot_digest(store)
    assert :ok = Native.Verification.check(store, ds, game, digest)

    bad =
      Map.update!(game, :attempts, fn ats ->
        List.update_at(
          ats,
          0,
          &Map.put(&1, :outcome, {:cancelled, %{root_attempt: 1, rolled_back_attempts: [1]}})
        )
      end)

    assert {:error, {:error, {:diverged, 1, _, _}}} =
             Native.Verification.check(store, ds, bad, digest)

    assert {:error, {:verification_exception, mod, msg}} =
             Native.Verification.check(
               store,
               :not_a_deck_map,
               %{
                 status: :finished,
                 findings: [],
                 audit_flags: [],
                 steps: 0,
                 turns: 0,
                 seed: 1,
                 turn_order: [:a, :b],
                 outcome: {:win, :a},
                 attempts: [],
                 action_log: [],
                 transcript: []
               },
               "digest"
             )

    assert is_atom(mod) and is_binary(msg) and byte_size(msg) > 0

    assert_raise MatchError, fn -> Ranker.fit([%{hd(rows) | answer: :invalid}]) end
    assert {:error, info} = Native.record(store, ds, teachers, max_steps: 1)
    refute Map.has_key?(info, :rows)
  end

  test "a cancelled activation is excluded even if the engine counted zero prompt retries" do
    activation = {:a, {:activate_ability, 5, {:line, 2}}}

    game = %{
      policy_decisions: 1,
      status: :finished,
      prompt_retries: 0,
      action_log: [activation, {:a, {:respond, 54, :cancel}}]
    }

    assert Native.Record.verify(game, [activation]) == :cancelled

    assert Native.Record.verify(%{game | action_log: [{:a, :pass_priority}]}, [activation]) ==
             :action_mismatch

    paid = %{game | action_log: [activation, {:a, :auto_pay_all_sources}]}
    assert Native.Record.verify(paid, [activation]) == :ok
    assert Native.Record.verify(%{paid | prompt_retries: 1}, [activation]) == :prompt_retry
  end

  test "only a search prompt's eligible objects enter the model" do
    prompt = %{
      id: 1,
      kind: :search_library,
      options: %{candidates: [52, 53], library: [card(51), card(52), card(53)], min: 1, max: 1}
    }

    v = %{view() | pending_prompt: prompt}

    f = fn r ->
      assert r.actions == [52, 53]
      refute Map.has_key?(r.state.nodes, 51)
      assert r.state.nodes[52].zone == :prompt
      [0, 1]
    end

    assert {[53], _} = Native.answer_prompt(v, prompt, [], ctx(f))
  end

  test "an unsupported prompt delegates without generating a training target" do
    {Native, c} =
      Native.seat(fn _ -> flunk("scorer called") end,
        on_decision: fn _ -> flunk("label emitted") end,
        on_delegate: fn k -> send(self(), k) end
      )

    p = %{id: 4, kind: :order_triggers, options: %{trigger_ids: [4, 3]}}
    assert {[4, 3], _} = Native.answer_prompt(view(), p, [], c)
    assert_received :order_triggers
  end

  test "batched private EachPlayer choices and unknown continuations prevent world sampling" do
    {store, ds} = decks()

    {:awaiting_input, pid, prompt, g, _} =
      Preme.Engine.new_game(%{turn_order: [:a, :b], decks: ds, seed: 6})

    {:ok, g} = Native.Playout.step(g, pid, {:respond, prompt.id, :a}, store)

    {:awaiting_input, :a, _disc_prompt, g_disc, _} =
      Preme.Effects.VM.run(g, {:discard_cards, :each_player, 1}, %{controller_id: :a})

    assert {:error, :batched_private_choices} = Native.World.sample_safe(g_disc, :a, 123)

    assert_raise ArgumentError, ~r/:batched_private_choices/, fn ->
      Native.World.sample(g_disc, :a, 123)
    end

    bad_prompt = %Preme.Prompt{
      id: 999,
      kind: :choose_objects,
      player_id: :a,
      message: "Unknown continuation",
      continuation: {__MODULE__, :unknown_continuation, %{}},
      options: %{candidates: []}
    }

    bad_state = %{g | pending_prompt: bad_prompt}
    assert {:error, :incompatible_checkpoint} = Native.World.sample_safe(bad_state, :a, 123)

    assert_raise ArgumentError, ~r/:incompatible_checkpoint/, fn ->
      Native.World.sample(bad_state, :a, 123)
    end
  end

  test "sampled worlds preserve visible cards, hand sizes, zones and randomize hidden cards" do
    {store, ds} = decks()

    {:awaiting_input, pid, prompt, g, _} =
      Preme.Engine.new_game(%{turn_order: [:a, :b], decks: ds, seed: 6})

    {:ok, g} = Native.Playout.step(g, pid, {:respond, prompt.id, :a}, store)
    a = Native.World.sample(g, :a, 123)
    b = Native.World.sample(g, :a, 456)
    assert g.zones[{:hand, :a}] == a.zones[{:hand, :a}]
    assert length(a.zones[{:hand, :b}]) == 7
    assert a.zones[{:hand, :b}] != b.zones[{:hand, :b}]
    assert a.zones[{:library, :a}] != b.zones[{:library, :a}]
    assert Preme.Projection.for_player(g, :a) == Preme.Projection.for_player(a, :a)

    for {zone, ids} <- a.zones do
      assert length(ids) == length(g.zones[zone])
      for id <- ids, do: assert(a.objects[id].zone == zone)
    end

    assert Enum.sort(Enum.concat(Map.values(a.zones))) ==
             Enum.sort(Enum.concat(Map.values(g.zones)))

    # Two different actual orders and opponent hands give the same
    # sample when the same independent sampling seed is applied.
    assert a == Native.World.sample(b, :a, 123)
    top = hd(g.zones[{:library, :a}])
    fixed = Native.World.sample(%{g | frozen_library_tops: %{a: top}}, :a, 456)
    assert fixed.zones == b.zones
    assert fixed.frozen_library_tops.a == hd(fixed.zones[{:library, :a}])
    refute fixed.frozen_library_tops.a == top
  end

  test "paired returns use all worlds or withhold the comparison" do
    win = {:ok, 1.0}
    loss = {:ok, 0.0}
    assert %{status: :tie} = Native.Rollout.summarize([[win, loss], [loss, win]], 0.25)

    assert %{status: :changed, points: [1.0, 0.5], probabilities: [a, b]} =
             Native.Rollout.summarize([[win, loss], [win, win]], 0.25)

    assert_in_delta a / b, :math.exp(2.0), 1.0e-10

    assert %{status: :incomplete, errors: %{rejected: 1}} =
             Native.Rollout.summarize([[win, loss], [win, {:error, :rejected}]], 0.25)
  end

  test "verified decisions replay, share world samples, and stay aligned for graph training" do
    {store, ds} = decks()
    {:ok, info} = Native.record(store, ds, %{a: :teacher, b: :teacher}, seed: 44, max_turns: 60)
    assert length(info.rows) == length(info.steps)
    assert Enum.sort(info.steps) == info.steps
    assert length(Enum.uniq(info.steps)) < length(info.steps)
    {rows, stats} = Native.Rollout.label(store, ds, info, positions: 4, worlds: 2)
    assert map_size(stats) == 4
    assert Enum.map(rows, & &1.request) == Enum.map(info.rows, & &1.request)

    for {i, s} <- stats do
      row = Enum.at(rows, i)
      assert s.branches == 2 * length(row.request.actions)
      assert Enum.at(row.request.actions, row.selected) == row.answer
      if s.status != :changed, do: assert(row == Enum.at(info.rows, i))
    end

    assert %Native.GraphPolicy{} = Native.GraphPolicy.fit(rows, epochs: 1)

    {unchanged, short} =
      Native.Rollout.label(store, ds, info, positions: 4, worlds: 2, max_steps: 1)

    assert unchanged == info.rows
    assert Enum.all?(Map.values(short), &(&1.status == :incomplete))
  end
end

defmodule PremeMl.Native.NestedPaymentTest do
  use ExUnit.Case, async: true
  alias Preme.{CardDefinition, CardStore, Engine}
  alias PremeMl.Native.Playout

  test "a nested cast emits CastSpell before the enclosing mana ability rolls it back" do
    counter = {:remove_counters, :self, "+1/+1", 1}

    ability = fn line, cost ->
      %{
        id: {:line, line},
        line: line,
        kind: :activated,
        source_zones: [:battlefield],
        cost: cost,
        targets: [],
        effect: {:add_mana, :C, 1}
      }
    end

    rig = %CardDefinition{
      oracle_id: "rig",
      name: "Rig",
      layout: "normal",
      supported?: true,
      types: [:artifact],
      mana_cost: %{},
      mana_value: 0,
      abilities: [ability.(1, [{:mana, %{generic: 1}}, counter]), ability.(2, [counter])]
    }

    cast =
      {:cast_from_objects, :controller, {:objects_in, :your_hand, :card},
       %{from_zone: :hand, without_paying?: true, max_casts: 1}}

    free = %{ability.(1, [counter]) | effect: {:seq, [cast, {:add_mana, :C, 1}]}}
    caster = %{rig | name: "Caster", oracle_id: "caster", abilities: [free]}

    spell = %CardDefinition{
      oracle_id: "tax",
      name: "Tax",
      layout: "normal",
      supported?: true,
      types: [:sorcery],
      mana_cost: %{generic: 2},
      mana_value: 2,
      abilities: [
        %{id: {:line, 1}, line: 1, kind: :additional_cost, cost: [{:mana, %{generic: 1}}]},
        %{
          id: {:line, 2},
          line: 2,
          kind: :spell,
          targets: [],
          effect: {:change_life, :gain, :controller, 1}
        }
      ]
    }

    store = CardStore.new([rig, spell, caster])

    players = %{
      a: %{
        hand: [%{card_def: spell}],
        battlefield: [
          %{card_def: caster, counters: %{"+1/+1" => 1}},
          %{card_def: rig, counters: %{"+1/+1" => 1}}
        ]
      },
      b: %{},
      c: %{}
    }

    {:ok, state, _} = Engine.from_setup(%{turn_order: [:a, :b, :c], players: players, seed: 7})

    %{"caster" => source, "rig" => oid} =
      Map.new(state.zones[:battlefield], fn id -> {state.objects[id].definition_id, id} end)

    # Start paying for Rig, then cast a spell with an additional cost through Caster.
    {:ok, paying} = Playout.step(state, :a, {:activate_mana_ability, oid, {:line, 1}}, store)
    {:ok, choice} = Playout.step(paying, :a, {:activate_mana_ability, source, {:line, 1}}, store)
    [card] = choice.pending_prompt.options.cards

    {:ok, tax} =
      Playout.step(choice, :a, {:respond, choice.pending_prompt.id, {:cast, card}}, store)

    # Spending the last counter invalidates Rig’s first ability. The concession
    # forces PREME to refresh the nested payment before resuming that ability.
    {:ok, paying} = Playout.step(tax, :a, {:activate_mana_ability, oid, {:line, 2}}, store)
    {:ok, paying} = Playout.step(paying, :c, :concede, store)

    assert {:error, :cancelled} =
             Playout.step(paying, :a, {:respond, paying.pending_prompt.id, :cancel}, store)

    inner = {:respond, paying.pending_prompt.id, :auto_pay}
    {:ok, done, events} = Engine.handle_action(paying, :a, inner)
    assert Enum.any?(events, &match?(%Preme.Events.CastSpell{}, &1))
    assert Preme.Events.cancelled?(events, {:mana_ability, oid, {:line, 1}})
    assert done.zones[:stack] == []
    assert card in done.zones[{:hand, :a}]
    assert done.players.c.lost?
    assert {:ok, ^done} = Playout.step(paying, :a, inner, store)
    assert {:leaf, ^done} = Playout.step_horizon(paying, :a, inner, store, horizon: 0)

    # A replay of the same session alone cannot detect a misattributed undo.
    actions = [
      {:a, {:activate_mana_ability, oid, {:line, 1}}},
      {:a, {:activate_mana_ability, source, {:line, 1}}},
      {:a, {:respond, choice.pending_prompt.id, {:cast, card}}},
      {:a, {:activate_mana_ability, oid, {:line, 2}}},
      {:c, :concede},
      {:a, inner}
    ]

    {attempts, {^done, _}} =
      Enum.map_reduce(actions, {state, Preme.Playtest.Session.new()}, fn {pid, action},
                                                                         {g, session} ->
        {{:ok, next, _}, record, updated} =
          Preme.Playtest.Session.run(session, g, pid, action, card_store: store, source: :policy)

        {record, {next, updated}}
      end)

    {:cancelled, rollback} = List.last(attempts).outcome
    assert rollback.root_attempt == 1
    assert rollback.rolled_back_attempts == [1, 2, 3, 4, 6]

    # Preme.Playtest.Session now tracks activation IDs directly and Reproducer.verify_bundle
    # compares exact :outcome (both root_attempt and rolled_back_attempts) on every attempt.
    # Replaying through Session with a tampered root_attempt or rolled_back_attempts diverges.
    {replayed_attempts, {^done, _}} =
      Enum.map_reduce(actions, {state, Preme.Playtest.Session.new()}, fn {pid, action},
                                                                         {g, session} ->
        {{:ok, next, _}, record, updated} =
          Preme.Playtest.Session.run(session, g, pid, action, card_store: store, source: :policy)

        {record, {next, updated}}
      end)

    assert List.last(replayed_attempts).outcome == List.last(attempts).outcome

    tampered_root =
      List.update_at(attempts, -1, fn rec ->
        %{rec | outcome: {:cancelled, %{rollback | root_attempt: 3}}}
      end)

    refute List.last(replayed_attempts).outcome == List.last(tampered_root).outcome

    tampered_children =
      List.update_at(attempts, -1, fn rec ->
        %{rec | outcome: {:cancelled, %{rollback | rolled_back_attempts: [1, 6]}}}
      end)

    refute List.last(replayed_attempts).outcome == List.last(tampered_children).outcome
  end
end

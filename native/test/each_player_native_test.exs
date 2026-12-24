defmodule PremeMl.Native.EachPlayerNativeTest do
  @moduledoc """
  D6 P6-contract tests for `PremeMl.Native` across 3-player `EachPlayer` fixtures:

    * `State.build/3` preserves ordered `prompt.earlier_choices` on public choices,
      keeps `[]` on first and private choices, and sorts `keywords`
    * `Choices` aligns legal option order for `:confirm_may` with `earlier_choices`
    * `Graph.encode/1` succeeds on 3-player `EachPlayer` prompts and stays invariant
      when unrelated hidden cards in opponents' hands and deeper libraries are swapped
    * `World.sample_safe/3` fails closed on private multi-library looks and pins
      both libraries' revealed top cards on public multi-library looks
  """

  use ExUnit.Case, async: true

  alias Preme.{CardDefinition, CardStore, Engine, Projection, Zones}
  alias Preme.Effects.VM
  alias PremeMl.Native.{Choices, Graph, State, World}

  defp card(name, types, opts \\ []) do
    %CardDefinition{
      oracle_id: "d6-nat-#{name}",
      name: name,
      layout: "normal",
      types: types,
      subtypes: Keyword.get(opts, :subtypes, []),
      mana_cost: %{},
      mana_value: Keyword.get(opts, :mv, 1),
      power: if(:creature in types, do: 2, else: nil),
      toughness: if(:creature in types, do: 2, else: nil),
      supported?: true,
      abilities: Keyword.get(opts, :abilities, [])
    }
  end

  defp three_player_fixture(opts \\ []) do
    swap_tag = Keyword.get(opts, :swap_tag, "")
    keep_hand_for = Keyword.get(opts, :keep_hand_for)

    c1 = card("BearA", [:creature])
    c2 = card("BearB", [:creature])
    art = card("Relic", [:artifact])
    land = card("Plains", [:land], subtypes: ["Plains"])
    deep_a = card("DeepCardA#{swap_tag}", [:artifact])
    deep_b = card("DeepCardB#{swap_tag}", [:artifact])

    player_spec = fn tag, pid ->
      h_suffix = if keep_hand_for == pid, do: "", else: swap_tag

      %{
        battlefield: [
          %{card_def: card("#{tag}BearA", [:creature]), tapped?: true},
          %{card_def: card("#{tag}BearB", [:creature]), tapped?: true},
          %{card_def: art, tapped?: false},
          %{card_def: land, tapped?: false}
        ],
        hand: [
          %{card_def: card("#{tag}SecretHandA#{h_suffix}", [:creature])},
          %{card_def: card("#{tag}SecretHandB#{h_suffix}", [:creature])}
        ],
        graveyard: [%{card_def: c1}, %{card_def: c2}],
        library: [
          %{card_def: card("#{tag}SecretLibA", [:creature])},
          %{card_def: card("#{tag}SecretLibB", [:creature])},
          %{card_def: deep_a},
          %{card_def: deep_b}
        ]
      }
    end

    {:ok, state, _} =
      Engine.from_setup(%{
        turn_order: [:alice, :bob, :carol],
        active_player_id: :alice,
        step: :precombat_main,
        seed: 42,
        players: %{
          alice: player_spec.("Alice", :alice),
          bob: player_spec.("Bob", :bob),
          carol: player_spec.("Carol", :carol)
        }
      })

    store =
      state.objects
      |> Map.values()
      |> Enum.map(& &1.base)
      |> Enum.uniq_by(& &1.oracle_id)
      |> CardStore.new()

    {state, store}
  end

  defp start_op(state, op) do
    src =
      Enum.find(state.zones.battlefield, fn oid ->
        o = state.objects[oid]
        o.controller_id == :alice and o.base.name == "AliceBearA"
      end)

    VM.run(state, op, %{controller_id: :alice, source_object_id: src})
  end

  test "State.build preserves ordered earlier_choices on public EachPlayer prompts and hides private ones" do
    {s0, store} = three_player_fixture()

    # Public multi-player :confirm_may across 3 seats
    {:awaiting_input, :alice, p_a, s_a, _} =
      start_op(s0, {:may, :each_player, {:mill, :controller, 1}})

    view_a = Projection.for_player(s_a, :alice)
    st_a = State.build(view_a, [], store)
    assert st_a.prompt.earlier_choices == []

    # Choices aligns :confirm_may options as [false, true]
    assert [false, true] = Choices.choices(view_a.pending_prompt)

    {:awaiting_input, :bob, p_b, s_b, _} =
      Engine.handle_action(s_a, :alice, {:respond, p_a.id, true})

    view_b = Projection.for_player(s_b, :bob)
    st_b = State.build(view_b, [], store)
    assert st_b.prompt.earlier_choices == [%{player_id: :alice, choice: true}]

    {:awaiting_input, :carol, _p_c, s_c, _} =
      Engine.handle_action(s_b, :bob, {:respond, p_b.id, false})

    view_c = Projection.for_player(s_c, :carol)
    st_c = State.build(view_c, [], store)

    assert st_c.prompt.earlier_choices == [
             %{player_id: :alice, choice: true},
             %{player_id: :bob, choice: false}
           ]

    # Public KeepPerType has ordered earlier_choices and no legacy previous_choices
    {:awaiting_input, :alice, pk_a, sk_a, _} =
      start_op(s0, {:choose_keep_per_type_and_sacrifice, :each_player, [:creature, :land]})

    keep_a = Map.new(pk_a.options.candidates_by_type, fn {t, [id | _]} -> {t, id} end)

    {:awaiting_input, :bob, _pk_b, sk_b, _} =
      Engine.handle_action(sk_a, :alice, {:respond, pk_a.id, keep_a})

    view_kb = Projection.for_player(sk_b, :bob)
    refute Map.has_key?(view_kb.pending_prompt.options, :previous_choices)
    st_kb = State.build(view_kb, [], store)
    assert st_kb.prompt.earlier_choices == [%{player_id: :alice, choice: keep_a}]

    # Private Discard keeps earlier_choices == []
    {:awaiting_input, :alice, pd_a, sd_a, _} = start_op(s0, {:discard_cards, :each_player, 1})

    {:awaiting_input, :bob, _pd_b, sd_b, _} =
      Engine.handle_action(sd_a, :alice, {:respond, pd_a.id, [hd(pd_a.options.hand)]})

    st_db = State.build(Projection.for_player(sd_b, :bob), [], store)
    assert st_db.prompt.earlier_choices == []
  end

  test "State.build sorts keywords on battlefield, library_top, and prompt reveals" do
    view = %{
      viewer_id: :a,
      phase: :precombat_main,
      step: :precombat_main,
      turn_number: 2,
      active_player_id: :a,
      priority_player_id: :a,
      passed_priority: [],
      combat: nil,
      battlefield: [
        %{
          object_id: 1,
          name: "Angel",
          owner_id: :a,
          controller_id: :a,
          kind: :card,
          face_down?: false,
          tapped?: false,
          damage_marked: 0,
          counters: %{},
          types: [:creature],
          supertypes: [],
          subtypes: ["Angel"],
          colors: [:white],
          keywords: [:vigilance, :flying, :first_strike],
          abilities: []
        }
      ],
      stack: [],
      exile: [],
      command: [],
      entering_battlefield: [],
      players: %{
        a: %{
          life: 20,
          counters: %{},
          mana_pool: %{},
          hand: [],
          graveyard: [],
          library: %{
            count: 3,
            top: %{
              object_id: 2,
              name: "Vampire",
              owner_id: :a,
              controller_id: :a,
              kind: :card,
              face_down?: false,
              tapped?: false,
              damage_marked: 0,
              counters: %{},
              types: [:creature],
              supertypes: [],
              subtypes: [],
              colors: [:black],
              keywords: [:lifelink, :deathtouch],
              abilities: []
            }
          }
        },
        b: %{
          life: 20,
          counters: %{},
          mana_pool: %{},
          hand: %{count: 2},
          graveyard: [],
          library: %{count: 3}
        }
      },
      pending_prompt: %{
        kind: :scry,
        revealed_cards: [
          %{
            object_id: 3,
            name: "Knight",
            owner_id: :a,
            controller_id: :a,
            kind: :card,
            face_down?: false,
            tapped?: false,
            damage_marked: 0,
            counters: %{},
            types: [:creature],
            supertypes: [],
            subtypes: [],
            colors: [:white],
            keywords: [:trample, :haste],
            abilities: []
          }
        ],
        options: %{cards: []}
      }
    }

    st = State.build(view, [], CardStore.new([]))
    assert st.nodes[1].keywords == [:first_strike, :flying, :vigilance]
    assert st.nodes[2].keywords == [:deathtouch, :lifelink]
    assert st.nodes[3].keywords == [:haste, :trample]
  end

  test "Graph.encode stays invariant under unrelated hidden-card swaps across 3-player EachPlayer prompts" do
    {s0_a, store_a} = three_player_fixture(swap_tag: "", keep_hand_for: :bob)
    {s0_b, store_b} = three_player_fixture(swap_tag: "_SWAPPED", keep_hand_for: :bob)

    op = {:may, :each_player, {:mill, :controller, 1}}
    {:awaiting_input, :alice, pa1, sa1, _} = start_op(s0_a, op)

    {:awaiting_input, :bob, _pb1, sb1, _} =
      Engine.handle_action(sa1, :alice, {:respond, pa1.id, true})

    {:awaiting_input, :alice, pa2, sa2, _} = start_op(s0_b, op)

    {:awaiting_input, :bob, _pb2, sb2, _} =
      Engine.handle_action(sa2, :alice, {:respond, pa2.id, true})

    st1 = State.build(Projection.for_player(sb1, :bob), [], store_a)
    st2 = State.build(Projection.for_player(sb2, :bob), [], store_b)

    assert st1 == st2

    req1 = %{state: st1, kind: :confirm_may, source: nil, assigned: %{}, actions: [false, true]}
    req2 = %{state: st2, kind: :confirm_may, source: nil, assigned: %{}, actions: [false, true]}

    assert Graph.encode(req1) == Graph.encode(req2)
  end

  test "World.sample_safe handles one chooser across two opponent libraries (private rejected, public pinned)" do
    {s0, _store} = three_player_fixture()

    private_op =
      {:look_top_and_pick, :controller, 2, {:type, :creature},
       %{
         library_owner: :each_opponent,
         max: 1,
         up_to?: true,
         reveal_all?: false,
         destination: :hand,
         rest_destination: :graveyard
       }}

    {:awaiting_input, :alice, _p_priv, s_priv, _} = start_op(s0, private_op)
    assert {:error, :batched_private_choices} = World.sample_safe(s_priv, :alice, 19)

    public_op =
      {:look_top_and_pick, :controller, 2, {:type, :creature},
       %{
         library_owner: :each_opponent,
         max: 1,
         up_to?: true,
         reveal_all?: true,
         destination: :hand,
         rest_destination: :graveyard
       }}

    {:awaiting_input, :alice, p_pub1, s_pub1, _} = start_op(s0, public_op)
    bob_top = Enum.take(Zones.ids(s_pub1, {:library, :bob}), 2)
    carol_top = Enum.take(Zones.ids(s_pub1, {:library, :carol}), 2)

    for seed <- 1..5 do
      assert {:ok, sampled} = World.sample_safe(s_pub1, :alice, seed)
      assert Enum.take(Zones.ids(sampled, {:library, :bob}), 2) == bob_top
      assert Enum.take(Zones.ids(sampled, {:library, :carol}), 2) == carol_top
    end

    {:awaiting_input, :alice, _p_pub2, s_pub2, _} =
      Engine.handle_action(s_pub1, :alice, {:respond, p_pub1.id, [hd(bob_top)]})

    for seed <- 1..5 do
      assert {:ok, sampled} = World.sample_safe(s_pub2, :alice, seed)
      assert Enum.take(Zones.ids(sampled, {:library, :bob}), 2) == bob_top
      assert Enum.take(Zones.ids(sampled, {:library, :carol}), 2) == carol_top
    end
  end
end

defmodule PremeMl.NativeV2Test do
  use ExUnit.Case, async: true
  alias Preme.{CardDefinition, CardStore}
  alias PremeMl.Native
  alias PremeMl.Native.{Choices, Graph, IR, Playout, Roles, Sickness, State, World}

  defp base_view do
    p = %{
      life: 20,
      counters: %{},
      mana_pool: %{},
      graveyard: [],
      library: %{count: 45},
      hand: []
    }

    %{
      viewer_id: :a,
      active_player_id: :a,
      priority_player_id: :a,
      phase: :precombat_main,
      step: :main,
      turn_number: 3,
      combat: nil,
      stack: [],
      players: %{a: p, b: %{p | hand: %{count: 4}}},
      battlefield: [],
      pending_prompt: nil
    }
  end

  defp make_card(id, overrides) do
    Map.merge(
      %{
        object_id: id,
        controller_id: :a,
        owner_id: :a,
        name: "Card #{id}",
        types: [:creature],
        supertypes: [],
        subtypes: [],
        colors: [],
        power: 2,
        toughness: 2,
        mana_value: 2,
        mana_cost: %{generic: 2},
        keywords: [],
        tapped?: false,
        face_down?: false,
        token?: false,
        counters: %{},
        abilities: []
      },
      overrides
    )
  end

  test "basic lands produce distinct mana colors and populate player mana_supply" do
    island =
      make_card(1, %{
        name: "Island",
        types: [:land],
        supertypes: [:basic],
        subtypes: ["Island"],
        mana_cost: nil,
        mana_value: 0,
        power: nil,
        toughness: nil
      })

    plains =
      make_card(2, %{
        name: "Plains",
        types: [:land],
        supertypes: [:basic],
        subtypes: ["Plains"],
        mana_cost: nil,
        mana_value: 0,
        power: nil,
        toughness: nil
      })

    tapped_mtn =
      make_card(3, %{
        name: "Mountain",
        types: [:land],
        supertypes: [:basic],
        subtypes: ["Mountain"],
        tapped?: true,
        mana_cost: nil,
        mana_value: 0,
        power: nil,
        toughness: nil
      })

    v =
      base_view()
      |> put_in([:players, :a, :hand], [island, plains])
      |> Map.put(:battlefield, [
        %{island | object_id: 10},
        %{plains | object_id: 11},
        %{tapped_mtn | object_id: 12}
      ])

    st = State.build(v, [], CardStore.new([]))
    assert st.version == 2
    assert st.players.a.mana_supply.total_lands == 3
    assert st.players.b.mana_supply.total_lands == 0
    assert st.players.b.mana_supply.untapped_sources == 0
    assert st.players.a.mana_supply.untapped_lands == 2
    assert st.players.a.mana_supply.untapped_sources == 2
    assert st.players.a.mana_supply[:U] == 1
    assert st.players.a.mana_supply[:W] == 1
    assert st.players.a.mana_supply[:R] == 0

    req = %{
      state: st,
      kind: :priority,
      source: nil,
      assigned: %{},
      actions: [{:play_land, 1}, {:play_land, 2}]
    }

    {nodes, _ctx, _acts} = Graph.encode(req)
    assert nodes[{:object, 1}] != nodes[{:object, 2}]
    assert {{:produces, :U}, 1.0} in nodes[{:object, 1}]
    assert {{:produces, :W}, 1.0} in nodes[{:object, 2}]
  end

  test "projected protection strings distinguish Soltari Monk vs Soltari Priest and block legality" do
    monk = make_card(1, %{colors: [:white], keywords: [:shadow, {:protection, "black"}]})
    priest = make_card(2, %{colors: [:white], keywords: [:shadow, {:protection, "red"}]})
    black_shadow = make_card(3, %{controller_id: :b, colors: [:black], keywords: [:shadow]})
    red_shadow = make_card(4, %{controller_id: :b, colors: [:red], keywords: [:shadow]})
    normal_blocker = make_card(5, %{controller_id: :b, colors: [:white], keywords: []})

    v = %{base_view() | battlefield: [monk, priest, black_shadow, red_shadow, normal_blocker]}
    st = State.build(v, [], CardStore.new([]))
    req = %{state: st, kind: :priority, source: nil, assigned: %{}, actions: [:pass_priority]}
    {nodes, _, _} = Graph.encode(req)

    assert nodes[{:object, 1}] != nodes[{:object, 2}]
    assert {{:keyword, {:protection, :black}}, 1.0} in nodes[{:object, 1}]
    assert {{:keyword, {:protection, :red}}, 1.0} in nodes[{:object, 2}]

    # Blocking legality: shadow + protection
    refute Native.possible_block?(normal_blocker, monk, [])
    refute Native.possible_block?(black_shadow, monk, [])
    assert Native.possible_block?(red_shadow, monk, [])
    refute Native.possible_block?(red_shadow, priest, [])
    assert Native.possible_block?(black_shadow, priest, [])

    # Multi-quality protection string ("red and from white")
    sword_attacker = make_card(6, %{keywords: [{:protection, "red and from white"}]})
    refute Native.possible_block?(normal_blocker, sword_attacker, [])
    refute Native.possible_block?(red_shadow, sword_attacker, [])

    # Landwalk (all 10 variants including nonbasic_landwalk & snow_forestwalk)
    swampwalker = make_card(7, %{keywords: [:swampwalk]})
    nonbasic_walker = make_card(8, %{keywords: [:nonbasic_landwalk]})
    snow_forest_walker = make_card(9, %{keywords: [:snow_forestwalk]})
    swamp = make_card(20, %{types: [:land], supertypes: [:basic], subtypes: ["Swamp"]})
    dual = make_card(21, %{types: [:land], supertypes: [], subtypes: ["Island", "Plains"]})

    snow_forest =
      make_card(22, %{types: [:land], supertypes: [:basic, :snow], subtypes: ["Forest"]})

    refute Native.possible_block?(normal_blocker, swampwalker, [swamp])
    assert Native.possible_block?(normal_blocker, swampwalker, [dual])
    refute Native.possible_block?(normal_blocker, nonbasic_walker, [dual])
    assert Native.possible_block?(normal_blocker, nonbasic_walker, [swamp])
    refute Native.possible_block?(normal_blocker, snow_forest_walker, [snow_forest])
  end

  test "menace sanitizer removes illegal lone blocks while preserving double blocks" do
    menace_atk = make_card(10, %{controller_id: :b, keywords: [:menace]})
    normal_atk = make_card(11, %{controller_id: :b, keywords: []})
    st = %{nodes: %{10 => menace_atk, 11 => normal_atk}}

    assert Native.sanitize_menace(%{1 => [10], 2 => [11]}, st) == %{2 => [11]}
    assert Native.sanitize_menace(%{1 => [10], 2 => [10]}, st) == %{1 => [10], 2 => [10]}
  end

  test "recursive IR walker preserves static mods, replacement effects, nested seq/move_zone, and scrubs card names" do
    anthem = %CardDefinition{
      oracle_id: "anth",
      name: "Glorious Anthem",
      layout: "normal",
      types: [:enchantment],
      abilities: [
        %{
          id: {:line, 1},
          kind: :static,
          filter: {:and, [:other, :permanent, {:type, :creature}, {:controller, :you}]},
          modifications: [layer7c: {:modify_pt, {1, 1}}],
          text: "Creatures you control get +1/+1."
        }
      ]
    }

    bounce_draw = %CardDefinition{
      oracle_id: "bd",
      name: "Repulse",
      layout: "normal",
      types: [:instant],
      abilities: [
        %{
          id: {:line, 1},
          kind: :spell,
          effect: {:seq, [{:move_zone, {:slot, :t1}, :hand}, {:draw_cards, :controller, 1}]},
          text: "Return target creature to its owner's hand. Draw a card."
        }
      ]
    }

    named_leak = %CardDefinition{
      oracle_id: "nl",
      name: "Secret Name Card",
      layout: "normal",
      types: [:sorcery],
      abilities: [
        %{
          id: {:line, 1},
          kind: :spell,
          filter: {:name, "Should Never Leak"},
          effect: {:modify_counters, :add, :self, "+1/+1", 2},
          text: "Put two +1/+1 counters on Secret Name Card."
        }
      ]
    }

    etb_mana_trigger = %CardDefinition{
      oracle_id: "em",
      name: "Priest of Urabrask",
      layout: "normal",
      types: [:creature],
      abilities: [
        %{
          id: {:line, 1},
          kind: :triggered,
          event: :enters_battlefield,
          effect: {:add_mana, %{R: 3}, 1}
        }
      ]
    }

    store = CardStore.new([anthem, bounce_draw, named_leak, etb_mana_trigger])

    v = %{
      base_view()
      | battlefield: [
          make_card(1, %{name: "Glorious Anthem", types: [:enchantment]}),
          make_card(2, %{name: "Repulse", types: [:instant]}),
          make_card(3, %{name: "Secret Name Card", types: [:sorcery]}),
          make_card(4, %{name: "Priest of Urabrask", types: [:creature]})
        ]
    }

    st = State.build(v, [], store)

    # Static anthem extracted
    anth_ir = IR.extract_card(st.nodes[1])
    assert :anthem_static in anth_ir.effects
    assert :pump_pt in anth_ir.effects

    # Nested :seq -> :bounce + :draw_cards extracted
    bd_ir = IR.extract_card(st.nodes[2])
    assert :bounce in bd_ir.effects
    assert :draw_cards in bd_ir.effects

    # Card name inside {:name, "..."} scrubbed, "+1/+1" counter preserved!
    refute inspect(st.nodes[3].printed) =~ "Should Never Leak"
    refute inspect(st.nodes[3].printed) =~ "Secret Name Card"
    nl_ir = IR.extract_card(st.nodes[3])
    assert :add_p1p1 in nl_ir.effects

    # ETB mana trigger MUST NOT count as repeatable untapped battlefield mana source
    assert st.players.a.mana_supply.untapped_sources == 0
    assert st.players.a.mana_supply[:R] == 0
  end

  test "public Sickness tracker avoids tap-out false positives and tracks mid-turn arrivals" do
    t0 = Sickness.new()
    # Turn 1: observe turn 1 with empty board
    v1 = %{base_view() | turn_number: 1, active_player_id: :a, battlefield: []}
    {_, t1} = Sickness.update(t0, v1, [])

    # Still Turn 1: creature 50 arrives mid-turn -> summoning sick!
    c50 = make_card(50, %{controller_id: :a})
    {v1b, t1b} = Sickness.update(t1, %{v1 | battlefield: [c50]}, [])
    assert hd(v1b.battlefield).summoning_sick? == true

    # Turn 2 (opponent): PREME's real filtered event schemas (:active_player_id, :to, :new_object_id, :create_token, :control_changed)
    c60 = make_card(60, %{controller_id: :b})
    c61 = make_card(61, %{controller_id: :b, token?: true})
    v2 = %{base_view() | turn_number: 2, active_player_id: :b, battlefield: [c50, c60, c61]}

    evs = [
      %{type: :turn_started, active_player_id: :b},
      %{type: :move_zone, new_object_id: 60, controller_id: :b, to: :battlefield},
      %{type: :create_token, controller_id: :b, cards: [%{object_id: 61}]}
    ]

    {v2b, t2} = Sickness.update(t1b, v2, evs)
    by_id = Map.new(v2b.battlefield, &{&1.object_id, &1})
    assert by_id[50].summoning_sick? == true
    assert by_id[60].summoning_sick? == true
    assert by_id[61].summoning_sick? == true

    # Turn 3 (player :a's new turn): c50 is awake, unseen c70 is not false-positived, c60/c61 still sick on :a's turn
    c70 = make_card(70, %{controller_id: :a})
    v3 = %{base_view() | turn_number: 3, active_player_id: :a, battlefield: [c50, c60, c61, c70]}
    {v3b, t3} = Sickness.update(t2, v3, [])
    by_id3 = Map.new(v3b.battlefield, &{&1.object_id, &1})
    assert by_id3[50].summoning_sick? == false
    assert by_id3[70].summoning_sick? == false
    assert by_id3[60].summoning_sick? == true
    assert by_id3[61].summoning_sick? == true

    # Skip directly to Turn 5 (:a's next turn, unobserved Turn 4): opponent c60/c61 MUST clear!
    v5 = %{base_view() | turn_number: 5, active_player_id: :a, battlefield: [c50, c60, c61, c70]}
    {v5b, t5} = Sickness.update(t3, v5, [])
    by_id5 = Map.new(v5b.battlefield, &{&1.object_id, &1})
    assert by_id5[60].summoning_sick? == false
    assert by_id5[61].summoning_sick? == false

    # Control change makes a permanent summoning sick again
    c60_stolen = %{c60 | controller_id: :a}
    v5_stolen = %{v5 | battlefield: [c50, c60_stolen, c61, c70]}

    {v5c, _} =
      Sickness.update(t5, v5_stolen, [
        %{type: :control_changed, card: %{object_id: 60}, from: :b, to: :a}
      ])

    by_id5c = Map.new(v5c.battlefield, &{&1.object_id, &1})
    assert by_id5c[60].summoning_sick? == true
  end

  test "IR handles 4-tuple mana ops, subtype/token/snow/not protection, and multi-face lookup" do
    # 4-tuple mana ops (used by conditional/restricted mana abilities in PREME)
    mana_card = %CardDefinition{
      oracle_id: "m4",
      name: "Cavern-like Land",
      layout: "normal",
      types: [:land],
      abilities: [
        %{id: {:line, 1}, kind: :mana, cost: [:tap], effect: {:add_mana, %{G: 1}, 1, %{}}},
        %{
          id: {:line, 2},
          kind: :mana,
          cost: [:tap],
          effect: {:add_mana_choice, [:W, :U], 1, %{}}
        }
      ]
    }

    # Multi-face card projected under back face name
    mdfc = %CardDefinition{
      oracle_id: "mdfc1",
      name: "Front Spell // Back Land",
      layout: "modal_dfc",
      types: [:instant],
      abilities: [%{id: {:line, 1}, kind: :spell, effect: {:draw_cards, :controller, 1}}],
      faces: [
        %{
          name: "Front Spell",
          abilities: [%{id: {:line, 1}, kind: :spell, effect: {:draw_cards, :controller, 1}}]
        },
        %{
          name: "Back Land",
          abilities: [
            %{id: {:line, 1}, kind: :mana, cost: [:tap], effect: {:add_mana, %{B: 1}, 1}}
          ]
        }
      ]
    }

    store = CardStore.new([mana_card, mdfc])

    v = %{
      base_view()
      | battlefield: [
          make_card(1, %{name: "Cavern-like Land", types: [:land], power: nil, toughness: nil}),
          make_card(2, %{name: "Back Land", types: [:land], power: nil, toughness: nil})
        ]
    }

    st = State.build(v, [], store)
    assert st.players.a.mana_supply[:G] == 1
    assert st.players.a.mana_supply[:W] == 1
    assert st.players.a.mana_supply[:U] == 1
    assert st.players.a.mana_supply[:B] == 1

    # Subtype, token, snow, and {:not, ...} protection predicates
    goblin = make_card(10, %{subtypes: ["Goblin"], colors: [:red]})
    elf_tok = make_card(11, %{subtypes: ["Elf"], colors: [:green], token?: true})
    snow_bear = make_card(12, %{supertypes: [:snow], colors: [:white]})

    assert IR.protected_from_blocker?([{:protection, "goblins"}], goblin)
    refute IR.protected_from_blocker?([{:protection, "goblins"}], elf_tok)
    assert IR.protected_from_blocker?([{:protection, "elves"}], elf_tok)
    assert IR.protected_from_blocker?([{:protection, "tokens"}], elf_tok)
    refute IR.protected_from_blocker?([{:protection, "tokens"}], goblin)
    assert IR.protected_from_blocker?([{:protection, "snow permanents"}], snow_bear)
    assert IR.protected_from_blocker?([{:protection, {:not, {:color, :red}}}], elf_tok)
    refute IR.protected_from_blocker?([{:protection, {:not, {:color, :red}}}], goblin)
  end

  test "Playout.step_horizon returns {:error, :cancelled} on unaffordable root spell and World preserves revealed opp hand" do
    land = %CardDefinition{
      oracle_id: "l",
      name: "Island",
      layout: "normal",
      supported?: true,
      types: [:land],
      supertypes: [:basic],
      subtypes: ["Island"]
    }

    expensive = %CardDefinition{
      oracle_id: "exp",
      name: "Expensive Giant",
      layout: "normal",
      supported?: true,
      types: [:creature],
      power: 5,
      toughness: 5,
      mana_value: 6,
      mana_cost: %{generic: 5, U: 1}
    }

    store = CardStore.new([land, expensive])
    deck = List.duplicate(expensive, 30) ++ List.duplicate(land, 30)
    decks = %{a: deck, b: deck}

    {:awaiting_input, pid, prompt, g, _} =
      Preme.Engine.new_game(%{turn_order: [:a, :b], decks: decks, seed: 7})

    {:ok, g} = Playout.step(g, pid, {:respond, prompt.id, :a}, store)
    {:ok, g} = Playout.step(g, :a, {:respond, g.pending_prompt.id, :keep}, store)
    {:ok, g} = Playout.step(g, :b, {:respond, g.pending_prompt.id, :keep}, store)

    # World.sample preserves opponent hand cards pinned by a Duress-style :choose_objects prompt
    opp_hand = g.zones[{:hand, :b}]
    [revealed_oid | _] = opp_hand

    fake_prompt = %Preme.Prompt{
      id: 999,
      kind: :choose_objects,
      player_id: :a,
      message: "Choose a card",
      continuation: {Preme.Effects.LibraryActions, :handle_reveal_discard_choice, %{}},
      options: %{revealed_hand: [revealed_oid], candidates: [revealed_oid]}
    }

    g_prompt = %{g | pending_prompt: fake_prompt}

    for s <- 1..5 do
      assert {:ok, sampled} = World.sample_safe(g_prompt, :a, s)
      assert revealed_oid in sampled.zones[{:hand, :b}]
    end

    # Sampling when the OTHER seat owns a non-combat prompt returns {:error, :other_player_choice}
    assert {:error, :other_player_choice} = World.sample_safe(g_prompt, :b, 1)

    # Advance to player :a main phase with 0 lands on battlefield; force casting an unaffordable spell
    g_main =
      Enum.reduce_while(1..40, g, fn _, st ->
        cond do
          st.pending_prompt == nil and st.phase == :precombat_main and st.priority_player_id == :a ->
            {:halt, st}

          st.pending_prompt != nil ->
            p = st.pending_prompt
            ans = if p.kind == :opening_hand, do: [], else: :keep
            {:ok, next} = Playout.step(st, p.player_id, {:respond, p.id, ans}, store)
            {:cont, next}

          true ->
            {:ok, next} = Playout.step(st, st.priority_player_id, :pass_priority, store)
            {:cont, next}
        end
      end)

    exp_in_hand =
      Enum.find(g_main.zones[{:hand, :a}], fn oid ->
        g_main.objects[oid].definition_id == "exp"
      end)

    assert is_integer(exp_in_hand)

    # Engine accepts entering cast -> pay_mana -> cannot pay -> cancels!
    # step_horizon MUST report {:error, :cancelled}, NOT {:leaf, pre_cast_world}!
    assert Playout.step_horizon(
             g_main,
             :a,
             {:cast_spell, exp_in_hand, %{using: :normal}},
             store,
             horizon: 6
           ) == {:error, :cancelled}
  end

  test "expanded Choices and Roles handle modes, multi-target, scry 2, choose_x, and choose_color cleanly" do
    # choose_modes (single & multi)
    assert Choices.choices(%{
             kind: :choose_modes,
             options: %{legal_modes: [1, 2, 3], min: 1, max: 1}
           }) == [[1], [2], [3]]

    assert Choices.choices(%{
             kind: :choose_modes,
             options: %{legal_modes: [1, 2, 3], min: 2, max: 2}
           }) == {:sequence, [1, 2, 3], 2, 2}

    assert Roles.resolve(%{kind: :choose_modes, source: 10}, [2]) == {:mode, 10, nil}

    # choose_additional_cost / choose_cast_plan NEVER map 0/1 to {:object, 0/1}
    assert Roles.resolve(%{kind: :choose_additional_cost, source: 10}, 0) ==
             {:choose_additional_cost, 10, nil}

    assert Roles.resolve(%{kind: :choose_cast_plan, source: 10}, 1) ==
             {:choose_cast_plan, 10, nil}

    assert Roles.resolve(%{kind: :choose_x, source: 10}, 5) == {:choose_x, 10, nil}

    assert Roles.resolve(%{kind: :declare_attackers, source: 10}, {:player, :b}) ==
             {:attack, 10, {:player, :b}}

    # choose_color
    assert Choices.choices(%{kind: :choose_color, options: %{object_id: 10}}) == [
             :white,
             :blue,
             :black,
             :red,
             :green
           ]

    # multi-card scry returns {:scry_seq, ...} and executes cleanly through Native.answer_prompt
    c1 = make_card(31, %{mana_value: 1})
    c2 = make_card(32, %{mana_value: 5})
    prompt = %{id: 9, kind: :scry, options: %{cards: [c1, c2]}}
    assert Choices.choices(prompt) == {:scry_seq, [31, 32], :bottom}
    v = %{base_view() | pending_prompt: prompt}

    {Native, ctx} =
      Native.seat(fn r ->
        # Keep 31 on top, bury 32
        Enum.map(r.actions, fn
          {:top, 31} -> 2.0
          {:bury, 32} -> 2.0
          _ -> -1.0
        end)
      end)

    ctx = Map.put(ctx, :card_store, CardStore.new([]))
    assert {%{top: [31], bottom: [32]}, _} = Native.answer_prompt(v, prompt, [], ctx)
  end

  test "Record on_cancel: :drop_cancelled unwinds multi-step cancelled casts and attaches value targets" do
    land = %CardDefinition{
      oracle_id: "l",
      name: "Island",
      layout: "normal",
      supported?: true,
      types: [:land],
      supertypes: [:basic],
      subtypes: ["Island"]
    }

    creature = %CardDefinition{
      oracle_id: "c",
      name: "Bear",
      layout: "normal",
      supported?: true,
      types: [:creature],
      power: 2,
      toughness: 2,
      mana_value: 1,
      mana_cost: %{generic: 1}
    }

    store = CardStore.new([land, creature])
    deck = List.duplicate(land, 24) ++ List.duplicate(creature, 36)
    decks = %{a: deck, b: deck}

    {:ok, rec} =
      Native.record(store, decks, %{a: :teacher, b: :teacher},
        seed: 44,
        max_turns: 60,
        on_cancel: :drop_cancelled
      )

    assert length(rec.rows) > 0
    assert is_binary(rec.card_store_digest) and byte_size(rec.card_store_digest) == 64
    assert is_list(rec.game.attempts) and match?([%{} | _], rec.game.attempts)
    assert Enum.all?(rec.rows, &(&1.value_target in [0.0, 0.5, 1.0]))
    assert Enum.all?(rec.rows, &(is_integer(&1.step_subcount) and &1.step_subcount >= 1))
  end

  test "Projection.Facts structured keyword_spec and repeatable_mana_colors populate IR directly" do
    c =
      make_card(1, %{
        types: [:land],
        subtypes: ["Forest"],
        power: nil,
        toughness: nil,
        repeatable_mana_colors: [:R],
        keyword_spec: [
          %{kind: :protection, predicate: %{op: :color, args: [:blue]}},
          %{kind: :ward, costs: [%{op: :mana, args: [%{generic: 2}]}]}
        ]
      })

    st = State.build(%{base_view() | battlefield: [c]}, [], CardStore.new([]))
    ir = IR.extract_card(st.nodes[1])

    # Blood Moon override: live repeatable_mana_colors [:R] overrides printed Forest :G
    assert MapSet.member?(ir.repeatable_mana_colors, :R)
    refute MapSet.member?(ir.repeatable_mana_colors, :G)
    assert MapSet.member?(ir.keywords, {:protection, :blue})
    assert MapSet.member?(ir.keywords, :ward)
  end

  test "Playout.step_horizon returns quiescent leaf or terminal with pluggable policy" do
    land = %CardDefinition{
      oracle_id: "l",
      name: "Island",
      layout: "normal",
      supported?: true,
      types: [:land],
      supertypes: [:basic],
      subtypes: ["Island"]
    }

    creature = %CardDefinition{
      oracle_id: "c",
      name: "Bear",
      layout: "normal",
      supported?: true,
      types: [:creature],
      power: 2,
      toughness: 2,
      mana_value: 1,
      mana_cost: %{generic: 1}
    }

    store = CardStore.new([land, creature])
    deck = List.duplicate(land, 24) ++ List.duplicate(creature, 36)
    decks = %{a: deck, b: deck}

    {:awaiting_input, pid, prompt, g, _} =
      Preme.Engine.new_game(%{turn_order: [:a, :b], decks: decks, seed: 6})

    {:ok, g} = Playout.step(g, pid, {:respond, prompt.id, :a}, store)
    world = World.sample(g, :a, 123)

    res =
      Playout.step_horizon(world, :a, {:respond, world.pending_prompt.id, :keep}, store,
        horizon: 10
      )

    assert match?({:leaf, %Preme.GameState{}}, res) or match?({:terminal, _}, res)
  end

  test "Playout.step_horizon returns {:error, {:crashed, _}} instead of {:leaf, _} on engine crash" do
    land = %CardDefinition{
      oracle_id: "pl-l",
      name: "Island",
      layout: "normal",
      supported?: true,
      types: [:land],
      supertypes: [:basic],
      subtypes: ["Island"]
    }

    bad_static = %CardDefinition{
      oracle_id: "pl-s",
      name: "Broken Relic",
      layout: "normal",
      supported?: true,
      types: [:creature],
      power: 2,
      toughness: 2,
      mana_value: 1,
      mana_cost: %{generic: 1},
      abilities: [%{id: {:line, 1}, line: 1, kind: :static, text: "x", effect: :bad}]
    }

    store = CardStore.new([land, bad_static])
    deck = List.duplicate(land, 24) ++ List.duplicate(bad_static, 36)
    decks = %{a: deck, b: deck}

    {:awaiting_input, pid, prompt, g, _} =
      Preme.Engine.new_game(%{turn_order: [:a, :b], decks: decks, seed: 6})

    {:ok, g} = Playout.step(g, pid, {:respond, prompt.id, :a}, store)

    # Advance to player :a's precombat main phase, play a land, then cast Broken Relic via step_horizon
    g_main =
      Enum.reduce_while(1..40, g, fn _, st ->
        cond do
          st.pending_prompt == nil and st.phase == :precombat_main and st.priority_player_id == :a ->
            {:halt, st}

          st.pending_prompt != nil ->
            p = st.pending_prompt
            ans = if p.kind == :opening_hand, do: [], else: :keep
            {:ok, next} = Playout.step(st, p.player_id, {:respond, p.id, ans}, store)
            {:cont, next}

          true ->
            {:ok, next} = Playout.step(st, st.priority_player_id, :pass_priority, store)
            {:cont, next}
        end
      end)

    land_oid = Enum.find(g_main.zones[{:hand, :a}], &(g_main.objects[&1].definition_id == "pl-l"))
    bad_oid = Enum.find(g_main.zones[{:hand, :a}], &(g_main.objects[&1].definition_id == "pl-s"))
    assert is_integer(land_oid) and is_integer(bad_oid)
    {:ok, g_mana} = Playout.step(g_main, :a, {:play_land, land_oid}, store)

    res =
      Playout.step_horizon(g_mana, :a, {:cast_spell, bad_oid, %{using: :normal}}, store,
        horizon: 10
      )

    assert {:error, {:crashed, _reason}} = res
  end
end

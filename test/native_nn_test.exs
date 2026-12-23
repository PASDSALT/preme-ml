defmodule PremeMl.NativeNNTest do
  use ExUnit.Case, async: false
  alias Preme.{CardDefinition, CardStore}
  alias PremeMl.Native
  alias PremeMl.Native.State
  alias PremeMl.NativeNN.{Runtime, Tensorizer, Trainer}

  @tag timeout: 180_000
  test "policy and value model initialization respects the supplied seed" do
    for init <- [&Trainer.init_bundle/1, &Trainer.init_value_bundle/1] do
      params = init.(preset: :tiny, seed: 31).params
      assert params == init.(preset: :tiny, seed: 31).params
      refute params == init.(preset: :tiny, seed: 32).params
    end
  end

  defp card_node(overrides) do
    Map.merge(
      %{
        zone: :battlefield,
        controller_id: :a,
        owner_id: :a,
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
        summoning_sick?: false,
        face_down?: false,
        token?: false,
        counters: %{},
        abilities: [],
        printed: [],
        stack: %{}
      },
      overrides
    )
  end

  defp player_state(overrides \\ %{}) do
    Map.merge(
      %{
        life: 20,
        hand_size: 4,
        library_size: 40,
        mana_pool: %{},
        counters: %{},
        mana_supply: %{
          total_lands: 3,
          untapped_lands: 3,
          untapped_sources: 3,
          W: 1,
          U: 1,
          B: 0,
          R: 1,
          G: 0,
          C: 0,
          any: 0
        }
      },
      overrides
    )
  end

  defp edge_example(offset) do
    [a, b, c] = Enum.map(1..3, &(&1 + offset))
    p = player_state()

    state = %{
      version: 2,
      viewer: :a,
      players: %{a: p, b: p},
      active: :a,
      priority: :a,
      phase: :combat,
      step: :declare_blockers,
      turn: 5,
      combat: %{},
      blocked: [],
      prompt: %{},
      events: [],
      nodes: %{
        a => card_node(%{controller_id: :b, owner_id: :b, power: 1, toughness: 1}),
        b => card_node(%{controller_id: :b, owner_id: :b, power: 1, toughness: 1}),
        c => card_node(%{controller_id: :a, owner_id: :a, power: 5, toughness: 5})
      },
      edges: [{c, :blocks, {:object, b}}]
    }

    req = %{
      state: state,
      source: c,
      kind: :choose_targets,
      assigned: %{},
      actions: [[{:object, a}], [{:object, b}]]
    }

    %{
      request: req,
      selected: 1,
      answer: [{:object, b}],
      probabilities: [0.0, 1.0],
      value_target: 1.0,
      step_subcount: 1
    }
  end

  defp non_edge_attack_example(opp_power, should_attack?) do
    p = player_state()

    state = %{
      version: 2,
      viewer: :a,
      players: %{a: p, b: p},
      active: :a,
      priority: :a,
      phase: :combat,
      step: :declare_attackers,
      turn: 4,
      combat: %{},
      blocked: [],
      prompt: %{},
      events: [],
      nodes: %{
        10 => card_node(%{controller_id: :a, owner_id: :a, power: 2, toughness: 2}),
        20 =>
          card_node(%{controller_id: :b, owner_id: :b, power: opp_power, toughness: opp_power})
      },
      edges: []
    }

    req = %{
      state: state,
      source: 10,
      kind: :declare_attackers,
      assigned: %{},
      actions: [nil, {:player, :b}]
    }

    sel = if should_attack?, do: 1, else: 0
    probs = if should_attack?, do: [0.0, 1.0], else: [1.0, 0.0]

    %{
      request: req,
      selected: sel,
      answer: Enum.at(req.actions, sel),
      probabilities: probs,
      value_target: if(should_attack?, do: 1.0, else: 0.0),
      step_subcount: 1
    }
  end

  test "Tensorizer dimensions, hidden-info invariance, object-ID invariance, and action equivariance" do
    p_view = %{
      life: 20,
      counters: %{},
      mana_pool: %{},
      graveyard: [],
      library: %{count: 45},
      hand: []
    }

    make_raw = fn id, name ->
      %{
        object_id: id,
        controller_id: :a,
        owner_id: :a,
        name: name,
        types: [:creature],
        power: 3,
        toughness: 2,
        mana_value: 2,
        mana_cost: %{W: 1, generic: 1},
        keywords: [:flying],
        abilities: [%{kind: :activated, text: "prose ignored"}]
      }
    end

    v1 = %{
      viewer_id: :a,
      active_player_id: :a,
      priority_player_id: :a,
      phase: :precombat_main,
      step: :main,
      turn_number: 3,
      combat: nil,
      stack: [],
      players: %{a: %{p_view | hand: [make_raw.(1, "Alpha")]}, b: %{p_view | hand: %{count: 3}}},
      battlefield: [make_raw.(2, "Beta")],
      pending_prompt: nil
    }

    # Alter opponent hidden hand, library, and card display names/prose
    v2 =
      v1
      |> put_in([:players, :b, :hand], [
        make_raw.(91, "Hidden1"),
        make_raw.(92, "Hidden2"),
        make_raw.(93, "Hidden3")
      ])
      |> put_in([:players, :b, :library], %{count: 45, cards: [make_raw.(99, "SecretTop")]})
      |> Map.update!(:battlefield, fn [c] ->
        [%{c | name: "ChangedName", abilities: [%{kind: :activated, text: "other prose"}]}]
      end)

    store = CardStore.new([])

    req1 = %{
      state: State.build(v1, [], store),
      kind: :priority,
      source: nil,
      assigned: %{},
      actions: [:pass_priority, {:cast_spell, 1, %{using: :normal}}]
    }

    req2 = %{
      state: State.build(v2, [], store),
      kind: :priority,
      source: nil,
      assigned: %{},
      actions: [:pass_priority, {:cast_spell, 1, %{using: :normal}}]
    }

    e1 = Tensorizer.encode_request(req1)
    e2 = Tensorizer.encode_request(req2)

    assert length(e1.global_x) == Tensorizer.global_dim()
    assert length(hd(e1.node_x)) == Tensorizer.node_dim()
    assert length(hd(e1.act_x)) == Tensorizer.act_dim()
    assert Map.drop(e1, [:slot_map]) == Map.drop(e2, [:slot_map])

    # Runtime object-ID permutation invariance & action-order equivariance & Value-only consistency
    bundle = Trainer.init_bundle(preset: :tiny, seed: 7)
    rt = Runtime.compile(bundle)

    r_a = edge_example(0).request
    r_b = edge_example(500).request
    {logits_a, val_a} = Runtime.predict_policy_and_value(rt, r_a)
    {logits_b, val_b} = Runtime.predict_policy_and_value(rt, r_b)
    val_only = Runtime.predict_value(rt, r_a.state, kind: r_a.kind)

    assert_in_delta Enum.at(logits_a, 0), Enum.at(logits_b, 0), 1.0e-5
    assert_in_delta Enum.at(logits_a, 1), Enum.at(logits_b, 1), 1.0e-5
    assert_in_delta val_a, val_b, 1.0e-5
    assert_in_delta val_a, val_only, 1.0e-5

    # Reversing actions reverses logits identically
    logits_rev = Runtime.predict_logits(rt, %{r_a | actions: Enum.reverse(r_a.actions)})
    assert_in_delta Enum.at(logits_rev, 0), Enum.at(logits_a, 1), 1.0e-5
    assert_in_delta Enum.at(logits_rev, 1), Enum.at(logits_a, 0), 1.0e-5
  end

  test "empty zones produce finite outputs and >64 actions chunk cleanly without crashing" do
    bundle = Trainer.init_bundle(preset: :tiny, seed: 11)
    rt = Runtime.compile(bundle)

    p = player_state(%{hand_size: 0})

    empty_state = %{
      version: 2,
      viewer: :a,
      players: %{a: p, b: p},
      active: :a,
      priority: :a,
      phase: :beginning,
      step: :upkeep,
      turn: 1,
      combat: %{},
      blocked: [],
      prompt: %{},
      events: [],
      nodes: %{},
      edges: []
    }

    big_req = %{
      state: empty_state,
      source: nil,
      kind: :choose_x,
      assigned: %{},
      actions: Enum.to_list(0..99)
    }

    {logits, val} = Runtime.predict_policy_and_value(rt, big_req)
    assert length(logits) == 100
    assert Enum.all?(logits, &(is_float(&1) and abs(&1) < 1.0e6))
    assert val > 0.0 and val < 1.0
  end

  test "Graph-Transformer learns BOTH explicit-edge target distinction AND non-edge attacker/blocker interaction" do
    # 1. Explicit edge task + 2. Non-edge self-attention task (attack into 1/1, hold against 4/4)
    rows =
      List.duplicate(edge_example(0), 16) ++
        List.duplicate(non_edge_attack_example(1, true), 16) ++
        List.duplicate(non_edge_attack_example(4, false), 16)

    bundle =
      Trainer.train(rows, rows,
        preset: :tiny,
        epochs: 35,
        batch_size: 8,
        lr: 3.0e-3,
        seed: 23
      )

    rt = Runtime.compile(bundle)

    # Edge-based targeting generalizes to fresh object IDs
    [l_unblocked, l_blocked] = Runtime.predict_logits(rt, edge_example(777).request)
    assert l_blocked > l_unblocked

    # Non-edge self-attention: attack into 1/1, hold back against 4/4
    [hold_small, atk_small] = Runtime.predict_logits(rt, non_edge_attack_example(1, true).request)
    [hold_big, atk_big] = Runtime.predict_logits(rt, non_edge_attack_example(4, false).request)
    assert atk_small > hold_small
    assert hold_big > atk_big

    # Value head distinguishes winning (opp 1/1) vs losing (opp 4/4)
    v_win = Runtime.predict_value(rt, non_edge_attack_example(1, true).request.state)
    v_lose = Runtime.predict_value(rt, non_edge_attack_example(4, false).request.state)
    assert v_win > v_lose

    # Save / reload round-trip preserves exact predictions
    tmp = Path.join(System.tmp_dir!(), "native_nn_test_#{System.unique_integer([:positive])}.etf")
    on_exit(fn -> File.rm(tmp) end)
    :ok = Trainer.save!(bundle, tmp)
    reloaded = Trainer.load!(tmp) |> Runtime.compile()

    assert_in_delta Runtime.predict_value(
                      reloaded,
                      non_edge_attack_example(1, true).request.state
                    ),
                    v_win,
                    1.0e-5
  end

  test "compiled NativeNN Runtime plays a complete game through Native.play" do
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
      power: 3,
      toughness: 2,
      mana_value: 1,
      mana_cost: %{generic: 1}
    }

    store = CardStore.new([land, creature])
    deck = List.duplicate(land, 24) ++ List.duplicate(creature, 36)
    decks = %{a: deck, b: deck}

    rt = Trainer.init_bundle(preset: :tiny, seed: 31) |> Runtime.compile()

    game =
      Native.play(store, decks, %{a: Runtime.seat(rt), b: Native.seat(:teacher)},
        seed: 88,
        max_turns: 40,
        check_invariants?: false
      )

    assert game.status == :finished
    assert game.findings == []
    assert game.audit_flags == []
    assert game.prompt_retries == 0
  end

  test "Tensorizer handles passed lists, PREME events, color/pile prompts, and full card-vec tie-breaking" do
    p = player_state()

    # Two cards with identical MV/P/T/types/colors, differing ONLY in +1/+1 counters -> still ID-invariant!
    c_plain = card_node(%{power: 2, toughness: 2, counters: %{}})
    c_buffed = card_node(%{power: 2, toughness: 2, counters: %{"+1/+1" => 2}})

    make_state = fn id1, id2, passed ->
      %{
        version: 2,
        viewer: :a,
        players: %{a: p, b: p},
        active: :a,
        priority: :a,
        passed: passed,
        phase: :precombat_main,
        step: :main,
        turn: 3,
        combat: %{},
        blocked: [],
        prompt: %{},
        events: [
          %{type: :life_change, player_id: :a, delta: -2},
          %{type: :destroy_permanent, object_id: id1}
        ],
        nodes: %{id1 => c_plain, id2 => c_buffed},
        edges: []
      }
    end

    e_a = Tensorizer.encode_state(make_state.(10, 20, [:a]))
    e_b = Tensorizer.encode_state(make_state.(999, 1, [:a]))
    assert Map.drop(e_a, [:slot_map]) == Map.drop(e_b, [:slot_map])

    e_unpassed = Tensorizer.encode_state(make_state.(10, 20, []))
    assert e_a.global_x != e_unpassed.global_x

    # Distinct :choose_color and :choose_pile encodings
    req_color = %{
      state: make_state.(10, 20, []),
      kind: :choose_color,
      source: 10,
      assigned: %{},
      actions: [:white, :blue, :black, :red, :green]
    }

    enc_c = Tensorizer.encode_request(req_color)
    color_vecs = Enum.take(enc_c.act_x, 5)
    assert length(Enum.uniq(color_vecs)) == 5

    req_pile = %{
      state: make_state.(10, 20, []),
      kind: :choose_pile,
      source: 10,
      assigned: %{},
      actions: [:face_up, :face_down]
    }

    enc_p = Tensorizer.encode_request(req_pile)
    [v_up, v_down] = Enum.take(enc_p.act_x, 2)
    assert v_up != v_down
  end

  test "Runtime varies exploration noise per decision, guards empty actions, and Trainer preserves value_temp" do
    bundle = Trainer.init_bundle(preset: :tiny, seed: 41) |> Map.put(:value_temp, 2.5)
    rt = Runtime.compile(bundle)

    # Empty actions guarded cleanly
    req0 = %{edge_example(0).request | actions: []}
    assert {[], v} = Runtime.predict_policy_and_value(rt, req0)
    assert v > 0.0 and v < 1.0

    # Exploration noise with fixed rng_key varies across different turns
    sc = Runtime.scorer(rt, dirichlet_eps: 0.5, explore_max_turn: 10, rng_key: 12345)
    r_t2 = edge_example(0).request |> put_in([:state, :turn], 2)
    r_t3 = edge_example(0).request |> put_in([:state, :turn], 3)
    assert sc.(r_t2) != sc.(r_t3)
    # Deterministic on identical request
    assert sc.(r_t2) == sc.(r_t2)

    # Trainer raises on empty valid rows
    assert_raise ArgumentError, fn ->
      Trainer.train([%{request: req0, probabilities: [], selected: 0}], [], preset: :tiny)
    end

    # Trainer preserves bundle0.value_temp when val_rows == []
    updated =
      Trainer.train(List.duplicate(edge_example(0), 4), [],
        init_bundle: bundle,
        epochs: 1,
        batch_size: 4
      )

    assert updated.value_temp == 2.5
  end
end

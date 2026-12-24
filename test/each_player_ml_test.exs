defmodule PremeMl.EachPlayerMlTest do
  @moduledoc """
  D6 P6-contract tests for `PremeMl`:

    * `RowVerifier.verify_state!/4` and `expected_source/3` across 3-player `EachPlayer`
      fixtures (public, private, mixed public/private `Unless`, automatic `auto?: true`
      answers, earlier player departure `:concede`, and `KeepPerType` without `previous_choices`)
    * `RowVerifier` refusal when `state.prompt.earlier_choices` is reordered, dropped,
      altered, or injected with hidden data
    * `EventPipeline` replacement prompts (`entering_battlefield` visibility + source IDs
      when entering from hand or from hidden library/exile)
    * Redacted vs authorized foretold face-down exiled cards in `RowVerifier`
    * `Tensorizer` invariance under unrelated hidden-card swaps
    * End-to-end 2-seat `Recorder` + `RowCheck.check_fixture_batch!` + `RowCheck.load_fixture!`
      with multi-player `{:may, :each_player, {:mill, :controller, 1}}` and fault refusal
  """

  use ExUnit.Case, async: true

  alias Preme.{CardDefinition, CardStore, Engine, ManaCost, Projection}
  alias Preme.Deck.Pool
  alias Preme.Effects.VM
  alias PremeAgents.Decks.Deck
  alias PremeMl.{RecordingGate, RowCheck, RowVerifier}
  alias PremeMl.Native.State
  alias PremeMl.NativeNN.Tensorizer

  defp card(name, types, opts \\ []) do
    %CardDefinition{
      oracle_id: "d6-ml-#{name}",
      name: name,
      layout: "normal",
      types: types,
      supertypes: Keyword.get(opts, :supertypes, []),
      subtypes: Keyword.get(opts, :subtypes, []),
      mana_cost: Keyword.get(opts, :mana_cost, %{}),
      mana_value: Keyword.get(opts, :mv, 0),
      power: if(:creature in types, do: 2, else: nil),
      toughness: if(:creature in types, do: 2, else: nil),
      supported?: true,
      abilities: Keyword.get(opts, :abilities, [])
    }
  end

  defp store_from_state(state) do
    state.objects
    |> Map.values()
    |> Enum.map(& &1.base)
    |> Enum.uniq_by(& &1.oracle_id)
    |> CardStore.new()
  end

  defp three_player_state(opts \\ []) do
    swap_tag = Keyword.get(opts, :swap_tag, "")
    keep_hand_for = Keyword.get(opts, :keep_hand_for)
    c1 = card("BearA", [:creature])
    art = card("Relic", [:artifact])
    land = card("Plains", [:land], subtypes: ["Plains"])
    deep = card("DeepRelic#{swap_tag}", [:artifact])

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
        graveyard: [%{card_def: c1}],
        library: [
          %{card_def: card("#{tag}SecretLibA", [:creature])},
          %{card_def: deep}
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

    {state, store_from_state(state)}
  end

  defp start_op(state, op) do
    src =
      Enum.find(state.zones.battlefield, fn oid ->
        o = state.objects[oid]
        o.controller_id == :alice and o.base.name == "AliceBearA"
      end)

    {src, VM.run(state, op, %{controller_id: :alice, source_object_id: src})}
  end

  test "RowVerifier verifies 3-player EachPlayer states, mixed Unless, auto answers, and departure, and rejects corrupted earlier_choices" do
    {s0, store} = three_player_state()

    # 1. Public multi-player May across 3 seats + departure (:concede)
    {src, {:awaiting_input, :alice, p_a, s_a, _}} =
      start_op(s0, {:may, :each_player, {:mill, :controller, 1}})

    st_a = State.build(Projection.for_player(s_a, :alice), [], store)
    assert :ok = RowVerifier.verify_state!(st_a, s_a, :alice, store)
    assert RowVerifier.expected_source(:confirm_may, s_a, :alice) == src
    assert st_a.prompt.earlier_choices == []

    {:awaiting_input, :bob, p_b, s_b, _} =
      Engine.handle_action(s_a, :alice, {:respond, p_a.id, true})

    st_b = State.build(Projection.for_player(s_b, :bob), [], store)
    assert :ok = RowVerifier.verify_state!(st_b, s_b, :bob, store)
    assert st_b.prompt.earlier_choices == [%{player_id: :alice, choice: true}]

    {:awaiting_input, :carol, _p_c, s_c, _} =
      Engine.handle_action(s_b, :bob, {:respond, p_b.id, false})

    st_c = State.build(Projection.for_player(s_c, :carol), [], store)
    assert :ok = RowVerifier.verify_state!(st_c, s_c, :carol, store)

    assert st_c.prompt.earlier_choices == [
             %{player_id: :alice, choice: true},
             %{player_id: :bob, choice: false}
           ]

    # Corrupting earlier_choices order, values, or dropping an entry MUST fail RowVerifier!
    for bad_ec <- [
          Enum.reverse(st_c.prompt.earlier_choices),
          [%{player_id: :alice, choice: false}, %{player_id: :bob, choice: false}],
          [],
          st_c.prompt.earlier_choices ++ [%{player_id: :carol, choice: true}]
        ] do
      assert_raise RuntimeError, ~r/wrong prompt/, fn ->
        RowVerifier.verify_state!(put_in(st_c.prompt.earlier_choices, bad_ec), s_c, :carol, store)
      end
    end

    # Earlier player departure removes their answer from earlier_choices
    {:awaiting_input, :bob, _p_b2, s_b2, _} = Engine.handle_action(s_b, :alice, :concede)
    st_b2 = State.build(Projection.for_player(s_b2, :bob), [], store)
    assert :ok = RowVerifier.verify_state!(st_b2, s_b2, :bob, store)
    assert st_b2.prompt.earlier_choices == []

    # 2. Mixed public/private Unless: public sacrifice visible, private discard omitted
    unless_op =
      {:unless_player_acts, :each_player, %{option: :lose_life, kind: :lose_life, amount: 3},
       [
         %{option: :sacrifice, kind: :sacrifice, filter: {:type, :creature}, count: 1},
         %{option: :discard, kind: :discard, filter: {:type, :creature}, count: 1}
       ]}

    {_, {:awaiting_input, :alice, ua1, sua1, _}} = start_op(s0, unless_op)

    {:awaiting_input, :alice, ua2, sua2, _} =
      Engine.handle_action(sua1, :alice, {:respond, ua1.id, :sacrifice})

    sac_id = hd(ua2.options.candidates)

    {:awaiting_input, :bob, ub1, sub1, _} =
      Engine.handle_action(sua2, :alice, {:respond, ua2.id, [sac_id]})

    {:awaiting_input, :bob, ub2, sub2, _} =
      Engine.handle_action(sub1, :bob, {:respond, ub1.id, :discard})

    disc_id = hd(ub2.options.hand)

    {:awaiting_input, :carol, _uc1, suc1, _} =
      Engine.handle_action(sub2, :bob, {:respond, ub2.id, [disc_id]})

    st_uc = State.build(Projection.for_player(suc1, :carol), [], store)
    assert :ok = RowVerifier.verify_state!(st_uc, suc1, :carol, store)

    assert st_uc.prompt.earlier_choices == [
             %{player_id: :alice, choice: %{option: :sacrifice, objects: [sac_id]}}
           ]

    # Injecting Bob's hidden discard into Carol's earlier_choices MUST fail RowVerifier!
    leaked =
      put_in(
        st_uc.prompt.earlier_choices,
        st_uc.prompt.earlier_choices ++ [%{player_id: :bob, choice: {:discard, [disc_id]}}]
      )

    assert_raise RuntimeError, ~r/wrong prompt/, fn ->
      RowVerifier.verify_state!(leaked, suc1, :carol, store)
    end

    # 3. Automatic (auto?: true) answer omitted + KeepPerType has no previous_choices
    art = card("Relic", [:artifact])
    bear_a = card("BearA", [:creature])
    bear_b = card("BearB", [:creature])
    land = card("Plains", [:land], subtypes: ["Plains"])

    {:ok, s_auto, _} =
      Engine.from_setup(%{
        turn_order: [:alice, :bob, :carol],
        active_player_id: :alice,
        step: :precombat_main,
        seed: 7,
        players: %{
          alice: %{battlefield: [%{card_def: art}]},
          bob: %{battlefield: [%{card_def: bear_a}, %{card_def: bear_b}, %{card_def: land}]},
          carol: %{battlefield: [%{card_def: bear_a}, %{card_def: land}]}
        }
      })

    {:awaiting_input, :bob, _pk, sk, _} =
      VM.run(s_auto, {:choose_keep_per_type_and_sacrifice, :each_player, [:creature, :land]}, %{
        controller_id: :alice
      })

    store_auto = store_from_state(s_auto)
    view_k = Projection.for_player(sk, :bob)
    refute Map.has_key?(view_k.pending_prompt.options, :previous_choices)
    st_k = State.build(view_k, [], store_auto)
    assert :ok = RowVerifier.verify_state!(st_k, sk, :bob, store_auto)
    assert st_k.prompt.earlier_choices == []
  end

  test "RowVerifier verifies EventPipeline entering_battlefield visibility and source from hand and from library/exile" do
    shock_ab = %{
      id: {:line, 1},
      line: 1,
      kind: :replacement,
      event: :enters_battlefield,
      applies_to: :self,
      replace_with: {:optional, {:pay_life, 2}, [], [:tapped]}
    }

    shock_land = card("Shock Meadow", [:land], subtypes: ["Plains"], abilities: [shock_ab])

    # Case 1: Shockland played from hand -> zone :hand for owner, source == land oid
    {:ok, s_hand, _} =
      Engine.from_setup(%{
        turn_order: [:a, :b],
        active_player_id: :a,
        step: :precombat_main,
        seed: 1,
        players: %{a: %{hand: [%{card_def: shock_land}]}, b: %{}}
      })

    land_id = hd(s_hand.zones[{:hand, :a}])

    {:awaiting_input, :a, _p, s_repl_hand, _} =
      Engine.handle_action(s_hand, :a, {:play_land, land_id})

    store1 = store_from_state(s_repl_hand)
    view1 = Projection.for_player(s_repl_hand, :a)
    st1 = State.build(view1, [], store1)
    assert st1.nodes[land_id].zone == :hand
    assert :ok = RowVerifier.verify_state!(st1, s_repl_hand, :a, store1)
    assert RowVerifier.expected_source(:pay_optional_cost, s_repl_hand, :a) == land_id
    assert get_in(view1, [:pending_prompt, :source, :object_id]) == land_id

    # Case 2: Shockland entering face-up directly from hidden library -> zone :entering_battlefield, source == land oid
    {:ok, s_lib, _} =
      Engine.from_setup(%{
        turn_order: [:a, :b],
        active_player_id: :a,
        step: :precombat_main,
        seed: 2,
        players: %{a: %{library: [%{card_def: shock_land}]}, b: %{}}
      })

    lib_land_id = hd(s_lib.zones[{:library, :a}])

    {:awaiting_input, :a, _p2, s_repl_lib, _} =
      VM.run(s_lib, {:move_zone, {:objects_in, :your_library, :card}, :battlefield, %{}}, %{
        controller_id: :a
      })

    store2 = store_from_state(s_repl_lib)
    view2 = Projection.for_player(s_repl_lib, :a)
    st2 = State.build(view2, [], store2)
    assert st2.nodes[lib_land_id].zone == :entering_battlefield
    assert :ok = RowVerifier.verify_state!(st2, s_repl_lib, :a, store2)
    assert RowVerifier.expected_source(:pay_optional_cost, s_repl_lib, :a) == lib_land_id
    assert get_in(view2, [:pending_prompt, :source, :object_id]) == lib_land_id
  end

  test "RowVerifier verifies authorized foretold vs redacted face-down exiled cards" do
    foretold_card = card("Hidden Bolt", [:instant])
    plain_fd_card = card("Exiled Bear", [:creature])

    {:ok, s0, _} =
      Engine.from_setup(%{
        turn_order: [:a, :b],
        active_player_id: :a,
        step: :precombat_main,
        seed: 3,
        players: %{a: %{}, b: %{}},
        exile: [
          %{
            card_def: foretold_card,
            owner_id: :a,
            face_down?: true,
            meta: %{face_down_kind: :foretold}
          },
          %{card_def: plain_fd_card, owner_id: :a, face_down?: true}
        ]
      })

    store = store_from_state(s0)

    for viewer <- [:a, :b] do
      view = Projection.for_player(s0, viewer)
      st = State.build(view, [], store)
      assert :ok = RowVerifier.verify_state!(st, s0, viewer, store)
    end
  end

  test "Tensorizer stays invariant under unrelated hidden-card swaps on 2-seat EachPlayer :confirm_may" do
    make_state = fn swap_tag ->
      bear = card("Bear", [:creature])
      sec_a = card("OppHand#{swap_tag}", [:creature])
      sec_b = card("OppLib#{swap_tag}", [:creature])

      {:ok, s0, _} =
        Engine.from_setup(%{
          turn_order: [:a, :b],
          active_player_id: :a,
          step: :precombat_main,
          seed: 9,
          players: %{
            a: %{
              battlefield: [%{card_def: bear}],
              hand: [%{card_def: sec_a}],
              library: [%{card_def: sec_b}]
            },
            b: %{
              battlefield: [%{card_def: bear}],
              hand: [%{card_def: bear}],
              library: [%{card_def: bear}]
            }
          }
        })

      {:awaiting_input, :a, pa, sa, _} =
        VM.run(s0, {:may, :each_player, {:mill, :controller, 1}}, %{controller_id: :a})

      {:awaiting_input, :b, _pb, sb, _} = Engine.handle_action(sa, :a, {:respond, pa.id, true})
      store = store_from_state(sb)
      st = State.build(Projection.for_player(sb, :b), [], store)
      %{state: st, kind: :confirm_may, source: nil, assigned: %{}, actions: [false, true]}
    end

    req1 = make_state.("1")
    req2 = make_state.("2")
    assert req1 == req2
    assert Tensorizer.encode_request(req1) == Tensorizer.encode_request(req2)
  end

  @tag :tmp_dir
  test "2-seat EachPlayer.May produces verified :confirm_may rows with earlier_choices and refuses corrupted earlier_choices",
       %{tmp_dir: dir} do
    {:ok, zero} = ManaCost.parse("{0}")

    land =
      card("Plain Field", [:land], supertypes: [:basic], subtypes: ["Plains"], mana_cost: nil)

    spells =
      for i <- 1..6 do
        card("Shared Mill #{i}", [:sorcery],
          mana_cost: zero,
          abilities: [
            %{
              id: {:line, 1},
              line: 1,
              kind: :spell,
              effect: {:may, :each_player, {:mill, :controller, 1}}
            }
          ]
        )
      end

    bears =
      for i <- 1..4 do
        %CardDefinition{
          oracle_id: "d6-ml-bear-#{i}",
          name: "Swift Striker #{i}",
          layout: "normal",
          types: [:creature],
          mana_value: 0,
          mana_cost: zero,
          power: 3,
          toughness: 2,
          abilities: [%{id: {:line, 1}, line: 1, kind: :keyword, keywords: [:haste]}],
          supported?: true
        }
      end

    store = CardStore.new([land | spells ++ bears])
    pool = Pool.from_supported(store)
    setup = [card_store: store, pool: pool]

    deck = %Deck{
      id: "ep-mill",
      name: "Shared Mill Deck",
      by: "Test",
      credit: "Test",
      category: :custom,
      cards:
        [%{card: land.name, count: 20}] ++
          Enum.map(spells, &%{card: &1.name, count: 4}) ++
          Enum.map(bears, &%{card: &1.name, count: 4}),
      total_cards: 60
    }

    suite = {[{"ep-mill", deck, deck}], setup}

    scorer = fn req ->
      {:ok,
       Map.new(req.questions, fn {qk, q} ->
         val =
           case q["type"] do
             "choice" ->
               c = q["criteria"]
               ks = c |> Map.keys() |> Enum.sort()

               pick =
                 Enum.find(ks, &(c[&1] =~ "Shared Mill")) ||
                   Enum.find(ks, &String.starts_with?(c[&1], "Cast")) ||
                   Enum.find(ks, &String.starts_with?(c[&1], "Attack")) ||
                   Enum.find(ks, &String.starts_with?(c[&1], "Do not block")) ||
                   hd(ks)

               %{"probabilities" => Map.new(ks, &{&1, if(&1 == pick, do: 1.0, else: 0.0)})}

             "noul" ->
               %{"noul" => if(req.kind == :confirm_may, do: 0.82, else: 0.95)}
           end

         {qk, val}
       end)}
    end

    {:ok, replay, diag} =
      PremeAgents.record_with_diagnostics(
        deck,
        deck,
        [
          id: "ep-mill-11",
          matchup_id: "ep-mill",
          seed: 11,
          max_turns: 20,
          seat1_backend: :local,
          seat2_backend: :local,
          seat1_client_opts: [local_scorer: scorer, temperature: 0.0],
          seat2_client_opts: [local_scorer: scorer, temperature: 0.0]
        ] ++ setup
      )

    path = Path.join([dir, "replays", replay.id <> ".json.gz"])
    File.mkdir_p!(Path.dirname(path))
    {:ok, _} = PremeAgents.Replay.save!(replay, path)

    bundle_path =
      Preme.Playtest.Reproducer.save_bundle(
        Path.join([dir, "ledger", "repro", replay.id]),
        diag.decks,
        diag,
        %{
          game_id: replay.id,
          matchup_id: replay.matchup_id,
          discovery_source: :game_first,
          card_store_digest: diag.card_store_digest,
          replay_sha256: RecordingGate.fingerprint(File.read!(path)),
          provenance: diag.provenance
        }
      )

    games = RowCheck.check_fixture_batch!(dir, suite)
    assert length(games) == 1
    loaded = RowCheck.load_fixture!(dir, store)
    rows = loaded.train_rows ++ loaded.val_rows

    may_rows = Enum.filter(rows, &(&1.request.kind == :confirm_may))
    assert Enum.any?(may_rows, &(&1.request.state.prompt[:earlier_choices] == []))

    second_idx =
      Enum.find_index(rows, fn r ->
        r.request.kind == :confirm_may and
          match?([%{player_id: _, choice: true}], r.request.state.prompt[:earlier_choices])
      end)

    assert is_integer(second_idx)

    bundle = :erlang.binary_to_term(File.read!(bundle_path))
    assert :ok = RowCheck.check!(bundle, replay, store, rows)

    # Corrupting earlier_choices on the recorded :confirm_may row MUST fail RowCheck.check!
    [%{player_id: first_pid, choice: true}] =
      Enum.at(rows, second_idx).request.state.prompt.earlier_choices

    other_pid = if first_pid == "seat1", do: "seat2", else: "seat1"

    for bad_ec <- [
          [],
          [%{player_id: first_pid, choice: false}],
          [%{player_id: other_pid, choice: true}],
          [%{player_id: first_pid, choice: true}, %{player_id: other_pid, choice: false}]
        ] do
      bad_rows =
        List.update_at(rows, second_idx, &put_in(&1.request.state.prompt.earlier_choices, bad_ec))

      assert_raise RuntimeError, ~r/wrong prompt/, fn ->
        RowCheck.check!(bundle, replay, store, bad_rows)
      end
    end
  end
end

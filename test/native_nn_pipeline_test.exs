defmodule PremeMl.NativeNNPipelineTest do
  use ExUnit.Case, async: false
  alias Preme.{CardDefinition, CardStore}
  alias PremeMl.Native
  alias PremeMl.NativeNN.{ExpertIteration, Match, Runtime, Search, TeacherBridge, Trainer}

  defp synthetic_suite do
    land = %CardDefinition{
      oracle_id: "l",
      name: "Island",
      layout: "normal",
      supported?: true,
      types: [:land],
      supertypes: [:basic],
      subtypes: ["Island"]
    }

    bear = %CardDefinition{
      oracle_id: "b",
      name: "Bear",
      layout: "normal",
      supported?: true,
      types: [:creature],
      power: 3,
      toughness: 2,
      mana_value: 1,
      mana_cost: %{generic: 1}
    }

    store = CardStore.new([land, bear])
    deck = List.duplicate(land, 24) ++ List.duplicate(bear, 36)
    {store, [{"synthetic-mirror", %{a: deck, b: deck}}]}
  end

  test "TeacherBridge split_for_path handles un-suffixed round-1 and r17-r18 validation dirs" do
    assert TeacherBridge.split_for_path(
             "data/runs/gemini-v18/1998-draw-go-vs-white-weenie/replays/g01.json.gz"
           ) == :train

    assert TeacherBridge.split_for_path(
             "data/runs/gemini-v18/1998-draw-go-vs-white-weenie-r16/replays/g01.json.gz"
           ) == :train

    assert TeacherBridge.split_for_path(
             "data/runs/gemini-v18/1998-draw-go-vs-white-weenie-r17/replays/g01.json.gz"
           ) == :val

    assert TeacherBridge.split_for_path(
             "data/runs/gemini-v18/1998-draw-go-vs-white-weenie-r18/replays/g01.json.gz"
           ) == :val
  end

  test "TeacherBridge decomposes joint combat distributions via exact chain-rule conditionals" do
    # Two identical blockers b1=10, b2=11 facing attacker 99:
    # Teacher puts 45% on {10 => [99]}, 45% on {11 => [99]}, 10% on %{} (0% double-block!).
    # Unconditional marginals would wrongly put 45% on each blocker independently (giving 20% double-block).
    # Exact chain rule along chosen_plan {10 => [99]} MUST give:
    #   Step 1 (cid=10, assigned=%{}): P(block 99) = 0.45, P(nil) = 0.55
    #   Step 2 (cid=11, assigned=%{10 => [99]}): P(nil | 10 blocks 99) = 1.0, P(block 99 | 10 blocks 99) = 0.0!
    state = %{version: 2, viewer: :a, players: %{a: %{}, b: %{}}, nodes: %{}, edges: []}
    plan_probs = [{%{10 => [99]}, 0.45}, {%{11 => [99]}, 0.45}, {%{}, 0.10}]
    chosen = %{10 => [99]}

    rows =
      TeacherBridge.decompose_joint_combat(
        state,
        :declare_blockers,
        [10, 11],
        plan_probs,
        chosen,
        1.0
      )

    assert length(rows) == 2
    [r1, r2] = rows
    assert r1.request.source == 10
    assert r1.request.assigned == %{}
    assert r1.step_subcount == 2
    # Choices sorted: [nil, [99]]
    assert r1.request.actions == [nil, [99]]
    assert_in_delta Enum.at(r1.probabilities, 0), 0.55, 1.0e-6
    assert_in_delta Enum.at(r1.probabilities, 1), 0.45, 1.0e-6

    assert r2.request.source == 11
    assert r2.request.assigned == %{10 => [99]}
    assert r2.request.actions == [nil, [99]]
    # Given 10 already blocked 99, 11 MUST NOT double-block (P(nil) == 1.0)!
    assert_in_delta Enum.at(r2.probabilities, 0), 1.0, 1.0e-6
    assert_in_delta Enum.at(r2.probabilities, 1), 0.0, 1.0e-6
  end

  test "Search online match seat and offline label_recording execute cleanly with Value-bootstrapped rollouts" do
    {store, [{_id, decks}]} = synthetic_suite()
    bundle = Trainer.init_bundle(preset: :tiny, seed: 55)
    rt = Runtime.compile(bundle)

    # 1. Online search seat vs Heuristic (runs multiple seeds to hit multi-plan combat!)
    for s <- [77, 78, 79] do
      game =
        Match.play(
          store,
          decks,
          %{
            a: Match.search_seat(rt, worlds: 2, max_candidates: 4, horizon: 4),
            b: Native.seat(:teacher)
          },
          seed: s,
          max_turns: 40
        )

      assert game.status == :finished
    end

    # 1b. Value temperature calibration returns valid calibrated bundle
    {:ok, rec0} =
      Native.record(store, decks, %{a: Runtime.scorer(rt), b: :teacher},
        seed: 44,
        max_turns: 40,
        on_cancel: :drop_cancelled
      )

    cal = Trainer.calibrate_value_temp(bundle, rec0.rows)
    assert is_number(cal.value_temp) and cal.value_temp > 0.0

    # 2. Offline label_recording on a verified Native.record game
    {:ok, rec} =
      Native.record(store, decks, %{a: Runtime.scorer(rt), b: :teacher},
        seed: 44,
        max_turns: 40,
        on_cancel: :drop_cancelled
      )

    {labeled, extra_v, stats} =
      Search.label_recording(rt, store, decks, rec,
        positions: 4,
        worlds: 2,
        horizon: 4,
        seed: 901
      )

    assert length(labeled) == length(rec.rows)
    assert stats.sampled > 0
    assert is_list(extra_v)
    assert Enum.all?(labeled, fn r -> abs(Enum.sum(r.probabilities) - 1.0) < 1.0e-5 end)
  end

  test "ExpertIteration runs a full end-to-end generation on synthetic decks offline" do
    {store, [{_, decks}] = matchups} = synthetic_suite()

    {:ok, seed_rec} =
      Native.record(store, decks, %{a: :teacher, b: :teacher},
        seed: 44,
        max_turns: 40,
        on_cancel: :drop_cancelled
      )

    bundle0 =
      Trainer.train(seed_rec.rows, [],
        preset: :tiny,
        epochs: 2,
        batch_size: 16,
        lr: 2.0e-3,
        seed: 91
      )

    res =
      ExpertIteration.run(store, matchups,
        init_bundle: bundle0,
        generations: 1,
        games_per_matchup: 2,
        search_positions: 3,
        search_worlds: 2,
        search_horizon: 4,
        epochs: 2,
        batch_size: 8,
        eval_pairs: 1,
        max_concurrency: 2
      )

    assert [report] = res.reports
    assert report.generation == 1
    assert report.self_play.games_ok >= 1
    assert report.train_rows > 0
    assert Map.has_key?(report.eval, :vs_prev_pct)
    assert Map.has_key?(report.eval, :vs_heur_pct)
  end

  test "TeacherBridge symmetrizes CoordinatedDecision-deduped identical creatures" do
    bear_node = %{
      zone: :battlefield,
      controller_id: :a,
      owner_id: :a,
      types: [:creature],
      power: 2,
      toughness: 2,
      keywords: [],
      tapped?: false
    }

    state = %{
      version: 2,
      viewer: :a,
      players: %{a: %{}, b: %{}},
      nodes: %{10 => bear_node, 11 => bear_node},
      edges: []
    }

    # CoordinatedDecision collapsed {10 => [99]} and {11 => [99]} into ONE plan {10 => [99]}: 0.8
    plan_probs = [{%{10 => [99]}, 0.8}, {%{}, 0.2}]

    # When chosen_plan is %{}, second identical bear MUST still have non-zero block prob given first held!
    rows_hold =
      TeacherBridge.decompose_joint_combat(
        state,
        :declare_blockers,
        [10, 11],
        plan_probs,
        %{},
        0.0
      )

    assert [r1, r2] = rows_hold
    # Orbit split 0.8 -> 0.4 on {10 => [99]} + 0.4 on {11 => [99]}:
    # Step 1 (cid=10): P(block) = 0.4, P(nil) = 0.6
    assert_in_delta Enum.at(r1.probabilities, 0), 0.6, 1.0e-6
    assert_in_delta Enum.at(r1.probabilities, 1), 0.4, 1.0e-6
    # Step 2 (cid=11 | 10 held): P(block) = 0.4 / 0.6 = 2/3, P(nil) = 0.2 / 0.6 = 1/3
    assert_in_delta Enum.at(r2.probabilities, 0), 1.0 / 3.0, 1.0e-6
    assert_in_delta Enum.at(r2.probabilities, 1), 2.0 / 3.0, 1.0e-6
  end

  test "Search.search_decision zeroes out cancelled root candidates and selects surviving valid action" do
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

    {:ok, g} = PremeMl.Native.Playout.step(g, pid, {:respond, prompt.id, :a}, store)

    g_main =
      Enum.reduce_while(1..40, g, fn _, st ->
        cond do
          st.pending_prompt == nil and st.phase == :precombat_main and st.priority_player_id == :a ->
            {:halt, st}

          st.pending_prompt != nil ->
            p = st.pending_prompt
            ans = if p.kind == :opening_hand, do: [], else: :keep

            {:ok, next} =
              PremeMl.Native.Playout.step(st, p.player_id, {:respond, p.id, ans}, store)

            {:cont, next}

          true ->
            {:ok, next} =
              PremeMl.Native.Playout.step(st, st.priority_player_id, :pass_priority, store)

            {:cont, next}
        end
      end)

    exp_oid =
      Enum.find(g_main.zones[{:hand, :a}], fn oid ->
        g_main.objects[oid].definition_id == "exp"
      end)

    assert is_integer(exp_oid)

    bundle = Trainer.init_bundle(preset: :tiny, seed: 61)
    rt = Runtime.compile(bundle)
    view = Preme.Projection.for_player(g_main, :a)
    st = PremeMl.Native.State.build(view, [], store)

    # Candidate 0 is unaffordable cast (cancels!), Candidate 1 is legal :pass_priority.
    # Even with huge prior logit favoring Candidate 0, Search MUST zero Candidate 0 and pick 1!
    req = %{
      state: st,
      kind: :priority,
      source: nil,
      assigned: %{},
      actions: [{:cast_spell, exp_oid, %{using: :normal}}, :pass_priority]
    }

    res =
      Search.search_decision(
        rt,
        fn w -> PremeMl.Native.World.sample(g_main, :a, w) end,
        req,
        fn a, _w -> a end,
        store,
        worlds: 2,
        horizon: 4,
        prior_logits: [10.0, 0.0]
      )

    assert res.selected == 1
    assert Enum.at(res.probabilities, 0) == 0.0
    assert_in_delta Enum.at(res.probabilities, 1), 1.0, 1.0e-6
  end
end

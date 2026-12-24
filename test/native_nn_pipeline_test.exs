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

  @tag :real_arena
  @tag :tmp_dir
  test "promotion arena scores the candidate and sums both seats on each deal", %{tmp_dir: dir} do
    {store, matchups} = synthetic_suite()
    opts = [pairs: 5, base_seed: 88_075_000, max_turns: 45, max_concurrency: 1]
    rt = Trainer.init_bundle(preset: :tiny, seed: 73) |> Runtime.compile()
    result = ExpertIteration.play_match(store, matchups, rt, :teacher, opts)
    assert result.losses == 10

    expected =
      for seed <- 88_075_001..88_075_005, do: %{id: "synthetic-mirror", seed: seed, points: 0.0}

    assert Enum.sort_by(result.pair_scores, & &1.seed) == expected

    teacher = Native.seat(:teacher)
    mirror = Match.mirror_arena(store, matchups, teacher, teacher, [ledger_dir: dir] ++ opts)

    games =
      for line <- File.stream!(Path.join(dir, "attempts.jsonl")),
          %{"event" => "completed", "result" => game} <- [Jason.decode!(line)],
          into: %{},
          do: {{game["seed"], game["side"]}, game["pts"]}

    assert length(mirror.pair_scores) == 5

    for %{seed: seed, points: points} <- mirror.pair_scores do
      assert points == Map.fetch!(games, {seed, "a"}) + Map.fetch!(games, {seed, "b"})
    end

    assert Enum.any?(mirror.pair_scores, fn %{seed: seed, points: points} ->
             points == 1.0 and games[{seed, "a"}] != games[{seed, "b"}]
           end)
  end

  test "TeacherBridge.split_for_deal keeps identical (matchup_id, seed) deals together and populates both splits" do
    splits =
      for seed <- 1..200 do
        s1 = PremeMl.NativeNN.TeacherBridge.split_for_deal("1998-draw-go-vs-white-weenie", seed)
        s2 = PremeMl.NativeNN.TeacherBridge.split_for_deal("1998-draw-go-vs-white-weenie", seed)
        assert s1 == s2
        s1
      end

    assert :train in splits
    assert :val in splits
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

  @tag timeout: 180_000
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
      assert game.findings == []
      assert game.audit_flags == []
      assert game.prompt_retries == 0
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

    {:ok, labeled, extra_v, stats} =
      Search.label_recording(rt, store, decks, rec,
        positions: 4,
        worlds: 2,
        horizon: 4,
        seed: 901
      )

    assert length(labeled) == length(rec.rows)
    assert stats.sampled > 0
    assert stats.relabeled + stats.single_survivor + stats.unsearched == stats.sampled
    assert stats.worlds_failed == 0
    assert stats.unsearched == 0
    assert stats.rollout_errors == 0
    assert is_list(extra_v)
    assert Enum.all?(labeled, fn r -> abs(Enum.sum(r.probabilities) - 1.0) < 1.0e-5 end)
  end

  @tag timeout: 180_000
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
        eval_pairs_total: 5,
        eval_max_turns: 10,
        max_concurrency: 2
      )

    assert [report] = res.reports
    assert report.generation == 1
    assert report.self_play.games_ok >= 1
    assert report.self_play.games_incomplete == 0
    assert report.self_play.failures == []
    assert is_integer(report.self_play.worlds_failed)
    assert is_integer(report.self_play.unsearched)
    assert is_integer(report.self_play.rollout_errors)
    assert is_integer(report.self_play.search_single_survivor)
    assert report.promoted? == is_nil(report.refused_bundle)
    assert report.train_rows > 0
    assert report.eval.matches.head.games_scheduled == 10
    assert report.eval.matches.candidate.games_scheduled == 10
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
    assert res.searched? == true
    assert res.unsearched_reason == nil
    assert res.worlds_requested == 2
    assert res.worlds_sampled == 2
    assert res.worlds_failed == 0
  end

  @tag :tmp_dir
  test "Match.mirror_arena reports crashed/cut-off games separately, ignores legacy crashed 0.5 pts, and ExpertIteration refuses promotion",
       %{tmp_dir: dir} do
    land = %CardDefinition{
      oracle_id: "crash-l",
      name: "Island",
      layout: "normal",
      supported?: true,
      types: [:land],
      supertypes: [:basic],
      subtypes: ["Island"]
    }

    # Broken static ability triggers engine_crash when resolved onto the battlefield
    bad_static = %CardDefinition{
      oracle_id: "crash-s",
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

    crash_store = CardStore.new([land, bad_static])
    crash_deck = List.duplicate(land, 24) ++ List.duplicate(bad_static, 36)
    crash_matchups = [{"crash-demo", %{a: crash_deck, b: crash_deck}}]

    arena_crash =
      Match.mirror_arena(
        crash_store,
        crash_matchups,
        Native.seat(:teacher),
        Native.seat(:teacher),
        pairs: 2,
        base_seed: 6,
        max_turns: 20,
        max_concurrency: 2
      )

    assert arena_crash.games_scheduled == 4
    assert arena_crash.games == 0
    assert arena_crash.wins == 0
    assert arena_crash.losses == 0
    assert arena_crash.draws == 0
    assert arena_crash.score_pct == nil
    assert arena_crash.crashed == 4
    assert arena_crash.stalled == 0
    assert arena_crash.cutoff == 0
    assert arena_crash.games_failed == 4
    assert arena_crash.pairs_ahead == 0
    assert arena_crash.pairs_behind == 0
    assert arena_crash.pairs_tied == 0
    assert arena_crash.pairs_incomplete == 2
    assert arena_crash.by_matchup["crash-demo"].score_pct == nil
    assert arena_crash.by_matchup["crash-demo"].crashed == 4
    assert length(arena_crash.failures) == 4
    assert Enum.all?(arena_crash.failures, &(&1.reason =~ "engine_crash"))

    # Cut-off games (max_turns: 1) are NOT draws and make pairs incomplete
    {ok_store, ok_matchups} = synthetic_suite()

    arena_cutoff =
      Match.mirror_arena(ok_store, ok_matchups, Native.seat(:teacher), Native.seat(:teacher),
        pairs: 1,
        base_seed: 10,
        max_turns: 1,
        max_concurrency: 1
      )

    assert arena_cutoff.games_scheduled == 2
    assert arena_cutoff.games == 0
    assert arena_cutoff.draws == 0
    assert arena_cutoff.score_pct == nil
    assert arena_cutoff.cutoff == 2
    assert arena_cutoff.turn_limit == 2
    assert arena_cutoff.pairs_tied == 0
    assert arena_cutoff.pairs_incomplete == 1
    assert length(arena_cutoff.cutoff_games) == 2

    # Resuming a legacy ledger that stored crashed games with status "crashed" and pts 0.5
    legacy_dir = Path.join(dir, "legacy_arena")
    File.mkdir_p!(legacy_dir)

    legacy_attempts = [
      Jason.encode!(%{
        "schema_version" => 1,
        "run_id" => "old",
        "event" => "completed",
        "game_id" => "synthetic-mirror-p1-a",
        "attempt_id" => 1,
        "status" => "ok",
        "result" => %{
          "id" => "synthetic-mirror",
          "seed" => 11,
          "side" => "a",
          "pts" => 0.5,
          "status" => "crashed",
          "turns" => 3,
          "findings_count" => 1
        }
      }),
      Jason.encode!(%{
        "schema_version" => 1,
        "run_id" => "old",
        "event" => "completed",
        "game_id" => "synthetic-mirror-p1-b",
        "attempt_id" => 1,
        "status" => "ok",
        "result" => %{
          "id" => "synthetic-mirror",
          "seed" => 11,
          "side" => "b",
          "pts" => 1.0,
          "status" => "finished",
          "turns" => 8,
          "findings_count" => 0,
          "worlds_failed" => 3,
          "unsearched" => 2,
          "rollout_errors" => 4
        }
      })
    ]

    File.write!(Path.join(legacy_dir, "attempts.jsonl"), Enum.join(legacy_attempts, "\n") <> "\n")

    resumed =
      Match.mirror_arena(ok_store, ok_matchups, Native.seat(:teacher), Native.seat(:teacher),
        pairs: 1,
        base_seed: 10,
        max_concurrency: 1,
        ledger_dir: legacy_dir,
        resume?: true
      )

    assert resumed.draws == 0
    assert resumed.games == 1
    assert resumed.wins == 1
    assert resumed.score_pct == 100.0
    assert resumed.crashed == 1
    assert resumed.games_failed == 1
    assert resumed.worlds_failed == 3
    assert resumed.unsearched == 2
    assert resumed.rollout_errors == 4
    assert resumed.pairs_ahead == 0
    assert resumed.pairs_behind == 0
    assert resumed.pairs_tied == 0
    assert resumed.pairs_incomplete == 1
    assert [%{game_status: :crashed, game_id: "synthetic-mirror-p1-a"}] = resumed.failures

    # ExpertIteration must NOT promote when eval arena has 0 finished games, and keeps refused_bundle
    bundle0 = Trainer.init_bundle(preset: :tiny, seed: 91)

    res =
      ExpertIteration.run(ok_store, ok_matchups,
        init_bundle: bundle0,
        generations: 1,
        games_per_matchup: 1,
        search_positions: 0,
        search_worlds: 2,
        search_horizon: 3,
        epochs: 1,
        batch_size: 8,
        eval_pairs_total: 5,
        eval_max_turns: 1,
        max_concurrency: 1
      )

    assert [rep] = res.reports
    refute rep.promoted?
    assert rep.promotion_reason == :incomplete_pairs

    for {_, match} <- rep.eval.matches do
      assert match.games == 0
      assert match.cutoff == 10
    end

    assert rep.refused_bundle != nil
    assert res.bundle == bundle0
  end

  @tag timeout: 180_000
  test "only promoted bundles play as current in the next generation and enter the league" do
    {store, matchups} = synthetic_suite()
    initial = Trainer.init_bundle(preset: :tiny, seed: 91)

    opts = [
      init_bundle: initial,
      generations: 2,
      games_per_matchup: 1,
      search_positions: 0,
      search_worlds: 2,
      search_horizon: 3,
      epochs: 1,
      batch_size: 8,
      eval_pairs_total: 5,
      max_concurrency: 1
    ]

    for win <- [false, true] do
      arena = fn ^store, ^matchups, left, right, options ->
        assert options[:pairs] == 5

        if right == :teacher do
          send(self(), {:teacher, left.bundle, options})
        else
          send(self(), {:head, left.bundle, right.bundle})
        end

        scores =
          for i <- 1..5,
              do: %{
                id: "synthetic-mirror",
                seed: options[:base_seed] + i,
                points: if(win, do: 2, else: 0)
              }

        %{
          games_failed: 0,
          pair_scores: scores,
          pairs_ahead: if(win, do: 5, else: 0),
          pairs_behind: if(win, do: 0, else: 5)
        }
      end

      result = ExpertIteration.run(store, matchups, opts, arena)

      expected =
        Enum.reduce(result.reports, [initial], fn report, [current | _] = league ->
          assert_receive {:head, next, ^current}
          refute next == current
          assert_receive {:teacher, ^next, options}
          assert_receive {:teacher, ^current, ^options}
          assert report.promoted? == win
          assert report.refused_bundle == if(win, do: nil, else: next)
          if win, do: [next | league], else: league
        end)

      assert result.league == expected
      assert result.bundle == hd(expected)
    end

    no_eval = fn _, _, _, _, _ -> flunk("evaluated without training") end
    empty_opts = [max_buffer_gens: 0, generations: 1] ++ Keyword.delete(opts, :eval_pairs_total)
    empty = ExpertIteration.run(store, matchups, empty_opts, no_eval)
    assert [%{promotion_reason: :nothing_trained, promoted?: false} = report] = empty.reports

    assert %{scheduled: 140, min_completion: 0.9, promotion_alpha: 0.05, max_heuristic_drop: 5} =
             report.eval.limits

    assert empty.league == [initial]
    assert empty.bundle == initial
  end

  test "Search.label_recording and ExpertIteration.sample_true_opp_value_rows reject whole game on replay divergence" do
    {store, [{_id, decks}]} = synthetic_suite()
    bundle = Trainer.init_bundle(preset: :tiny, seed: 81)
    rt = Runtime.compile(bundle)

    {:ok, rec} =
      Native.record(store, decks, %{a: Runtime.scorer(rt), b: :teacher},
        seed: 44,
        max_turns: 40,
        on_cancel: :drop_cancelled
      )

    # Sanity: clean recording succeeds in both functions
    assert {:ok, _rows, _ev, _stats} =
             Search.label_recording(rt, store, decks, rec,
               positions: 3,
               worlds: 2,
               horizon: 3,
               seed: 901
             )

    assert {:ok, opp_rows} =
             ExpertIteration.sample_true_opp_value_rows(store, decks, rec, 4, 101, 1)

    assert length(opp_rows) > 0

    # 1. Corrupt an action in the middle of action_log -> replay step error rejects whole game
    mid_idx = div(length(rec.game.action_log), 2)

    bad_action_rec =
      put_in(
        rec,
        [:game, :action_log],
        List.replace_at(rec.game.action_log, mid_idx, {:a, {:respond, 999_999, :bogus}})
      )

    assert {:error, {:replay_step_error, ^mid_idx, :a, {:respond, 999_999, :bogus}, _}} =
             Search.label_recording(rt, store, decks, bad_action_rec,
               positions: 3,
               worlds: 2,
               horizon: 3,
               seed: 901
             )

    assert {:error, {:opp_replay_diverged, ^mid_idx, :a, {:respond, 999_999, :bogus}, _}} =
             ExpertIteration.sample_true_opp_value_rows(store, decks, bad_action_rec, 4, 101, 1)

    # 2. Truncated action_log stops before game finishes -> final state mismatch rejects whole game
    trunc_rec =
      put_in(
        rec,
        [:game, :action_log],
        Enum.take(rec.game.action_log, max(1, mid_idx))
      )

    assert {:error, {:final_state_mismatch, _, _}} =
             Search.label_recording(rt, store, decks, trunc_rec,
               positions: 2,
               worlds: 2,
               horizon: 3,
               seed: 901
             )

    assert {:error, {:opp_replay_final_mismatch, _, _}} =
             ExpertIteration.sample_true_opp_value_rows(store, decks, trunc_rec, 4, 101, 1)
  end

  test "Search counts partial world failures and marks unsearched when all worlds fail" do
    {store, [{_id, decks}]} = synthetic_suite()
    bundle = Trainer.init_bundle(preset: :tiny, seed: 82)
    rt = Runtime.compile(bundle)

    {:awaiting_input, pid, prompt, g0, _} =
      Preme.Engine.new_game(%{turn_order: [:a, :b], decks: decks, seed: 7})

    {:ok, g} = PremeMl.Native.Playout.step(g0, pid, {:respond, prompt.id, :a}, store)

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

    land_oid =
      Enum.find(g_main.zones[{:hand, :a}], fn oid ->
        g_main.objects[oid].definition_id == "l"
      end)

    assert is_integer(land_oid)
    view = Preme.Projection.for_player(g_main, :a)
    st = PremeMl.Native.State.build(view, [], store)

    req = %{
      state: st,
      kind: :priority,
      source: nil,
      assigned: %{},
      actions: [{:play_land, land_oid}, :pass_priority]
    }

    # 1. Partial world failure: 2 worlds fail, 2 succeed -> still searches and reports exact counts
    partial_world_fn = fn w ->
      if rem(w, 2) == 1,
        do: {:error, :bad_determinization},
        else: {:ok, PremeMl.Native.World.sample(g_main, :a, w)}
    end

    res_partial =
      Search.search_decision(rt, partial_world_fn, req, fn a, _w -> a end, store,
        worlds: 4,
        horizon: 3
      )

    assert res_partial.searched? == true
    assert res_partial.unsearched_reason == nil
    assert res_partial.worlds_requested == 4
    assert res_partial.worlds_sampled == 2
    assert res_partial.worlds_failed == 2
    assert res_partial.world_failure_reasons == %{bad_determinization: 2}

    # 2. All worlds fail -> marks searched?: false with explicit reason
    failing_world_fn = fn _w -> {:error, :no_hidden_pool} end

    res_none =
      Search.search_decision(rt, failing_world_fn, req, fn a, _w -> a end, store,
        worlds: 3,
        horizon: 3
      )

    assert res_none.searched? == false
    assert res_none.unsearched_reason == {:all_worlds_failed, %{no_hidden_pool: 3}}
    assert res_none.worlds_requested == 3
    assert res_none.worlds_sampled == 0
    assert res_none.worlds_failed == 3
    assert res_none.world_failure_reasons == %{no_hidden_pool: 3}

    # 3. Combat search also marks searched?: false when all worlds fail
    {:ok, g_land} = PremeMl.Native.Playout.step(g_main, :a, {:play_land, land_oid}, store)
    # Construct a synthetic declare_attackers prompt with 1 attacker (2 plans: hold vs attack)
    combat_view = %{
      view
      | battlefield: [
          %{
            object_id: 901,
            name: "Bear",
            controller_id: :a,
            owner_id: :a,
            types: [:creature],
            power: 3,
            toughness: 2,
            keywords: [],
            tapped?: false,
            summoning_sick?: false
          }
        ]
    }

    combat_prompt = %{
      id: 77,
      kind: :declare_attackers,
      player_id: :a,
      options: %{
        candidates: [901],
        valid_targets: [{:player, :b}]
      }
    }

    combat_state = PremeMl.Native.State.build(combat_view, [], store)

    combat_res =
      Search.search_combat_plan_with_stats(
        rt,
        failing_world_fn,
        combat_view,
        combat_prompt,
        combat_state,
        :attack,
        store,
        worlds: 3,
        horizon: 3
      )

    assert is_map(g_land)
    assert combat_res.searched? == false
    assert combat_res.unsearched_reason == {:all_worlds_failed, %{no_hidden_pool: 3}}
    assert combat_res.worlds_requested == 3
    assert combat_res.worlds_sampled == 0
    assert combat_res.worlds_failed == 3
    assert combat_res.world_failure_reasons == %{no_hidden_pool: 3}
  end

  test "Search marks decision unsearched and preserves prior when a candidate rollout crashes instead of zeroing it" do
    land = %CardDefinition{
      oracle_id: "sc-l",
      name: "Island",
      layout: "normal",
      supported?: true,
      types: [:land],
      supertypes: [:basic],
      subtypes: ["Island"]
    }

    bad = %CardDefinition{
      oracle_id: "sc-bad",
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

    store = CardStore.new([land, bad])
    deck = List.duplicate(land, 30) ++ List.duplicate(bad, 30)

    {:awaiting_input, pid, pr, g0, _} =
      Preme.Engine.new_game(%{turn_order: [:a, :b], decks: %{a: deck, b: deck}, seed: 7})

    {:ok, g1} = PremeMl.Native.Playout.step(g0, pid, {:respond, pr.id, :a}, store)

    # Advance to Turn 3 :a main phase with 1 untapped Island on board and another Island + Broken Relic in hand
    {g_turn3, _} =
      Enum.reduce_while(1..80, {g1, false}, fn _, {st, played?} ->
        cond do
          st.pending_prompt != nil ->
            p = st.pending_prompt

            ans =
              case p.kind do
                :opening_hand ->
                  []

                :mulligan ->
                  :keep

                _ ->
                  elem(
                    Preme.Playtest.Policy.Heuristic.answer_prompt(
                      Preme.Projection.for_player(st, p.player_id),
                      Preme.Projection.describe_prompt(st, p.player_id),
                      [],
                      %{card_store: store}
                    ),
                    0
                  )
              end

            {:ok, next} =
              PremeMl.Native.Playout.step(st, p.player_id, {:respond, p.id, ans}, store)

            {:cont, {next, played?}}

          st.phase == :precombat_main and st.priority_player_id == :a and
            st.active_player_id == :a and not played? ->
            lo = Enum.find(st.zones[{:hand, :a}], &(st.objects[&1].definition_id == "sc-l"))
            {:ok, next} = PremeMl.Native.Playout.step(st, :a, {:play_land, lo}, store)
            {:cont, {next, true}}

          st.phase == :precombat_main and st.priority_player_id == :a and
            st.active_player_id == :a and st.turn_number >= 3 ->
            {:halt, {st, played?}}

          true ->
            {:ok, next} =
              PremeMl.Native.Playout.step(st, st.priority_player_id, :pass_priority, store)

            {:cont, {next, played?}}
        end
      end)

    hand = g_turn3.zones[{:hand, :a}]
    lo = Enum.find(hand, &(g_turn3.objects[&1].definition_id == "sc-l"))
    bo = Enum.find(hand, &(g_turn3.objects[&1].definition_id == "sc-bad"))
    assert is_integer(lo) and is_integer(bo)

    rt = Trainer.init_bundle(preset: :tiny, seed: 82) |> Runtime.compile()
    st = PremeMl.Native.State.build(Preme.Projection.for_player(g_turn3, :a), [], store)

    req = %{
      state: st,
      kind: :priority,
      source: nil,
      assigned: %{},
      actions: [{:play_land, lo}, :pass_priority, {:cast_spell, bo, %{using: :normal}}]
    }

    # Search pass and the broken spell only. A land rollout can also cast the
    # spell on its next action, making the number of crashes policy-dependent.
    logits = [0.0, 1.0, 2.0]
    prior_probs = PremeMl.Native.Ranker.softmax(logits)
    assert Enum.at(prior_probs, 2) > 0.0

    for q? <- [true, false] do
      res =
        Search.search_decision(
          rt,
          fn w -> PremeMl.Native.World.sample_safe(g_turn3, :a, w) end,
          req,
          fn a, _ -> a end,
          store,
          prior_logits: logits,
          max_candidates: 2,
          worlds: 4,
          horizon: 8,
          quiescent?: q?
        )

      assert res.searched? == false
      assert {:candidate_rollout_error, err_map} = res.unsearched_reason
      assert Enum.sum(Map.values(err_map)) == 4
      assert res.rollout_errors == 4
      assert res.probabilities == prior_probs
      assert Enum.at(res.probabilities, 2) > 0.0
    end
  end
end

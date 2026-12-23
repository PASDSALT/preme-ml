defmodule PremeMl.PhaseBTest do
  use ExUnit.Case, async: false

  alias Preme.{CardDefinition, CardStore}
  alias PremeAgents.Replay
  alias PremeMl.{Dataset, RunLedger}
  alias PremeMl.NativeNN.{BatchServer, ExpertIteration, Runtime, Trainer}

  defp tmp_dir(prefix) do
    dir = Path.join(System.tmp_dir!(), "#{prefix}_#{System.unique_integer([:positive])}")
    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf!(dir) end)
    dir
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

  defp state_with_board(my_power, opp_power, turn) do
    p = player_state()

    %{
      version: 2,
      viewer: :a,
      players: %{a: p, b: p},
      active: :a,
      priority: :a,
      passed: [],
      phase: :precombat_main,
      step: :main,
      turn: turn,
      combat: %{},
      blocked: [],
      prompt: %{},
      events: [],
      nodes: %{
        10 => card_node(%{controller_id: :a, owner_id: :a, power: my_power, toughness: my_power}),
        20 =>
          card_node(%{controller_id: :b, owner_id: :b, power: opp_power, toughness: opp_power})
      },
      edges: []
    }
  end

  test "RunLedger attributes success, rescued exception, exit, and timeout out-of-order and resumes cleanly without double-counting" do
    ledger_dir = tmp_dir("run_ledger_test")

    jobs = [
      %{game_id: "g-ok", meta: %{seed: 1}},
      %{game_id: "g-raise", meta: %{seed: 2}},
      %{game_id: "g-exit", meta: %{seed: 3}},
      %{game_id: "g-timeout", meta: %{seed: 4}}
    ]

    # Run 1: deliberate out-of-order completion (raise @ 5ms, exit @ 20ms, ok @ 50ms, timeout @ 140ms)
    run1 =
      RunLedger.run_pool(
        jobs,
        fn job, attempt_id ->
          case job.game_id do
            "g-raise" ->
              Process.sleep(5)
              raise "boom in #{job.game_id} a#{attempt_id}"

            "g-exit" ->
              Process.sleep(20)
              exit(:worker_killed_hard)

            "g-ok" ->
              Process.sleep(50)
              {:ok, %{"gid" => job.game_id, "attempt" => attempt_id, "pts" => 1.0}}

            "g-timeout" ->
              Process.sleep(5_000)
              {:ok, %{"gid" => job.game_id, "attempt" => attempt_id, "pts" => 0.0}}
          end
        end,
        ledger_dir: ledger_dir,
        max_concurrency: 4,
        timeout_ms: 140,
        serialize_result: & &1,
        run_meta: %{suite: "acceptance"}
      )

    # 1. Schedule was persisted before launch with all 4 jobs
    assert {:ok, sched} = RunLedger.read_schedule(ledger_dir)
    assert sched["scheduled_count"] == 4
    assert Enum.map(sched["jobs"], & &1["game_id"]) == ["g-ok", "g-raise", "g-exit", "g-timeout"]

    # 2. Exact failure attribution despite out-of-order completion
    assert length(run1.results) == 1
    assert hd(run1.results)["gid"] == "g-ok"
    assert run1.summary.games_ok == 1
    assert run1.summary.error == 1
    assert run1.summary.exit == 1
    assert run1.summary.timeout == 1

    fail_by_gid = Map.new(run1.failures, &{&1.game_id, &1})
    assert fail_by_gid["g-raise"].status == :error
    assert fail_by_gid["g-raise"].attempt_id == 1
    assert fail_by_gid["g-raise"].reason =~ "boom in g-raise a1"
    assert fail_by_gid["g-exit"].status == :exit
    assert fail_by_gid["g-exit"].attempt_id == 1
    assert fail_by_gid["g-exit"].reason =~ "worker_killed_hard"
    assert fail_by_gid["g-timeout"].status == :timeout
    assert fail_by_gid["g-timeout"].attempt_id == 1

    # 3. Resume: only the 3 failed games re-run with attempt_id = 2; g-ok is NEVER re-run or double-counted!
    ran_counter = :ets.new(:ran_test, [:set, :public])

    run2 =
      RunLedger.run_pool(
        jobs,
        fn job, attempt_id ->
          :ets.insert(ran_counter, {job.game_id, attempt_id})
          {:ok, %{"gid" => job.game_id, "attempt" => attempt_id, "pts" => 1.0}}
        end,
        ledger_dir: ledger_dir,
        resume?: true,
        max_concurrency: 4,
        timeout_ms: 500,
        serialize_result: & &1
      )

    assert run2.resumed_ok == 1
    assert run2.failures == []
    assert length(run2.results) == 4
    assert Enum.map(run2.results, & &1["gid"]) == ["g-ok", "g-raise", "g-exit", "g-timeout"]

    # g-ok kept attempt 1 from run1 and was not re-executed in run2
    assert :ets.lookup(ran_counter, "g-ok") == []
    assert :ets.lookup(ran_counter, "g-raise") == [{"g-raise", 2}]
    assert :ets.lookup(ran_counter, "g-exit") == [{"g-exit", 2}]
    assert :ets.lookup(ran_counter, "g-timeout") == [{"g-timeout", 2}]

    # Durable attempts.jsonl accounts for all 7 completed attempts (4 in run1 + 3 in run2)
    completed =
      RunLedger.read_attempts(ledger_dir)
      |> Enum.filter(&(&1["event"] == "completed"))

    assert length(completed) == 7
  end

  test "BatchServer produces numerically identical outputs to direct Runtime while coalescing concurrent batches" do
    pol_bundle = Trainer.init_bundle(preset: :tiny, seed: 101)
    val_bundle = Trainer.init_value_bundle(preset: :tiny, seed: 202)
    direct_rt = Runtime.compile(pol_bundle, value_bundle: val_bundle)
    {:ok, batched_rt} = BatchServer.start_runtime(direct_rt, max_batch: 8, max_wait_ms: 15)
    on_exit(fn -> BatchServer.stop_runtime(batched_rt) end)

    reqs =
      for i <- 1..12 do
        st = state_with_board(rem(i, 4) + 1, rem(i + 2, 4) + 1, i)

        %{
          state: st,
          kind: :priority,
          source: nil,
          assigned: %{},
          actions: [:pass_priority, {:play_land, 10}]
        }
      end

    expected_pv = Enum.map(reqs, &Runtime.predict_policy_and_value(direct_rt, &1))
    expected_v = Runtime.predict_values_batch(direct_rt, Enum.map(reqs, & &1.state))

    # Fire 12 concurrent tasks simultaneously so BatchServer coalesces them!
    got_pv =
      reqs
      |> Enum.map(fn r ->
        Task.async(fn -> Runtime.predict_policy_and_value(batched_rt, r) end)
      end)
      |> Enum.map(&Task.await(&1, 30_000))

    got_v =
      reqs
      |> Enum.map(fn r ->
        Task.async(fn -> Runtime.predict_value(batched_rt, r.state) end)
      end)
      |> Enum.map(&Task.await(&1, 30_000))

    for {{el, ev}, {gl, gv}} <- Enum.zip(expected_pv, got_pv) do
      assert_in_delta Enum.at(el, 0), Enum.at(gl, 0), 1.0e-4
      assert_in_delta Enum.at(el, 1), Enum.at(gl, 1), 1.0e-4
      assert_in_delta ev, gv, 1.0e-4
    end

    for {ev, gv} <- Enum.zip(expected_v, got_v) do
      assert_in_delta ev, gv, 1.0e-4
    end

    stats = BatchServer.stats(batched_rt)
    assert stats.pv_requests == 12
    assert stats.pv_batches < 12
    assert stats.val_requests >= 12
    assert stats.val_batches < stats.val_requests
  end

  @tag timeout: 180_000
  test "Trainer.train_value trains a decoupled calibrated Value bundle and Runtime uses it without altering policy logits" do
    win_rows =
      for t <- [2, 5, 9], _ <- 1..6 do
        %{state: state_with_board(6, 1, t), kind: :priority, value_target: 1.0, value_weight: 1.0}
      end

    lose_rows =
      for t <- [2, 5, 9], _ <- 1..6 do
        %{state: state_with_board(1, 6, t), kind: :priority, value_target: 0.0, value_weight: 1.0}
      end

    rows = win_rows ++ lose_rows

    val_bundle =
      Trainer.train_value(rows, rows,
        preset: :tiny,
        epochs: 20,
        batch_size: 12,
        lr: 3.0e-3,
        seed: 77
      )

    assert val_bundle.kind == :native_value_transformer
    eval = Trainer.evaluate_value(val_bundle, rows)
    assert eval.value_acc >= 0.9
    assert eval.value_logloss < 0.45
    assert Map.has_key?(eval.by_turn, :early)
    assert Map.has_key?(eval.by_turn, :mid)
    assert Map.has_key?(eval.by_turn, :late)

    # Attaching value_bundle to a policy Runtime updates Value predictions while keeping Policy logits identical!
    pol_bundle = Trainer.init_bundle(preset: :tiny, seed: 88)
    rt_joint = Runtime.compile(pol_bundle)
    rt_split = Runtime.compile(pol_bundle, value_bundle: val_bundle)

    win_req = %{
      state: state_with_board(6, 1, 5),
      kind: :priority,
      source: nil,
      assigned: %{},
      actions: [:pass_priority, {:play_land, 10}]
    }

    assert Runtime.predict_logits(rt_joint, win_req) == Runtime.predict_logits(rt_split, win_req)
    v_win = Runtime.predict_value(rt_split, state_with_board(6, 1, 5))
    v_lose = Runtime.predict_value(rt_split, state_with_board(1, 6, 5))
    assert v_win > 0.7 and v_lose < 0.3

    # Also verify collect_value_games works end-to-end with BatchServer + RunLedger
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

    {:ok, seed_rec} =
      PremeMl.Native.record(store, %{a: deck, b: deck}, %{a: :teacher, b: :teacher},
        seed: 44,
        max_turns: 40,
        on_cancel: :drop_cancelled
      )

    warm_pol =
      Trainer.train(seed_rec.rows, [],
        preset: :tiny,
        epochs: 2,
        batch_size: 16,
        lr: 2.0e-3,
        seed: 89
      )

    rt_warm = Runtime.compile(warm_pol, value_bundle: val_bundle)
    {:ok, batched} = BatchServer.start_runtime(rt_warm, max_batch: 8, max_wait_ms: 2)
    on_exit(fn -> BatchServer.stop_runtime(batched) end)

    collected =
      ExpertIteration.collect_value_games(store, [{"synth", %{a: deck, b: deck}}], batched,
        games_per_matchup: 2,
        opp_samples_per_game: 4,
        max_concurrency: 2,
        ledger_dir: tmp_dir("val_collect")
      )

    assert collected.failures == []
    assert collected.summary.games_ok == 2
    assert length(collected.rows) > 0
  end

  test "Dataset.extract excludes substituted decisions by default and supports include_substituted?: true" do
    run_dir = tmp_dir("dataset_sub_test")
    replay_path = Path.join([run_dir, "replays", "sub-g01.json.gz"])

    proj = %{
      turn_number: 3,
      phase: :precombat_main,
      step: :main,
      active_player_id: "seat1",
      priority_player_id: "seat1",
      players: %{
        "seat1" => %{life: 20, hand: [], graveyard: [], library: %{count: 45}, mana_pool: %{}},
        "seat2" => %{
          life: 20,
          hand: %{count: 4},
          graveyard: [],
          library: %{count: 45},
          mana_pool: %{}
        }
      },
      battlefield: [],
      stack: [],
      exile: [],
      combat: nil
    }

    base_dec = %{
      player_id: "seat1",
      backend: :gemini,
      kind: :priority,
      metric: :probability,
      fallback?: false,
      choice_probabilities: %{"a" => 0.8, "b" => 0.2},
      prompt_requests: [
        %{
          observation: "Turn 3",
          questions: %{
            "q" => %{
              "type" => "choice",
              "criteria" => %{"a" => "Pass priority", "b" => "Play land: Island"}
            }
          }
        }
      ],
      options: [
        %{label: "Pass priority", prob: 0.8, chosen?: true},
        %{label: "Play land: Island", prob: 0.2, chosen?: false}
      ]
    }

    sub_dec =
      Map.merge(base_dec, %{
        substituted?: true,
        recovery: %{path: :priority_pass_fallback, reason: :illegal_action}
      })

    replay = %{
      schema_version: Replay.schema_version(),
      id: "sub-g01",
      matchup_id: "test-matchup",
      category: :preset,
      title: "Test",
      recorded_at: "2026-12-21T00:00:00Z",
      mode: :demo,
      seed: 1,
      seats: %{},
      result: %{outcome: "win", winner_player_id: "seat1"},
      initial_projection: proj,
      beats: [
        %{
          index: 1,
          seq: 2,
          turn: 3,
          phase: :precombat_main,
          step: :main,
          delay_ms: 500,
          projection: proj,
          frames: [],
          event_log: [],
          decision: base_dec
        },
        %{
          index: 2,
          seq: 3,
          turn: 3,
          phase: :precombat_main,
          step: :main,
          delay_ms: 500,
          projection: proj,
          frames: [],
          event_log: [],
          decision: sub_dec
        }
      ]
    }

    # An accepted cast can be rolled back by a later automatic payment step.
    undone = %{
      hd(replay.beats)
      | index: 3,
        seq: 4,
        decision: Map.put(base_dec, :rolled_back_by, 8)
    }

    replay = %{replay | beats: replay.beats ++ [undone]}
    {:ok, _} = Replay.save!(replay, replay_path)

    assert %{games: 0, rejected: [{^replay_path, :missing_verification}]} =
             Dataset.extract_fixture([run_dir])

    # Synthetic receipt isolates the label filters. Real v4 verification is covered by BenchRecordingTest.
    hash = :crypto.hash(:sha256, File.read!(replay_path)) |> Base.encode16(case: :lower)

    %{preme: [preme_rev | _], preme_agents: [agents_rev | _]} =
      PremeMl.RecordingGate.approved_revisions()

    File.write!(
      replay_path <> ".verification.json",
      Jason.encode!(%{
        version: PremeMl.RecordingGate.receipt_version(),
        status: "verified",
        sha256: hash,
        store_digest: "fixture",
        provenance: %{
          "preme_rev" => preme_rev,
          "preme_dirty" => false,
          "preme_agents_rev" => agents_rev,
          "preme_agents_dirty" => false
        }
      })
    )

    ds_default = Dataset.extract_fixture([run_dir])
    assert length(ds_default.policy_train) + length(ds_default.policy_val) == 1

    ds_with_sub = Dataset.extract_fixture([run_dir], include_substituted?: true)
    assert length(ds_with_sub.policy_train) + length(ds_with_sub.policy_val) == 2
  end
end

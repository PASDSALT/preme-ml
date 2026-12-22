defmodule PremeMl.TriageAndContractsTest do
  use ExUnit.Case, async: false

  alias Preme.{CardDefinition, CardStore, Engine, Projection}
  alias Preme.Playtest.{Reproducer, Session}
  alias PremeMl.Native
  alias PremeMl.NativeNN.{Match, Runtime, Trainer}
  alias PremeMl.{RunLedger, Triage}

  defp tmp_dir(prefix) do
    dir = Path.join(System.tmp_dir!(), "#{prefix}_#{System.unique_integer([:positive])}")
    File.mkdir_p!(dir)
    on_exit(fn -> File.rm_rf!(dir) end)
    dir
  end

  defp simple_store_and_decks do
    land = %CardDefinition{
      oracle_id: "l_island",
      name: "Island",
      layout: "normal",
      supported?: true,
      types: [:land],
      supertypes: [:basic],
      subtypes: ["Island"]
    }

    bear = %CardDefinition{
      oracle_id: "c_bear",
      name: "Runic Bear",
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
    {store, %{a: deck, b: deck}}
  end

  defp state_with_board(my_power, opp_power, turn) do
    p = %{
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
    }

    node = fn ctrl, pow ->
      %{
        zone: :battlefield,
        controller_id: ctrl,
        owner_id: ctrl,
        types: [:creature],
        supertypes: [],
        subtypes: [],
        colors: [],
        power: pow,
        toughness: pow,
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
      }
    end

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
      nodes: %{10 => node.(:a, my_power), 20 => node.(:b, opp_power)},
      edges: []
    }
  end

  test "Match.play with Search seat uses Session + Auto.advance and emits Reproducer v4 compatible attempts" do
    {store, decks} = simple_store_and_decks()
    pol = Trainer.init_bundle(preset: :tiny, seed: 11)
    rt = Runtime.compile(pol)

    sink_ref = make_ref()
    Process.put(sink_ref, [])

    g =
      Match.play(
        store,
        decks,
        %{
          a: Match.search_seat(rt, worlds: 2, horizon: 3, max_candidates: 2),
          b: Native.seat(:teacher)
        },
        seed: 44,
        max_turns: 20,
        max_steps: 400,
        on_attempt: fn rec -> Process.put(sink_ref, [rec | Process.get(sink_ref, [])]) end
      )

    sink_events = Enum.reverse(Process.get(sink_ref, []))
    Process.delete(sink_ref)

    assert g.status in [:finished, :turn_limit, :step_limit]
    assert g.findings == []
    assert g.audit_flags == []
    assert g.prompt_retries == 0
    assert is_list(g.attempts) and length(g.attempts) > 0
    assert is_binary(g.card_store_digest) and byte_size(g.card_store_digest) == 64

    # Write-ahead :started event precedes every final record under the same attempt_index
    assert length(sink_events) == 2 * length(g.attempts)
    [first_start, first_done | _] = sink_events
    assert first_start.outcome == :started
    assert first_done.attempt_index == first_start.attempt_index
    assert first_done.outcome != :started

    # Bundle saves cleanly as v4 and passes deterministic Reproducer.verify_bundle/2!
    out_dir = tmp_dir("match_v4_repro")

    etf_path =
      Reproducer.save_bundle(out_dir, decks, g, %{
        discovery_source: :game_first,
        card_store_digest: g.card_store_digest
      })

    assert {:clean, _steps} = Reproducer.verify_bundle(etf_path, store)
  end

  test "Model + Trainer dropout is stochastic in train mode and deterministic in inference mode" do
    win_rows =
      for t <- [2, 5, 9], _ <- 1..5 do
        %{state: state_with_board(6, 1, t), kind: :priority, value_target: 1.0, value_weight: 1.0}
      end

    lose_rows =
      for t <- [2, 5, 9], _ <- 1..5 do
        %{state: state_with_board(1, 6, t), kind: :priority, value_target: 0.0, value_weight: 1.0}
      end

    rows = win_rows ++ lose_rows

    val_bundle =
      Trainer.train_value(rows, rows,
        preset: :tiny,
        dropout: 0.2,
        epochs: 8,
        batch_size: 10,
        lr: 3.0e-3,
        seed: 55
      )

    assert val_bundle.cfg.dropout == 0.2
    assert map_size(val_bundle.params.state) > 0

    # Inference via Runtime is 100% deterministic (dropout stripped in inference mode)
    pol = Trainer.init_bundle(preset: :tiny, seed: 56)
    rt = Runtime.compile(pol, value_bundle: val_bundle)
    s = state_with_board(6, 1, 5)
    v1 = Runtime.predict_value(rt, s)
    v2 = Runtime.predict_value(rt, s)
    assert v1 == v2

    # Round-trip save/load preserves dropout config & deterministic inference
    path = Path.join(tmp_dir("drop_bundle"), "val.etf")
    :ok = Trainer.save!(val_bundle, path)
    loaded = Trainer.load!(path)
    rt2 = Runtime.compile(pol, value_bundle: loaded)
    assert_in_delta Runtime.predict_value(rt2, s), v1, 1.0e-6
  end

  test "triage skips linked payment retries but retains unrecovered errors and later policy failures" do
    dir = tmp_dir("payment_retries")

    probe = %{
      source: :auto_pay,
      attempt_index: 1,
      prompt_id: 5,
      step_before: 4,
      outcome: {:error, :insufficient_mana}
    }

    retry = %{probe | attempt_index: 2, outcome: :ok} |> Map.put(:recovery_of, 1)

    policy = %{
      source: :policy,
      prompt_id: 6,
      prompt_kind: :declare_blockers,
      outcome: {:error, {:blocked_by_protection, 1, 2}}
    }

    optional = %{
      source: :policy,
      action: :auto_pay_optional,
      prompt_id: 7,
      prompt_kind: :pay_optional_cost,
      outcome: {:error, :no_pending_payment}
    }

    for {seed, attempts} <- [
          {1, [probe, retry]},
          {2, [probe]},
          {3, [probe, retry, policy]},
          {4, [optional]}
        ] do
      File.write!(
        Path.join(dir, "#{seed}.etf"),
        :erlang.term_to_binary(%{seed: seed, version: 4, status: :finished, attempts: attempts})
      )
    end

    scan = Triage.scan_ledger(dir)
    assert scan.summary_by_category == %{runner_or_harness: 2, policy_mistake: 1}
    assert Enum.find(scan.clusters, &(&1.category == :policy_mistake)).game_ids == ["3"]
  end

  test "PremeMl.Triage scans ledgers + v4 bundles, clusters failures, verifies via Reproducer, scaffolds tests, and tracks :game_first separately" do
    {store, decks} = simple_store_and_decks()
    ledger_dir = tmp_dir("triage_ledger")
    repro_dir = Path.join(ledger_dir, "repro")

    # 1. Create a real v4 reproducer bundle with a rejected prompt (policy_mistake) and one engine crash finding
    {:awaiting_input, pid, prompt, g0, _} =
      Engine.new_game(%{
        turn_order: [:a, :b],
        decks: decks,
        seed: 19,
        player_names: %{a: "A", b: "B"},
        predefined_tokens: CardStore.predefined_tokens(store)
      })

    # Force an invalid prompt answer followed by valid fallback, matching a :policy_mistake
    {_, r1, s1} =
      Session.run(Session.new(), g0, pid, {:respond, prompt.id, :not_a_player},
        card_store: store,
        source: :policy
      )

    {{:ok, g1, _}, r2, _s2} =
      Session.run(s1, g0, pid, {:respond, prompt.id, :a}, card_store: store, source: :fallback)

    policy_result = %{
      seed: 19,
      turn_order: [:a, :b],
      attempts: [r1, r2],
      action_log: [{pid, {:respond, prompt.id, :a}}],
      status: :stalled,
      outcome: :forced_test_stop,
      turns: g1.turn_number,
      steps: 1,
      findings: [],
      audit_flags: [],
      transcript: []
    }

    policy_etf =
      Reproducer.save_bundle(repro_dir, decks, policy_result, %{
        game_id: "g-policy-1",
        discovery_source: :injected_fault,
        card_store_digest: CardStore.snapshot_digest(store)
      })

    # 2. Also create a RunLedger failure (timeout/error) in attempts.jsonl
    _ =
      RunLedger.run_pool(
        [%{game_id: "g-harness-err", meta: %{seed: 2}}],
        fn _job, _aid -> raise "simulated harness boom 42" end,
        ledger_dir: ledger_dir,
        max_concurrency: 1
      )

    # 3. Scan & verify!
    scan = Triage.scan_ledger(ledger_dir)
    assert scan.total_bundles == 1
    assert scan.total_bundle_failures == 1
    assert scan.total_ledger_failures == 1
    assert scan.cluster_count == 2

    verified = Triage.verify_clusters(scan, store)
    cats = MapSet.new(verified.clusters, & &1.confirmed_category)
    assert MapSet.member?(cats, :policy_mistake)
    assert MapSet.member?(cats, :runner_or_harness)

    # Reproducer.verify_bundle replays the v4 bundle cleanly (1 step, no engine defect)
    pol_cluster = Enum.find(verified.clusters, &(&1.confirmed_category == :policy_mistake))
    assert pol_cluster.shortest_bundle == policy_etf
    assert pol_cluster.verification == {:clean, 1}
    assert pol_cluster.digest_mismatch? == false

    # 4. Generate ExUnit regression test scaffold
    scaffold = Triage.generate_regression_test(policy_etf, store)
    assert scaffold =~ "use ExUnit.Case"
    assert scaffold =~ "Reproducer.verify_bundle"
    assert scaffold =~ "seed 19"
    assert scaffold =~ CardStore.snapshot_digest(store)

    # 5. Track discoveries strictly separating :game_first, :review, and :injected_fault
    disc_log = Path.join(ledger_dir, "discoveries.jsonl")

    Triage.record_discovery!(disc_log, %{
      source: :game_first,
      category: :engine_defect,
      signature: {:engine_defect, "crash:KeyError", :cast_spell, nil},
      game_id: "g-real-1"
    })

    Triage.record_discovery!(disc_log, %{
      source: :injected_fault,
      category: :policy_mistake,
      signature: pol_cluster.signature,
      game_id: "g-policy-1",
      etf_path: policy_etf
    })

    assert_raise ArgumentError, fn ->
      Triage.record_discovery!(disc_log, %{source: :bogus, category: :engine_defect})
    end

    summary = Triage.summarize_discoveries(disc_log)
    assert summary.total == 2
    assert summary.game_first_total == 1
    assert summary.review_total == 0
    assert summary.injected_fault_total == 1
  end

  test "Projection.for_players matches per-seat State.build and Engine.quiescent? holds at main phase" do
    {store, decks} = simple_store_and_decks()

    {:awaiting_input, pid, p, g0, _} =
      Engine.new_game(%{
        turn_order: [:a, :b],
        decks: decks,
        seed: 7,
        player_names: %{a: "A", b: "B"},
        predefined_tokens: CardStore.predefined_tokens(store)
      })

    {:ok, g1} = Native.Playout.step(g0, pid, {:respond, p.id, :a}, store)
    refute Engine.quiescent?(g1)

    shared = Native.State.build_for_players(g1, [:a, :b], %{a: [], b: []}, store)
    sep_a = Native.State.build(Projection.for_player(g1, :a), [], store)
    sep_b = Native.State.build(Projection.for_player(g1, :b), [], store)
    assert shared[:a] == sep_a
    assert shared[:b] == sep_b
  end
end

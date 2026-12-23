defmodule PremeMl.VisibleFailuresTest do
  use ExUnit.Case, async: false

  import ExUnit.CaptureIO

  alias PremeMl.{Bench, DeckLab, EntityBot, RecordingGate, RunLedger, Triage}

  @tag :tmp_dir
  test "Bench reports failed game count and exception type + message", %{tmp_dir: _dir} do
    {a, b, setup} = PremeAgents.Demo.setup()
    profile = %{name: "heuristic", model: "heuristic", backend: :heuristic}

    # Drop :pool from setup so PremeAgents.play raises KeyError inside the worker
    broken_setup = Keyword.delete(setup, :pool)

    output =
      capture_io(fn ->
        out =
          Bench.run_series([{"demo", a, b}], broken_setup, profile, profile,
            pairs_per_matchup: 1,
            max_concurrency: 1
          )

        send(self(), {:bench_out, out})
      end)

    assert_receive {:bench_out, out}
    assert out.scheduled == 2
    assert out.games == 0
    assert out.failed == 2
    assert out.win_pct == nil
    assert length(out.failures) == 2

    for f <- out.failures do
      assert f.status == :error
      assert f.reason =~ "KeyError"
      assert f.reason =~ "pool"
    end

    assert output =~ "TOTAL: 0-0-0 (n/a)"
    refute output =~ "TOTAL: 0-0-0 (0.0%)"
    assert output =~ "failed=2/2"
    assert output =~ "FAILED demo-g01"
    assert output =~ "KeyError"
  end

  @tag :tmp_dir
  test "Bench reports RecordingGate.certify rejections in summary and output", %{tmp_dir: dir} do
    {a, b, setup} = PremeAgents.Demo.setup()
    profile = %{name: "heuristic", model: "heuristic", backend: :heuristic}

    output =
      capture_io(fn ->
        out =
          Bench.run_series([{"demo", a, b}], setup, profile, profile,
            record_dir: dir,
            pairs_per_matchup: 1,
            max_turns: 1,
            max_concurrency: 1
          )

        send(self(), {:bench_rej, out})
      end)

    assert_receive {:bench_rej, out}
    assert out.games == 2
    assert out.failed == 0
    assert out.win_pct == nil
    assert out.rejected_count == 2
    assert length(out.rejected_recordings) == 2
    assert Enum.all?(out.rejected_recordings, &(&1.reason == ":non_decisive"))
    assert output =~ "TOTAL: 0-0-2 (n/a)"
    assert output =~ "rejected=2"
    assert output =~ "REJECTED_RECORDING demo-g01: :non_decisive"

    # Resuming via ledger preserves rejected_count and certification_error
    resumed_ledger =
      Bench.run_series([{"demo", a, b}], setup, profile, profile,
        record_dir: dir,
        pairs_per_matchup: 1,
        max_turns: 1,
        max_concurrency: 1,
        resume?: true
      )

    assert resumed_ledger.games == 2
    assert resumed_ledger.rejected_count == 2
    assert Enum.all?(resumed_ledger.rejected_recordings, &(&1.reason == ":non_decisive"))

    # Resuming via replay files (without attempts.jsonl) checks RecordingGate.load and encodes tuple reasons to JSON cleanly
    File.rm_rf!(Path.join(dir, "ledger/attempts.jsonl"))

    resumed_file =
      Bench.run_series([{"demo", a, b}], setup, profile, profile,
        record_dir: dir,
        pairs_per_matchup: 1,
        max_turns: 1,
        max_concurrency: 1,
        resume?: true
      )

    assert resumed_file.games == 2
    assert resumed_file.rejected_count == 2
    assert Enum.all?(resumed_file.rejected_recordings, &(&1.reason =~ ":rejected"))

    # results.jsonl must be valid JSONL with serialized certification_error strings
    lines =
      Path.join(dir, "results.jsonl")
      |> File.read!()
      |> String.split("\n", trim: true)
      |> Enum.map(&Jason.decode!/1)

    assert length(lines) == 2
    assert Enum.all?(lines, &is_binary(&1["certification_error"]))
  end

  test "DeckLab reports nil/n/a on 0 games, skips swaps without completed pairs, and never verifies them" do
    {d1, d2, setup} = PremeAgents.Demo.setup()
    c = hd(d1.cards)

    bad = %{
      d1
      | cards: [%{c | count: c.count - 1}, %{c | card: "No Such Card", count: 1} | tl(d1.cards)]
    }

    tuned =
      DeckLab.tune_deck(
        bad,
        [%{label: "swap bad", remove: [{"No Such Card", 1}], add: [{c.card, 1}]}],
        [{"opp", d2}],
        setup,
        screen_pairs: 2,
        verify_pairs: 2,
        max_concurrency: 2,
        max_turns: 30
      )

    assert tuned.screen.base.total_games == 0
    assert tuned.screen.base.failed_games == 4
    assert tuned.screen.base.win_pct == nil
    assert tuned.screen.base.mull_rate == nil
    assert tuned.screen.base.screw_rate == nil
    assert tuned.screen.base.avg_turns == nil

    assert [v] = tuned.screen.variants
    assert v.result.total_games == 4
    assert v.paired.paired_games == 0
    assert v.delta_pp == nil
    assert tuned.applied_swaps == []
    assert tuned.verification == nil
    assert tuned.skipped_swaps == [{"swap bad", :no_completed_pairs}]

    formatted = DeckLab.format_comparison(tuned.screen)
    assert formatted =~ "Base: 0-0-0 (n/a) | mull=n/a | screw=n/a | avg_t=n/a | failed=4"
    assert formatted =~ ", n/a)"
    assert formatted =~ "0 pairs"
    refute formatted =~ "+50.0 pp"
  end

  test "DeckLab reports failed game count, reasons, and invalid tune_deck candidates" do
    {deck1, deck2, setup} = PremeAgents.Demo.setup()
    broken_setup = Keyword.delete(setup, :pool)

    res =
      DeckLab.playtest_deck(deck1, [{"demo-opp", deck2}], broken_setup,
        pairs_per_opp: 1,
        max_concurrency: 1
      )

    assert res.scheduled_games == 2
    assert res.total_games == 0
    assert res.failed_games == 2
    assert length(res.failures) == 2

    for f <- res.failures do
      assert f.status == :error
      assert f.opp_id == "demo-opp"
      assert f.reason =~ "KeyError"
      assert f.reason =~ "pool"
    end

    formatted =
      DeckLab.format_comparison(%{base_deck: deck1, base: res, variants: []})

    assert formatted =~ "failed=2"
    assert formatted =~ "FAILED [Base]"
    assert formatted =~ "KeyError"

    # Invalid swap candidates are surfaced in rejected_candidates instead of silently dropped
    tuned =
      DeckLab.tune_deck(
        deck1,
        [%{label: "Impossible removal", remove: [{"Nonexistent Card", 1}], add: []}],
        [{"demo-opp", deck2}],
        setup,
        screen_pairs: 1,
        verify_pairs: 1,
        max_concurrency: 1,
        max_turns: 20
      )

    assert [{"Impossible removal", {:cannot_remove, "Nonexistent Card", _}}] =
             tuned.rejected_candidates
  end

  @tag :tmp_dir
  test "RecordingGate preserves exception struct and message for unreadable replays and bundles",
       %{
         tmp_dir: dir
       } do
    %{preme: [preme_rev | _], preme_agents: [agents_rev | _]} = RecordingGate.approved_revisions()

    prov = %{
      "preme_rev" => preme_rev,
      "preme_dirty" => false,
      "preme_agents_rev" => agents_rev,
      "preme_agents_dirty" => false
    }

    # 1a. Corrupt gzip replay bytes -> Replay.decode returns {:error, {:gunzip_failed, msg}}
    bad_replay = Path.join(dir, "corrupt.json.gz")
    File.write!(bad_replay, "not valid gzip bytes")
    sha = :crypto.hash(:sha256, File.read!(bad_replay)) |> Base.encode16(case: :lower)

    File.write!(
      bad_replay <> ".verification.json",
      Jason.encode!(%{
        version: RecordingGate.receipt_version(),
        status: "verified",
        sha256: sha,
        store_digest: "d",
        provenance: prov
      })
    )

    assert {:error, {:gunzip_failed, gz_msg}} = RecordingGate.load(bad_replay)
    assert is_binary(gz_msg) and byte_size(gz_msg) > 0

    # 1b. Valid gzip of non-map JSON -> Replay.validate_replay raises BadMapError, preserved by load/2
    non_map_replay = Path.join(dir, "non_map.json.gz")
    File.write!(non_map_replay, :zlib.gzip("123"))
    sha2 = :crypto.hash(:sha256, File.read!(non_map_replay)) |> Base.encode16(case: :lower)

    File.write!(
      non_map_replay <> ".verification.json",
      Jason.encode!(%{
        version: RecordingGate.receipt_version(),
        status: "verified",
        sha256: sha2,
        store_digest: "d",
        provenance: prov
      })
    )

    assert {:error, {:unreadable_replay, BadMapError, exc_msg}} =
             RecordingGate.load(non_map_replay)

    assert is_binary(exc_msg) and byte_size(exc_msg) > 0

    # 2. Corrupt ETF bundle -> certify/4 returns {:error, {:invalid_recording, struct, msg}}
    bad_bundle = Path.join(dir, "corrupt.etf")
    File.write!(bad_bundle, "not an etf term")

    assert {:error, {:invalid_recording, b_mod, b_msg}} =
             RecordingGate.certify(bad_replay, bad_bundle, nil)

    assert is_atom(b_mod) and b_mod != nil
    assert is_binary(b_msg) and byte_size(b_msg) > 0
  end

  @tag :tmp_dir
  test "Triage surfaces corrupt ETF bundles and RunLedger/Triage raise on corrupt JSONL", %{
    tmp_dir: dir
  } do
    bad_etf = Path.join(dir, "broken.etf")
    File.write!(bad_etf, "corrupt etf payload")

    scan = Triage.scan_ledger(dir)
    assert scan.unreadable_bundle_count == 1
    assert [%{path: ^bad_etf, error: {ArgumentError, msg}}] = scan.unreadable_bundles
    assert is_binary(msg) and byte_size(msg) > 0

    File.write!(Path.join(dir, "attempts.jsonl"), "{not valid json\n")
    assert_raise Jason.DecodeError, fn -> RunLedger.read_attempts(dir) end

    bad_disc = Path.join(dir, "discoveries.jsonl")
    File.write!(bad_disc, "{not valid json\n")
    assert_raise Jason.DecodeError, fn -> Triage.read_discoveries(bad_disc) end
  end

  @tag :tmp_dir
  test "RunLedger and Triage tolerate only an unfinished trailing line, repair before appending, and raise on mid-file or terminated corruption",
       %{tmp_dir: dir} do
    # 1. RunLedger: truncate mid-line (no trailing newline) -> warn, drop tail, resume & restart cleanly
    ledger_dir = Path.join(dir, "ledger_resume")
    jobs = for i <- 1..3, do: %{game_id: "g#{i}", meta: %{}}
    worker = fn j, _aid -> {:ok, %{"v" => j.game_id}} end
    base_opts = [ledger_dir: ledger_dir, serialize_result: & &1, max_concurrency: 1]

    RunLedger.run_pool(Enum.take(jobs, 2), worker, base_opts)
    attempts_path = Path.join(ledger_dir, "attempts.jsonl")
    raw = File.read!(attempts_path)
    File.write!(attempts_path, binary_part(raw, 0, byte_size(raw) - 25))

    warn_read =
      capture_io(fn ->
        recs = RunLedger.read_attempts(ledger_dir)
        send(self(), {:recs, recs})
      end)

    assert_receive {:recs, recs}
    assert warn_read =~ "[WARN] Dropping truncated trailing line"
    assert Enum.any?(recs, &(&1["game_id"] == "g1" and &1["event"] == "completed"))

    warn_resume =
      capture_io(fn ->
        out = RunLedger.run_pool(jobs, worker, Keyword.put(base_opts, :resume?, true))
        send(self(), {:resumed, out})
      end)

    assert_receive {:resumed, out_resume}
    assert warn_resume =~ "[WARN] Dropping truncated trailing line"
    assert out_resume.summary.games_resumed == 1
    assert out_resume.summary.attempts_this_run == 2
    assert out_resume.summary.games_ok == 3
    assert out_resume.summary.games_failed == 0

    # After repair + append, file ends cleanly with newline and reads with zero warnings
    assert String.ends_with?(File.read!(attempts_path), "\n")
    clean_read = capture_io(fn -> assert length(RunLedger.read_attempts(ledger_dir)) > 0 end)
    assert clean_read == ""

    # 2. Truncated trailing line with resume?: false also repairs before appending
    ledger_dir2 = Path.join(dir, "ledger_fresh")
    opts2 = [ledger_dir: ledger_dir2, serialize_result: & &1, max_concurrency: 1, resume?: false]
    RunLedger.run_pool(Enum.take(jobs, 2), worker, opts2)
    path2 = Path.join(ledger_dir2, "attempts.jsonl")
    raw2 = File.read!(path2)
    File.write!(path2, binary_part(raw2, 0, byte_size(raw2) - 25))

    warn_fresh =
      capture_io(fn ->
        out = RunLedger.run_pool(jobs, worker, opts2)
        send(self(), {:fresh, out})
      end)

    assert_receive {:fresh, out_fresh}
    assert warn_fresh =~ "[WARN] Dropping truncated trailing line"
    assert out_fresh.summary.games_resumed == 0
    assert out_fresh.summary.attempts_this_run == 3
    assert out_fresh.summary.games_ok == 3
    assert String.ends_with?(File.read!(path2), "\n")

    # 3. Valid JSON line missing only its trailing newline is kept and terminated before append
    unterm_dir = Path.join(dir, "ledger_unterm_valid")
    File.mkdir_p!(unterm_dir)
    unterm_path = Path.join(unterm_dir, "attempts.jsonl")
    valid_line = Jason.encode!(%{"game_id" => "g1", "event" => "started", "attempt_id" => 1})
    File.write!(unterm_path, valid_line)

    assert [%{"game_id" => "g1"}] = RunLedger.read_attempts(unterm_dir, repair?: true)
    assert File.read!(unterm_path) == valid_line <> "\n"

    # 4. Corrupt line in the middle (even with truncated tail) or corrupt terminated line STILL raises
    mid_bad_dir = Path.join(dir, "ledger_mid_bad")
    File.mkdir_p!(mid_bad_dir)

    File.write!(
      Path.join(mid_bad_dir, "attempts.jsonl"),
      valid_line <> "\n{corrupt middle line\n" <> "{\"unfin"
    )

    assert_raise Jason.DecodeError, fn -> RunLedger.read_attempts(mid_bad_dir) end
    assert_raise Jason.DecodeError, fn -> Triage.scan_ledger(mid_bad_dir) end

    # 5. Triage.scan_ledger tolerates truncated trailing line in attempts.jsonl
    trunc_scan_dir = Path.join(dir, "ledger_trunc_scan")
    File.mkdir_p!(trunc_scan_dir)
    File.write!(Path.join(trunc_scan_dir, "attempts.jsonl"), valid_line <> "\n{\"truncated")

    warn_scan =
      capture_io(fn ->
        scan = Triage.scan_ledger(trunc_scan_dir)
        send(self(), {:scan, scan})
      end)

    assert_receive {:scan, scan}
    assert warn_scan =~ "[WARN] Dropping truncated trailing line"
    assert scan.unmatched_starts == 1

    # 6. Triage.read_discoveries and record_discovery! tolerate & repair truncated tail, raise on mid-file corruption
    disc_path = Path.join(dir, "discoveries_trunc.jsonl")

    Triage.record_discovery!(disc_path, %{
      source: :game_first,
      category: :engine_defect,
      game_id: "g-1"
    })

    File.write!(disc_path, File.read!(disc_path) <> "{\"source\":\"game_fi")

    warn_disc =
      capture_io(fn ->
        rows = Triage.read_discoveries(disc_path)
        send(self(), {:disc_rows, rows})
      end)

    assert_receive {:disc_rows, [first_disc]}
    assert warn_disc =~ "[WARN] Dropping truncated trailing line"
    assert first_disc["game_id"] == "g-1"

    warn_append =
      capture_io(fn ->
        Triage.record_discovery!(disc_path, %{
          source: :review,
          category: :policy_mistake,
          game_id: "g-2"
        })
      end)

    assert warn_append =~ "[WARN] Dropping truncated trailing line"

    # Subsequent read has both records cleanly and zero warnings
    clean_disc =
      capture_io(fn ->
        rows = Triage.read_discoveries(disc_path)
        send(self(), {:disc_rows2, rows})
      end)

    assert_receive {:disc_rows2, rows2}
    assert clean_disc == ""
    assert Enum.map(rows2, & &1["game_id"]) == ["g-1", "g-2"]

    # Corrupt middle line in discoveries.jsonl still raises
    bad_mid_disc = Path.join(dir, "discoveries_mid_bad.jsonl")
    File.write!(bad_mid_disc, File.read!(disc_path) <> "{bad\n" <> "{\"also\":\"ok\"}\n")
    assert_raise Jason.DecodeError, fn -> Triage.read_discoveries(bad_mid_disc) end
  end

  test "EntityBot.blend_scorers raises on missing sub-scorer answer keys instead of fabricating defaults" do
    incomplete = fn _req -> {:ok, %{"q_score" => %{}}} end
    blended = EntityBot.blend_scorers([{incomplete, 1.0}])

    assert_raise KeyError, fn ->
      blended.(%{questions: %{"q_score" => %{"type" => "score"}}})
    end
  end
end

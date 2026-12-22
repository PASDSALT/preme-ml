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
    assert length(out.failures) == 2

    for f <- out.failures do
      assert f.status == :error
      assert f.reason =~ "KeyError"
      assert f.reason =~ "pool"
    end

    assert output =~ "failed=2/2"
    assert output =~ "FAILED demo-g01"
    assert output =~ "KeyError"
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
    # 1a. Corrupt gzip replay bytes -> Replay.decode returns {:error, {:gunzip_failed, msg}}
    bad_replay = Path.join(dir, "corrupt.json.gz")
    File.write!(bad_replay, "not valid gzip bytes")
    sha = :crypto.hash(:sha256, File.read!(bad_replay)) |> Base.encode16(case: :lower)

    File.write!(
      bad_replay <> ".verification.json",
      Jason.encode!(%{version: 2, status: "verified", sha256: sha, store_digest: "d"})
    )

    assert {:error, {:gunzip_failed, gz_msg}} = RecordingGate.load(bad_replay)
    assert is_binary(gz_msg) and byte_size(gz_msg) > 0

    # 1b. Valid gzip of non-map JSON -> Replay.validate_replay raises BadMapError, preserved by load/2
    non_map_replay = Path.join(dir, "non_map.json.gz")
    File.write!(non_map_replay, :zlib.gzip("123"))
    sha2 = :crypto.hash(:sha256, File.read!(non_map_replay)) |> Base.encode16(case: :lower)

    File.write!(
      non_map_replay <> ".verification.json",
      Jason.encode!(%{version: 2, status: "verified", sha256: sha2, store_digest: "d"})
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

  test "EntityBot.blend_scorers raises on missing sub-scorer answer keys instead of fabricating defaults" do
    incomplete = fn _req -> {:ok, %{"q_score" => %{}}} end
    blended = EntityBot.blend_scorers([{incomplete, 1.0}])

    assert_raise KeyError, fn ->
      blended.(%{questions: %{"q_score" => %{"type" => "score"}}})
    end
  end
end

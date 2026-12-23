defmodule PremeMl.BenchRecordingTest do
  use ExUnit.Case, async: true
  alias PremeMl.RecordingGate

  @tag :tmp_dir
  @tag timeout: 180_000
  test "recorded mirror games retain integer diagnostic counts", %{tmp_dir: dir} do
    {a, b, setup} = PremeAgents.Demo.setup()
    profile = %{name: "heuristic", model: "heuristic", backend: :heuristic}

    scorer = fn req ->
      [{key, question}] = Map.to_list(req.questions)

      answer =
        case question["type"] do
          "choice" ->
            keys = Map.keys(question["criteria"])
            first = Enum.min(keys)
            %{"probabilities" => Map.new(keys, &{&1, if(&1 == first, do: 1.0, else: 0.0)})}

          "noul" ->
            %{"noul" => 1.0}
        end

      {:ok, %{key => answer}}
    end

    local = %{name: "local", model: "local", backend: :local, client_opts: [local_scorer: scorer]}

    out =
      PremeMl.Bench.run_series([{"demo", a, b}], setup, local, profile,
        record_dir: dir,
        pairs_per_matchup: 1
      )

    assert out.failures == []
    assert out.failed == 0
    assert out.scheduled == 2
    assert out.games == 2
    assert out.fallbacks == 0
    assert out.substitutions == 0
    assert out.findings == 0

    dataset = PremeMl.Dataset.extract_fixture([dir])
    assert dataset.games == out.wins_a + out.wins_b
    assert dataset.policy_train ++ dataset.policy_val != []
    assert dataset.value_train ++ dataset.value_val != []

    assert dataset.stats.used_policy + dataset.stats.used_noul +
             Enum.sum(Map.values(dataset.stats.skipped)) == dataset.stats.decisions_total

    assert dataset.stats.used_value + Enum.sum(Map.values(dataset.stats.value_skipped)) ==
             dataset.stats.decisions_total

    bundles = Path.wildcard(Path.join(dir, "ledger/repro/*/findings/*.etf"))
    assert length(bundles) == 2

    for path <- bundles do
      assert {:clean, _} = Preme.Playtest.Reproducer.verify_bundle(path, setup[:card_store])
    end

    for row <- out.results do
      assert is_integer(row.substitutions)

      assert {:ok, replay} =
               PremeAgents.Replay.load(Path.join([dir, "replays", row.id <> ".json.gz"]))

      assert row.substitutions ==
               Enum.count(replay.beats, &(&1.decision && &1.decision.substituted?))
    end

    path =
      Enum.find(
        Path.wildcard(Path.join(dir, "replays/*.json.gz")),
        &match?({:ok, _}, RecordingGate.load(&1))
      )

    {:ok, replay} = RecordingGate.load(path)
    receipt_path = path <> ".verification.json"
    receipt = File.read!(receipt_path)
    File.write!(receipt_path, Jason.encode!(Map.put(Jason.decode!(receipt), "version", 1)))
    assert {:error, {:outdated_verification, 1}} = RecordingGate.load(path)
    File.write!(receipt_path, Jason.encode!(Map.put(Jason.decode!(receipt), "version", 2)))
    assert {:error, {:outdated_verification, 2}} = RecordingGate.load(path)
    File.write!(receipt_path, receipt)
    assert {:error, :store_mismatch} = RecordingGate.load(path, "different store")
    bundle = Enum.find(bundles, &String.contains?(&1, "/" <> replay.id <> "/"))
    other = hd(bundles -- [bundle])
    assert {:error, :identity} = RecordingGate.certify(path, other, setup[:card_store])
    assert {:error, {:rejected, _}} = RecordingGate.load(path)
    assert :ok = RecordingGate.certify(path, bundle, setup[:card_store])
    bytes = File.read!(path)
    scripted = put_in(replay.result.scripted?, true)
    {:ok, _} = PremeAgents.Replay.save!(scripted, path)
    assert {:error, :scripted} = RecordingGate.certify(path, bundle, setup[:card_store])
    File.write!(path, bytes)
    assert :ok = RecordingGate.certify(path, bundle, setup[:card_store])
    {:ok, _} = PremeAgents.Replay.save!(%{replay | seed: replay.seed + 1}, path)
    assert {:error, :changed_replay} = RecordingGate.load(path)
    assert {path, :changed_replay} in PremeMl.Dataset.extract_fixture([dir]).rejected
    bridge = PremeMl.NativeNN.TeacherBridge.extract_replays([path], {[{"demo", a, b}], setup})
    assert bridge.train_rows == [] and bridge.val_rows == []
    assert bridge.status_counts[{:verification_failed, :changed_replay}] == 1
  end
end

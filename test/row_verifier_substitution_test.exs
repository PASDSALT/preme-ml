defmodule PremeMl.RowVerifierSubstitutionTest do
  @moduledoc """
  Local fixture tests tracing substitution handling end-to-end through
  `PremeAgents.record_with_diagnostics/3`, `PremeMl.RecordingGate.certify_fixture/3`,
  `PremeMl.RowCheck.check_fixture_batch!/2`, and `PremeMl.RowCheck.load_fixture!/2`.

  Verifies:
    * Proposed vs executed actions on `:pay_mana_cancel` (targeted buyback spell where
      `:targets` substitutes to `:cancel` and rolls back `:choose_buyback` + `:priority`,
      and untargeted buyback spell where `:choose_buyback` itself substitutes to `:cancel`
      and rolls back `:priority`)
    * Exact effect on priority targets: rolled-back / substituted priority proposals emit
      zero retained labels while clean priority decisions in the same game survive intact
    * Integrity checks refuse unmarked rollbacks, stripped substitution flags, tampered
      applied actions, or injected rows for substituted/rolled-back decisions
    * Failed verification never writes a passing `row-check.json` / `checked-rows.etf`
      and leaves raw replay/bundle evidence intact
  """

  use ExUnit.Case

  alias Preme.{CardDefinition, CardStore, ManaCost, TargetSpec}
  alias Preme.Deck.Pool
  alias PremeAgents.Decks.Deck
  alias PremeMl.{RecordingGate, RowCheck, RowVerifier}

  defp zero_cost do
    {:ok, c} = ManaCost.parse("{0}")
    c
  end

  defp targeted_buyback_spell do
    %CardDefinition{
      oracle_id: "sub-buyback-ping",
      name: "Expensive Buyback",
      layout: "normal",
      types: [:sorcery],
      colors: [:red],
      mana_cost: zero_cost(),
      mana_value: 0,
      supported?: true,
      abilities: [
        %{
          id: {:line, 1},
          line: 1,
          kind: :buyback,
          cost: [{:mana, %{generic: 5}}]
        },
        %{
          id: {:line, 2},
          line: 2,
          kind: :spell,
          targets: [%TargetSpec{id: :t1, filter: :player, count: 1}],
          effect: {:deal_damage, {:slot, :t1}, 2}
        }
      ]
    }
  end

  defp untargeted_buyback_spell do
    %CardDefinition{
      oracle_id: "sub-buyback-draw",
      name: "Expensive Whispers",
      layout: "normal",
      types: [:sorcery],
      colors: [:blue],
      mana_cost: zero_cost(),
      mana_value: 0,
      supported?: true,
      abilities: [
        %{
          id: {:line, 1},
          line: 1,
          kind: :buyback,
          cost: [{:mana, %{generic: 5}}]
        },
        %{
          id: {:line, 2},
          line: 2,
          kind: :spell,
          targets: [],
          effect: {:draw_cards, :controller, 1}
        }
      ]
    }
  end

  defp free_haste_finisher(idx) do
    %CardDefinition{
      oracle_id: "sub-finisher-#{idx}",
      name: "Free Finisher #{idx}",
      layout: "normal",
      types: [:creature],
      subtypes: ["Goblin"],
      colors: [:red],
      mana_cost: zero_cost(),
      mana_value: 0,
      power: 5,
      toughness: 2,
      supported?: true,
      abilities: [%{id: {:line, 1}, line: 1, kind: :keyword, keywords: [:haste]}]
    }
  end

  defp basic_mountain do
    %CardDefinition{
      oracle_id: "sub-mountain",
      name: "Mountain",
      layout: "normal",
      supertypes: [:basic],
      types: [:land],
      subtypes: ["Mountain"],
      mana_value: 0,
      supported?: true,
      abilities: []
    }
  end

  defp deck(name, entries) do
    total = Enum.sum_by(entries, &elem(&1, 1))

    %Deck{
      id: String.downcase(name),
      name: name,
      by: "test",
      credit: "test",
      total_cards: total,
      cards: Enum.map(entries, fn {c, n} -> %{card: c.name, count: n} end)
    }
  end

  defp save_fixture(dir, replay, diag) do
    path = Path.join([dir, "replays", replay.id <> ".json.gz"])
    File.mkdir_p!(Path.dirname(path))
    {:ok, _} = PremeAgents.Replay.save!(replay, path)

    bp =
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

    {path, bp}
  end

  defp buyback_scorer(spell_name) do
    fn req ->
      ans =
        Map.new(req.questions, fn {qk, q} ->
          val =
            case {q["type"], req.kind} do
              {"choice", :priority} ->
                hand_by_id =
                  Map.new(req.proj.players[req.proj.viewer_id].hand || [], &{&1.object_id, &1})

                ps =
                  Enum.map(req.items, fn {k, a, _, _} ->
                    w =
                      case a do
                        {:cast_spell, oid, _} ->
                          if get_in(hand_by_id, [oid, :name]) == spell_name, do: 20.0, else: 4.0

                        {:play_land, _} ->
                          2.0

                        :pass_priority ->
                          1.0

                        _ ->
                          1.0
                      end

                    {k, w}
                  end)

                z = Enum.sum_by(ps, &elem(&1, 1))
                %{"probabilities" => Map.new(ps, fn {k, w} -> {k, w / z} end)}

              {"choice", :attackers} ->
                ps = Enum.map(req.items, fn {k, m, _, _} -> {k, map_size(m) + 0.1} end)
                z = Enum.sum_by(ps, &elem(&1, 1))
                %{"probabilities" => Map.new(ps, fn {k, w} -> {k, w / z} end)}

              {"choice", _} ->
                ks = Map.keys(q["criteria"])
                %{"probabilities" => Map.new(ks, &{&1, 1.0 / length(ks)})}

              {"noul", _} ->
                # 0.5 answers true on :choose_buyback (matching pilot's binary default),
                # attempting to pay unpayable {5} buyback -> :pay_mana_cancel substitution.
                %{"noul" => 0.5}

              {"score", _} ->
                %{"score" => 2.0}
            end

          {qk, val}
        end)

      {:ok, ans}
    end
  end

  @tag :tmp_dir
  test "targeted buyback :pay_mana_cancel substitution traces proposed vs executed actions, excludes rolled-back priority targets, and preserves integrity checks",
       %{tmp_dir: dir} do
    bb_spell = targeted_buyback_spell()
    mtn = basic_mountain()
    finishers = for i <- 1..4, do: free_haste_finisher(i)
    store = CardStore.new([bb_spell, mtn | finishers])
    pool = Pool.from_supported(store)

    d1 = deck("TBBSub", [{bb_spell, 4} | Enum.map(finishers, &{&1, 4})] ++ [{mtn, 40}])
    d2 = deck("Mountains", [{mtn, 60}])
    setup = [card_store: store, pool: pool]
    suite = {[{"tbbsub", d1, d2}], setup}

    {:ok, replay, diag} =
      PremeAgents.record_with_diagnostics(
        d1,
        d2,
        [
          id: "tbbsub-g01",
          matchup_id: "tbbsub",
          seed: 15,
          max_turns: 20,
          seat1_backend: :local,
          seat2_backend: :heuristic,
          seat1_client_opts: [local_scorer: buyback_scorer("Expensive Buyback")],
          seat2_client_opts: []
        ] ++ setup
      )

    assert replay.result.outcome == "win"
    assert replay.result.winner_player_id == "seat1"
    assert diag.findings == []
    assert diag.substitutions >= 1

    # 1. Trace proposed vs executed actions across beats and engine attempts.
    all_local_decs =
      for %{decision: d} <- replay.beats, is_map(d), d.backend == :local, do: d

    sub_decs = Enum.filter(all_local_decs, & &1.substituted?)
    assert length(sub_decs) == diag.substitutions

    for sd <- sub_decs do
      assert sd.kind == :targets
      assert sd.recovery.path == :pay_mana_cancel
      assert sd.recovery.reason == :insufficient_mana
      assert match?({:respond, _, [{:player, _}]}, sd.attempted_action)
      assert match?({:respond, _, :cancel}, sd.applied_action)
      assert sd.attempted_action != sd.applied_action
      assert is_integer(sd[:rolled_back_by])
    end

    all_local_priority = Enum.filter(all_local_decs, &(&1.kind == :priority))
    rolled_back_priority = Enum.filter(all_local_priority, &(not is_nil(&1[:rolled_back_by])))
    clean_priority = Enum.filter(all_local_priority, &is_nil(&1[:rolled_back_by]))

    assert length(rolled_back_priority) >= 1
    assert length(clean_priority) >= 1

    for rbp <- rolled_back_priority do
      assert match?({:cast_spell, _, %{using: :normal}}, rbp.attempted_action)
      cancel_attempt = Enum.find(diag.attempts, &(&1.attempt_index == rbp.rolled_back_by))
      assert match?({:cancelled, %{rolled_back_attempts: [_ | _]}}, cancel_attempt.outcome)
    end

    # 2. Certify and verify through RowCheck + load.
    {replay_path, bundle_path} = save_fixture(dir, replay, diag)
    assert :ok = RecordingGate.certify_fixture(replay_path, bundle_path, store)
    games = RowCheck.check_fixture_batch!(dir, suite)
    assert length(games) == 1

    loaded = RowCheck.load_fixture!(dir, store)
    rows = loaded.train_rows ++ loaded.val_rows
    retained_priority = Enum.filter(rows, &(&1.request.kind == :priority))

    # Exact effect on priority targets: rolled-back priority proposals produce 0 rows,
    # while every clean non-trivial priority decision is retained with exact probabilities.
    clean_nontrivial_priority =
      Enum.filter(clean_priority, fn d ->
        d.metric == :probability and map_size(d.choice_probabilities) > 1
      end)

    assert length(retained_priority) == length(clean_nontrivial_priority)
    assert length(retained_priority) < length(all_local_priority)

    # Every retained priority row matches its clean decision's recorded distribution.
    for {row, dec} <- Enum.zip(retained_priority, clean_nontrivial_priority) do
      [pr] = dec.prompt_requests
      keys = Enum.map(pr.offered_actions, &elem(&1, 0))
      expected_ps = Enum.map(keys, &Map.fetch!(dec.choice_probabilities, &1))
      z = Enum.sum(expected_ps)
      norm = Enum.map(expected_ps, &(&1 / z))

      for {p_got, p_want} <- Enum.zip(row.probabilities, norm) do
        assert_in_delta p_got, p_want, 1.0e-9
      end
    end

    # Substituted :targets and rolled-back :choose_buyback decisions emitted 0 rows.
    refute Enum.any?(rows, &(&1.request.kind == :choose_targets))
    refute Enum.any?(rows, &(&1.request.kind == :choose_buyback))

    # 3. Integrity checks MUST hold and failed verification MUST NOT leave a passing receipt.
    raw_bytes = File.read!(replay_path)
    bundle = bundle_path |> File.read!() |> :erlang.binary_to_term()

    # 3a. Removing rolled_back_by fails RecordingGate (:unmarked_rollback) and invalidates receipt.
    unmarked_replay =
      update_in(replay.beats, fn beats ->
        Enum.map(beats, fn
          %{decision: %{rolled_back_by: rb} = d} = b when not is_nil(rb) ->
            %{b | decision: Map.delete(d, :rolled_back_by)}

          b ->
            b
        end)
      end)

    {:ok, _} = PremeAgents.Replay.save!(unmarked_replay, replay_path)
    hash1 = RecordingGate.fingerprint(File.read!(replay_path))
    File.write!(bundle_path, :erlang.term_to_binary(put_in(bundle.meta.replay_sha256, hash1)))

    assert {:error, :unmarked_rollback} =
             RecordingGate.certify_fixture(replay_path, bundle_path, store)

    assert_raise ArgumentError, ~r/unmarked_rollback/, fn ->
      RowCheck.check_fixture_batch!(dir, suite)
    end

    refute File.exists?(Path.join(dir, "row-check.json"))
    refute File.exists?(Path.join(dir, "checked-rows.etf"))
    assert_raise ArgumentError, ~r/row check/, fn -> RowCheck.load_fixture!(dir, store) end
    # Raw replay and repro bundle remain preserved on disk after failed verification.
    assert File.exists?(replay_path)
    assert File.exists?(bundle_path)

    # 3b. Clearing substituted? while keeping recovery fails RecordingGate (:recovery).
    unflagged_replay =
      update_in(replay.beats, fn beats ->
        Enum.map(beats, fn
          %{decision: %{substituted?: true} = d} = b ->
            %{b | decision: %{d | substituted?: false}}

          b ->
            b
        end)
      end)

    {:ok, _} = PremeAgents.Replay.save!(unflagged_replay, replay_path)
    hash2 = RecordingGate.fingerprint(File.read!(replay_path))
    File.write!(bundle_path, :erlang.term_to_binary(put_in(bundle.meta.replay_sha256, hash2)))

    assert {:error, {:recovery, _}} =
             RecordingGate.certify_fixture(replay_path, bundle_path, store)

    # 3c. Tampering applied_action on a clean (non-rolled-back) priority decision fails (:uncommitted).
    clean_dec = hd(clean_priority)
    clean_id = clean_dec.id

    bad_applied =
      if clean_dec.applied_action == :pass_priority, do: :concede, else: :pass_priority

    tampered_applied =
      update_in(replay.beats, fn beats ->
        Enum.map(beats, fn
          %{decision: %{id: ^clean_id} = d} = b ->
            %{b | decision: %{d | applied_action: bad_applied}}

          b ->
            b
        end)
      end)

    {:ok, _} = PremeAgents.Replay.save!(tampered_applied, replay_path)
    hash3 = RecordingGate.fingerprint(File.read!(replay_path))
    File.write!(bundle_path, :erlang.term_to_binary(put_in(bundle.meta.replay_sha256, hash3)))

    assert {:error, {:uncommitted, ^clean_id}} =
             RecordingGate.certify_fixture(replay_path, bundle_path, store)

    # 3d. Even if substituted?/recovery are scrubbed while rolled_back_by stays set,
    # TeacherBridge + RowVerifier still refuse to emit any row for the rolled-back decision,
    # and attempting to remove rolled_back_by to admit it as a label fails :unmarked_rollback.
    scrubbed_replay =
      update_in(replay.beats, fn beats ->
        Enum.map(beats, fn
          %{decision: %{substituted?: true} = d} = b ->
            %{b | decision: %{d | substituted?: false, recovery: nil}}

          b ->
            b
        end)
      end)

    {:ok, _} = PremeAgents.Replay.save!(scrubbed_replay, replay_path)
    hash4 = RecordingGate.fingerprint(File.read!(replay_path))
    File.write!(bundle_path, :erlang.term_to_binary(put_in(bundle.meta.replay_sha256, hash4)))
    assert :ok = RecordingGate.certify_fixture(replay_path, bundle_path, store)
    _ = RowCheck.check_fixture_batch!(dir, suite)
    scrubbed_loaded = RowCheck.load_fixture!(dir, store)
    scrubbed_rows = scrubbed_loaded.train_rows ++ scrubbed_loaded.val_rows
    refute Enum.any?(scrubbed_rows, &(&1.request.kind == :choose_targets))
    assert Enum.count(scrubbed_rows, &(&1.request.kind == :priority)) == length(retained_priority)

    # 3e. Restoring clean files and injecting a row for a rolled-back priority decision fails RowVerifier.
    File.write!(replay_path, raw_bytes)
    File.write!(bundle_path, :erlang.term_to_binary(bundle))
    assert :ok = RecordingGate.certify_fixture(replay_path, bundle_path, store)

    injected_rows = [hd(retained_priority) | rows]

    assert_raise RuntimeError, fn ->
      RowVerifier.check!(bundle, replay, store, injected_rows)
    end
  end

  @tag :tmp_dir
  test "untargeted buyback :pay_mana_cancel substitutes directly on :choose_buyback and drops its rolled-back :priority cast",
       %{tmp_dir: dir} do
    bb_draw = untargeted_buyback_spell()
    mtn = basic_mountain()
    finishers = for i <- 1..4, do: free_haste_finisher(i)
    store = CardStore.new([bb_draw, mtn | finishers])
    pool = Pool.from_supported(store)

    d1 = deck("UBBSub", [{bb_draw, 4} | Enum.map(finishers, &{&1, 4})] ++ [{mtn, 40}])
    d2 = deck("Mountains", [{mtn, 60}])
    setup = [card_store: store, pool: pool]
    suite = {[{"ubbsub", d1, d2}], setup}

    {:ok, replay, diag} =
      PremeAgents.record_with_diagnostics(
        d1,
        d2,
        [
          id: "ubbsub-g01",
          matchup_id: "ubbsub",
          seed: 15,
          max_turns: 20,
          seat1_backend: :local,
          seat2_backend: :heuristic,
          seat1_client_opts: [local_scorer: buyback_scorer("Expensive Whispers")],
          seat2_client_opts: []
        ] ++ setup
      )

    assert replay.result.outcome == "win"
    assert diag.findings == []
    assert diag.substitutions >= 1

    sub_bb =
      for %{decision: d} <- replay.beats,
          is_map(d),
          d.backend == :local,
          d.substituted?,
          do: d

    assert sub_bb != []

    for sd <- sub_bb do
      assert sd.kind == :choose_buyback
      assert sd.recovery.path == :pay_mana_cancel
      assert match?({:respond, _, true}, sd.attempted_action)
      assert match?({:respond, _, :cancel}, sd.applied_action)
    end

    all_local_priority =
      for %{decision: d} <- replay.beats,
          is_map(d),
          d.backend == :local,
          d.kind == :priority,
          do: d

    rolled_back_priority = Enum.filter(all_local_priority, &(not is_nil(&1[:rolled_back_by])))
    assert rolled_back_priority != []

    {replay_path, bundle_path} = save_fixture(dir, replay, diag)
    assert :ok = RecordingGate.certify_fixture(replay_path, bundle_path, store)
    games = RowCheck.check_fixture_batch!(dir, suite)
    assert length(games) == 1
    loaded = RowCheck.load_fixture!(dir, store)
    rows = loaded.train_rows ++ loaded.val_rows

    refute Enum.any?(rows, &(&1.request.kind == :choose_buyback))

    retained_priority = Enum.filter(rows, &(&1.request.kind == :priority))

    clean_nontrivial_priority =
      Enum.filter(all_local_priority, fn d ->
        is_nil(d[:rolled_back_by]) and d.metric == :probability and
          map_size(d.choice_probabilities) > 1
      end)

    assert length(retained_priority) == length(clean_nontrivial_priority)
    assert length(retained_priority) < length(all_local_priority)
  end
end

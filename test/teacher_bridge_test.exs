defmodule PremeMl.TeacherBridgeTest do
  use ExUnit.Case, async: false

  alias Preme.{CardDefinition, CardStore, ManaCost, ModeSpec, TargetSpec}
  alias Preme.Deck.Pool
  alias Preme.Playtest.Reproducer
  alias PremeAgents.Decks.Deck
  alias PremeAgents.Replay
  alias PremeMl.NativeNN.TeacherBridge
  alias PremeMl.{RecordingGate, RowVerifier}

  defp aggressive_scorer(req) do
    answers =
      Map.new(req.questions, fn {key, q} ->
        ans =
          case q["type"] do
            "choice" ->
              criteria = q["criteria"]
              keys = criteria |> Map.keys() |> Enum.sort()

              pick =
                Enum.find(keys, &String.starts_with?(criteria[&1], "Play first")) ||
                  Enum.find(keys, &String.starts_with?(criteria[&1], "Play land")) ||
                  Enum.find(keys, &String.starts_with?(criteria[&1], "Cast")) ||
                  Enum.find(keys, &String.starts_with?(criteria[&1], "Attack")) ||
                  Enum.find(keys, &String.starts_with?(criteria[&1], "Do not block")) ||
                  hd(keys)

              %{"probabilities" => Map.new(keys, &{&1, if(&1 == pick, do: 1.0, else: 0.0)})}

            "noul" ->
              %{"noul" => 1.0}

            "score" ->
              %{"score" => 3.0}
          end

        {key, ans}
      end)

    {:ok, answers}
  end

  defp write_verified_replay(dir, name, replay, store_digest) do
    path = Path.join([dir, "replays", "#{name}.json.gz"])
    File.mkdir_p!(Path.dirname(path))
    {:ok, _} = Replay.save!(replay, path)
    sha = :crypto.hash(:sha256, File.read!(path)) |> Base.encode16(case: :lower)

    %{preme: [preme_rev | _], preme_agents: [agents_rev | _]} =
      RecordingGate.production_revisions()

    File.write!(
      path <> ".verification.json",
      Jason.encode!(%{
        version: RecordingGate.receipt_version(),
        status: "verified",
        build_check: :fixture,
        sha256: sha,
        store_digest: store_digest,
        provenance: %{
          "preme_rev" => preme_rev,
          "preme_dirty" => false,
          "preme_agents_rev" => agents_rev,
          "preme_agents_dirty" => false
        }
      })
    )

    path
  end

  defp synthetic_card_deck(id, name, cards) do
    %Deck{
      id: id,
      name: name,
      by: "Test",
      credit: "Test",
      category: :custom,
      cards: cards,
      total_cards: Enum.sum_by(cards, & &1.count)
    }
  end

  defp synthetic_bear_suite do
    {:ok, zero_cost} = ManaCost.parse("{0}")

    land = %CardDefinition{
      oracle_id: "tb-land",
      name: "Plain Field",
      layout: "normal",
      types: [:land],
      supertypes: [:basic],
      subtypes: ["Plains"],
      supported?: true
    }

    bears =
      for i <- 1..5 do
        %CardDefinition{
          oracle_id: "tb-bear-#{i}",
          name: "Fast Bear #{i}",
          layout: "normal",
          types: [:creature],
          mana_value: 0,
          mana_cost: zero_cost,
          power: 5,
          toughness: 2,
          abilities: [%{id: {:line, 1}, line: 1, kind: :keyword, keywords: [:haste]}],
          supported?: true
        }
      end

    bear_entries = Enum.map(bears, &%{card: &1.name, count: 4})
    deck = synthetic_card_deck("bears", "Bears", [%{card: land.name, count: 40} | bear_entries])
    {land, bears, bear_entries, deck, zero_cost}
  end

  defp record_clean_game(dir, extra \\ []) do
    {land, bears, _entries, deck, _zero_cost} = synthetic_bear_suite()
    store = CardStore.new([land | bears])
    pool = Pool.from_supported(store)
    setup = [card_store: store, pool: pool]

    {replay, diag} =
      Enum.find_value(1..20, fn seed ->
        {:ok, r, dg} =
          PremeAgents.record_with_diagnostics(
            deck,
            deck,
            [
              id: "bears-g#{seed}",
              matchup_id: "bears",
              seed: seed,
              max_turns: 40,
              max_steps: 1500,
              seat1_backend: :local,
              seat1_name: "LocalA",
              seat1_model: "local-a",
              seat1_client_opts: [local_scorer: &aggressive_scorer/1] ++ extra,
              seat2_backend: :local,
              seat2_name: "LocalB",
              seat2_model: "local-b",
              seat2_client_opts: [local_scorer: &aggressive_scorer/1]
            ] ++ setup
          )

        no_sub_decisions? =
          Enum.all?(r.beats, fn b ->
            not is_map(b.decision) or Map.get(b.decision, :sub_decisions, []) == []
          end)

        if r.result.outcome == "win" and is_binary(r.result.winner_player_id) and
             r.result.seat_stats["seat1"].fallbacks == 0 and
             r.result.seat_stats["seat2"].fallbacks == 0 and
             no_sub_decisions? do
          {r, dg}
        end
      end)

    assert replay != nil
    path = Path.join([dir, "replays", "#{replay.id}.json.gz"])
    File.mkdir_p!(Path.dirname(path))
    {:ok, _} = Replay.save!(replay, path)

    bundle =
      Reproducer.save_bundle(Path.join(dir, "repro"), diag.decks, diag, %{
        game_id: replay.id,
        matchup_id: replay.matchup_id,
        discovery_source: :game_first,
        card_store_digest: diag.card_store_digest,
        replay_sha256: RecordingGate.fingerprint(File.read!(path)),
        provenance: diag.provenance
      })

    assert :ok = RecordingGate.certify_fixture(path, bundle, setup[:card_store], replay)
    {path, bundle, replay, {[{"bears", deck, deck}], setup}, diag.card_store_digest}
  end

  @tag :tmp_dir
  test "per-seat replay settings including explicit false options survive recording, bridge, and row verification",
       %{tmp_dir: dir} do
    for opts <- [
          [temperature: 0.25],
          [combat_math?: false],
          [anti_vote_split?: false],
          [debias_margin: 1.1]
        ] do
      {path, bundle_path, replay, {_, setup} = suite, _} = record_clean_game(dir, opts)
      assert Map.take(replay.decision_options["seat1"], Keyword.keys(opts)) == Map.new(opts)
      assert replay.decision_options["seat1"] != replay.decision_options["seat2"]
      result = TeacherBridge.build_fixture(path, suite)
      assert result.status == :complete
      bundle = bundle_path |> File.read!() |> :erlang.binary_to_term()
      rows = result.train_rows ++ result.val_rows
      assert :ok = RowVerifier.check!(bundle, replay, setup[:card_store], rows)
    end
  end

  @tag :tmp_dir
  test "explicit false anti_vote_split? changes tied selection and verifies end to end, while smart_pass?: false is refused",
       %{tmp_dir: dir} do
    {land, bears, _entries, deck, _zero_cost} = synthetic_bear_suite()
    store = CardStore.new([land | bears])
    pool = Pool.from_supported(store)
    setup = [card_store: store, pool: pool]
    suite = {[{"bears", deck, deck}], setup}

    # On priority offers with >=3 options including Pass, split non-pass mass so pass (0.36)
    # wins raw argmax (anti_vote_split?: false) while anti_vote_split?: true picks best_other (0.34).
    tied_pass_scorer = fn req ->
      answers =
        Map.new(req.questions, fn {qk, q} ->
          ans =
            case {q["type"], req.kind} do
              {"choice", :priority} ->
                c = q["criteria"]
                ks = c |> Map.keys() |> Enum.sort()
                pass_k = Enum.find(ks, &String.starts_with?(c[&1], "Pass"))

                if pass_k != nil and length(ks) >= 3 do
                  [best_other | rest] = Enum.reject(ks, &(&1 == pass_k))
                  rest_each = if rest == [], do: 0.0, else: 0.30 / length(rest)

                  probs =
                    Map.new(ks, fn
                      ^pass_k -> {pass_k, 0.36}
                      ^best_other -> {best_other, 0.34}
                      k -> {k, rest_each}
                    end)

                  %{"probabilities" => probs}
                else
                  pick = Enum.find(ks, &String.starts_with?(c[&1], "Cast")) || hd(ks)
                  %{"probabilities" => Map.new(ks, &{&1, if(&1 == pick, do: 1.0, else: 0.0)})}
                end

              {"choice", _} ->
                c = q["criteria"]
                ks = c |> Map.keys() |> Enum.sort()

                pick =
                  Enum.find(ks, &String.starts_with?(c[&1], "Play first")) ||
                    Enum.find(ks, &String.starts_with?(c[&1], "Attack")) ||
                    Enum.find(ks, &String.starts_with?(c[&1], "Do not block")) ||
                    hd(ks)

                %{"probabilities" => Map.new(ks, &{&1, if(&1 == pick, do: 1.0, else: 0.0)})}

              {"noul", _} ->
                %{"noul" => 1.0}

              {"score", _} ->
                %{"score" => 3.0}
            end

          {qk, ans}
        end)

      {:ok, answers}
    end

    # Record identical seed with anti_vote_split?: false vs true on seat1.
    {:ok, r_false, d_false} =
      PremeAgents.record_with_diagnostics(
        deck,
        deck,
        [
          id: "avs-false-g1",
          matchup_id: "bears",
          seed: 7,
          max_turns: 30,
          max_steps: 1500,
          seat1_backend: :local,
          seat1_client_opts: [local_scorer: tied_pass_scorer, anti_vote_split?: false],
          seat2_backend: :heuristic
        ] ++ setup
      )

    {:ok, r_true, _d_true} =
      PremeAgents.record_with_diagnostics(
        deck,
        deck,
        [
          id: "avs-true-g1",
          matchup_id: "bears",
          seed: 7,
          max_turns: 30,
          max_steps: 1500,
          seat1_backend: :local,
          seat1_client_opts: [local_scorer: tied_pass_scorer, anti_vote_split?: true],
          seat2_backend: :heuristic
        ] ++ setup
      )

    assert r_false.result.outcome == "win"
    assert r_false.decision_options["seat1"].anti_vote_split? == false
    assert r_true.decision_options["seat1"].anti_vote_split? == true

    # Confirm explicit anti_vote_split?: false actually changed at least one priority action.
    s1_prio = fn r ->
      for %{decision: d} <- r.beats,
          is_map(d),
          d.player_id == "seat1",
          d.kind == :priority,
          do: d.applied_action
    end

    assert s1_prio.(r_false) != s1_prio.(r_true)

    path = Path.join([dir, "replays", "avs-false-g1.json.gz"])
    File.mkdir_p!(Path.dirname(path))
    {:ok, _} = Replay.save!(r_false, path)

    bundle_path =
      Reproducer.save_bundle(Path.join(dir, "repro-avs"), d_false.decks, d_false, %{
        game_id: r_false.id,
        matchup_id: r_false.matchup_id,
        discovery_source: :game_first,
        card_store_digest: d_false.card_store_digest,
        replay_sha256: RecordingGate.fingerprint(File.read!(path)),
        provenance: d_false.provenance
      })

    assert :ok = RecordingGate.certify_fixture(path, bundle_path, store, r_false)
    {:ok, loaded} = RecordingGate.load_fixture(path)
    assert loaded.decision_options["seat1"].anti_vote_split? == false

    out = TeacherBridge.build_fixture(path, suite)
    assert out.status == :complete
    rows = out.train_rows ++ out.val_rows
    assert rows != []
    bundle = bundle_path |> File.read!() |> :erlang.binary_to_term()
    assert :ok = RowVerifier.check!(bundle, loaded, store, rows)

    # Explicit recorder-level smart_pass?: false is flagged as unrecorded and refused by TeacherBridge.
    {:ok, r_no_sp} =
      PremeAgents.record(
        deck,
        deck,
        [
          id: "sp-false-g1",
          matchup_id: "bears",
          seed: 7,
          max_turns: 30,
          max_steps: 1500,
          smart_pass?: false,
          seat1_backend: :local,
          seat1_client_opts: [local_scorer: &aggressive_scorer/1],
          seat2_backend: :heuristic
        ] ++ setup
      )

    assert {"recorder", :smart_pass?} in r_no_sp.unrecorded_options
    sp_path = write_verified_replay(dir, "sp_false", r_no_sp, CardStore.snapshot_digest(store))
    sp_out = TeacherBridge.build_fixture(sp_path, suite)
    assert sp_out.status == {:unrecorded_option, "recorder", :smart_pass?}
    assert sp_out.train_rows == [] and sp_out.val_rows == []
  end

  test "temperature replay preserves the entire recorded distribution" do
    raw = %{"action" => %{"probabilities" => %{"a" => 0.17, "b" => 0.83}}}

    assert {:ok, ^raw} =
             TeacherBridge.replay_answers(
               %{temperature: 0.25, debias_margin: 0.0},
               %{answers: raw},
               "action",
               %{"probabilities" => %{"a" => 1.0, "b" => 0.0}}
             )
  end

  defp update_decision_at(replay, predicate, fun) do
    {beats_rev, updated?} =
      Enum.reduce(replay.beats, {[], false}, fn beat, {acc, done?} ->
        if not done? and is_map(beat.decision) and beat.decision.prompt_requests != [] and
             predicate.(beat.decision) do
          {[%{beat | decision: fun.(beat.decision)} | acc], true}
        else
          {[beat | acc], done?}
        end
      end)

    assert updated?, "expected to find matching decision in replay"
    %{replay | beats: Enum.reverse(beats_rev)}
  end

  defp drop_last_prompted_decision(replay) do
    idx =
      replay.beats
      |> Enum.with_index()
      |> Enum.filter(fn {b, _} -> is_map(b.decision) and b.decision.prompt_requests != [] end)
      |> List.last()
      |> elem(1)

    beats = List.update_at(replay.beats, idx, &%{&1 | decision: nil})
    %{replay | beats: beats}
  end

  @tag :tmp_dir
  test "accepts matching replay and rejects every mismatch kind with zero rows and visible reason",
       %{tmp_dir: dir} do
    {clean_path, _bundle_path, replay, suite, digest} = record_clean_game(dir)

    unknown = %{replay | seed: 31_000_001, matchup_id: "unknown"}
    p = write_verified_replay(dir, "unknown", unknown, digest)

    assert TeacherBridge.build_fixture(p, suite).status == :unknown_matchup

    bad = Map.put(replay, :unrecorded_options, [{"seat2", :deck_strategy}])
    p = write_verified_replay(dir, "seat-option", bad, digest)

    assert TeacherBridge.build_fixture(p, suite).status ==
             {:unrecorded_option, "seat2", :deck_strategy}

    {matches, setup} = suite
    store = setup[:card_store]
    bad_event = %{kind: :triggered, event: :unrecognized_test_event, id: {:line, 99}, line: 99}

    cards =
      Map.new(store.by_name, fn {name, c} ->
        {name, %{c | abilities: [bad_event | c.abilities]}}
      end)

    bad_store = %{store | by_name: cards}

    changed_path =
      write_verified_replay(dir, "trigger", replay, CardStore.snapshot_digest(bad_store))

    bad_out =
      TeacherBridge.build_fixture(
        changed_path,
        {matches, Keyword.put(setup, :card_store, bad_store)}
      )

    assert bad_out.status == {:unknown_trigger, ":unrecognized_test_event"}
    assert bad_out.train_rows ++ bad_out.val_rows == []

    # Sanity: clean certified replay extracts rows, reports :complete, and counts every decision/step
    clean_out = TeacherBridge.build_fixture(clean_path, suite)
    assert clean_out.status == :complete
    assert clean_out.train_rows ++ clean_out.val_rows != []

    assert clean_out.stats.decisions_total > 0

    assert clean_out.stats.rows_emitted ==
             length(clean_out.train_rows) + length(clean_out.val_rows)

    assert clean_out.stats.used_decisions + Enum.sum(Map.values(clean_out.stats.skipped)) ==
             clean_out.stats.decisions_total

    assert clean_out.stats.used_steps + Enum.sum(Map.values(clean_out.stats.skipped_steps)) ==
             clean_out.stats.steps_total

    assert clean_out.stats.skipped[{:unsupported_kind, :play_draw}] == 1

    # Mutate :play_draw (where heuristic fallback also chooses "Play first") so the old
    # throw-based TeacherBridge would silently fall back and still finish as :complete!
    first_choice = fn d -> d.kind == :play_draw end
    first_mulligan = fn d -> d.kind == :mulligan end

    cases = [
      {:kind, update_decision_at(replay, first_choice, &%{&1 | kind: :priority})},
      {:kind, update_decision_at(replay, first_choice, &%{&1 | player_id: "wrong-seat"})},
      {:metric, update_decision_at(replay, first_mulligan, &%{&1 | metric: :probability})},
      {:multi,
       update_decision_at(replay, first_choice, fn d ->
         [pr] = d.prompt_requests
         %{d | prompt_requests: [pr, pr]}
       end)},
      {:offered_actions,
       update_decision_at(replay, first_choice, fn d ->
         [pr] = d.prompt_requests
         %{d | prompt_requests: [%{pr | offered_actions: [{"bogus", :pass_priority}]}]}
       end)},
      {:questions,
       update_decision_at(replay, first_choice, fn d ->
         [pr] = d.prompt_requests
         [{qk, q}] = Map.to_list(pr.questions)
         bad_q = Map.put(q, "instructions", "MUTATED")
         %{d | prompt_requests: [%{pr | questions: %{qk => bad_q}}]}
       end)},
      {:observation,
       update_decision_at(replay, first_choice, fn d ->
         [pr] = d.prompt_requests
         %{d | prompt_requests: [%{pr | observation: pr.observation <> "\nDRIFT"}]}
       end)},
      {:missing_chosen_key,
       update_decision_at(replay, first_choice, &Map.delete(&1, :chosen_key))},
      {:unknown_chosen_key,
       update_decision_at(replay, first_choice, &Map.put(&1, :chosen_key, "nonexistent_key"))},
      {:missing_yes_answer,
       update_decision_at(replay, first_mulligan, &Map.delete(&1, :yes_answer))},
      {:extra, drop_last_prompted_decision(replay)},
      {:fallback, update_decision_at(replay, first_choice, &%{&1 | fallback?: true})},
      {:partial,
       %{
         replay
         | beats:
             replay.beats ++
               [
                 Enum.find(replay.beats, fn b ->
                   is_map(b.decision) and b.decision.prompt_requests != []
                 end)
               ]
       }},
      {:partial,
       put_in(
         replay,
         [:result, :winner_player_id],
         if(replay.result.winner_player_id == "seat1", do: "seat2", else: "seat1")
       )}
    ]

    for {{expected_reason, mutated}, idx} <- Enum.with_index(cases) do
      bad_path = write_verified_replay(dir, "mut_#{expected_reason}_#{idx}", mutated, digest)
      out = TeacherBridge.build_fixture(bad_path, suite)

      assert out.train_rows == [] and out.val_rows == [],
             "case #{idx} (#{inspect(expected_reason)}) should emit no rows"

      assert out.status != :complete

      assert out.status == expected_reason,
             "case #{idx}: expected %{#{inspect(expected_reason)} => 1}, got #{inspect(out.status)}"
    end
  end

  @tag :tmp_dir
  test "skips shared and scored prompts, rejects fallback and preserves exceptions",
       %{tmp_dir: dir} do
    {land, bears, bear_entries, bear_deck, zero_cost} = synthetic_bear_suite()

    # 1. Scry 4 sorcery triggers answer_partition -> 4 questions in req.questions -> :shared
    scry4 = %CardDefinition{
      oracle_id: "tb-scry4",
      name: "Deep Gaze",
      layout: "normal",
      types: [:sorcery],
      mana_value: 0,
      mana_cost: zero_cost,
      abilities: [
        %{
          id: {:line, 1},
          line: 1,
          kind: :spell,
          targets: [],
          text: "Scry 4.",
          effect: {:scry, :controller, 4}
        }
      ],
      supported?: true
    }

    # 2. Choose-2-of-3 modal sorcery triggers DecisionClient fallback_with_trace -> :fallback during replay
    modal2 = %CardDefinition{
      oracle_id: "tb-modal2",
      name: "Double Decree",
      layout: "normal",
      types: [:sorcery],
      mana_value: 0,
      mana_cost: zero_cost,
      abilities: [
        %{
          id: {:line, 1},
          line: 1,
          kind: :spell,
          targets: [],
          text: "Choose two — Gain 1 life; or Gain 2 life; or Gain 3 life.",
          modes: [
            %ModeSpec{
              id: 1,
              label: "Gain 1 life",
              targets: [],
              effect: {:change_life, :gain, :controller, 1}
            },
            %ModeSpec{
              id: 2,
              label: "Gain 2 life",
              targets: [],
              effect: {:change_life, :gain, :controller, 2}
            },
            %ModeSpec{
              id: 3,
              label: "Gain 3 life",
              targets: [],
              effect: {:change_life, :gain, :controller, 3}
            }
          ],
          mode_count: 2,
          allow_repeat_modes?: false
        }
      ],
      supported?: true
    }

    # 3. Up-to-2-target sorceries with 1 creature on board trigger pick_targets_by_score (1 "score" question) -> :other
    up_to_twos =
      for i <- 1..4 do
        %CardDefinition{
          oracle_id: "tb-up2-#{i}",
          name: "Twin Touch #{i}",
          layout: "normal",
          types: [:sorcery],
          mana_value: 0,
          mana_cost: zero_cost,
          abilities: [
            %{
              id: {:line, 1},
              line: 1,
              kind: :spell,
              targets: [
                %TargetSpec{
                  id: :t1,
                  filter: {:and, [:permanent, {:type, :creature}]},
                  count: {:up_to, 2}
                }
              ],
              text: "Choose up to two target creatures.",
              effect: {:change_life, :gain, :controller, 1}
            }
          ],
          supported?: true
        }
      end

    store = CardStore.new([land, scry4, modal2 | bears ++ up_to_twos])
    pool = Pool.from_supported(store)
    setup = [card_store: store, pool: pool]
    digest = CardStore.snapshot_digest(store)

    pick_cast_scorer = fn card_name ->
      fn req ->
        answers =
          Map.new(req.questions, fn {key, q} ->
            ans =
              case q["type"] do
                "choice" ->
                  criteria = q["criteria"]
                  keys = criteria |> Map.keys() |> Enum.sort()

                  pick =
                    Enum.find(keys, &String.starts_with?(criteria[&1], "Play first")) ||
                      Enum.find(keys, fn k -> String.contains?(criteria[k], card_name) end) ||
                      Enum.find(keys, fn k -> String.starts_with?(criteria[k], "Cast") end) ||
                      Enum.find(keys, fn k -> String.starts_with?(criteria[k], "Attack") end) ||
                      Enum.find(keys, fn k -> String.starts_with?(criteria[k], "Do not block") end) ||
                      hd(keys)

                  %{"probabilities" => Map.new(keys, &{&1, if(&1 == pick, do: 1.0, else: 0.0)})}

                "noul" ->
                  %{"noul" => 1.0}

                "score" ->
                  %{"score" => 3.0}
              end

            {key, ans}
          end)

        {:ok, answers}
      end
    end

    # --- :shared ---
    scry_deck =
      synthetic_card_deck(
        "scry",
        "Scry",
        [%{card: scry4.name, count: 4}, %{card: land.name, count: 36} | bear_entries]
      )

    {:ok, scry_replay} =
      Enum.find_value(1..20, fn seed ->
        {:ok, r} =
          PremeAgents.record(
            scry_deck,
            bear_deck,
            [
              id: "scry-g#{seed}",
              matchup_id: "scry-match",
              seed: seed,
              max_turns: 40,
              max_steps: 1500,
              seat1_backend: :local,
              seat1_client_opts: [local_scorer: pick_cast_scorer.(scry4.name)],
              seat2_backend: :local,
              seat2_client_opts: [local_scorer: &aggressive_scorer/1]
            ] ++ setup
          )

        if r.result.outcome == "win" and
             Enum.any?(r.beats, &(&1.decision && &1.decision.kind == :scry)) do
          {:ok, r}
        end
      end)

    scry_path = write_verified_replay(dir, "scry_shared", scry_replay, digest)

    scry_out =
      TeacherBridge.build_fixture(scry_path, {[{"scry-match", scry_deck, bear_deck}], setup})

    assert scry_out.status == :complete
    assert Map.fetch!(scry_out.stats.skipped, :shared) >= 1

    for reason <- [:questions, :observation] do
      changed =
        update_decision_at(scry_replay, &(&1.kind == :scry), fn d ->
          [pr] = d.prompt_requests

          bad =
            case reason do
              :questions ->
                Map.update!(pr, :questions, fn qs ->
                  key = hd(Map.keys(qs))
                  put_in(qs, [key, "instructions"], "drift")
                end)

              :observation ->
                Map.update!(pr, :observation, &(&1 <> " drift"))
            end

          %{d | prompt_requests: [bad]}
        end)

      path = write_verified_replay(dir, "skipped_#{reason}", changed, digest)

      out =
        TeacherBridge.build_fixture(path, {[{"scry-match", scry_deck, bear_deck}], setup})

      assert out.status == reason
      assert out.train_rows ++ out.val_rows == []
    end

    # --- successful choose-two modal behavior (D7 handles multi-mode via ask_choice with 0 fallbacks) ---
    modal_deck =
      synthetic_card_deck(
        "modal",
        "Modal",
        [%{card: modal2.name, count: 4}, %{card: land.name, count: 36} | bear_entries]
      )

    {modal_replay, modal_diag} =
      Enum.find_value(1..20, fn seed ->
        {:ok, r, dg} =
          PremeAgents.record_with_diagnostics(
            modal_deck,
            bear_deck,
            [
              id: "modal-g#{seed}",
              matchup_id: "modal-match",
              seed: seed,
              max_turns: 40,
              max_steps: 1500,
              seat1_backend: :local,
              seat1_client_opts: [local_scorer: pick_cast_scorer.(modal2.name)],
              seat2_backend: :local,
              seat2_client_opts: [local_scorer: &aggressive_scorer/1]
            ] ++ setup
          )

        has_choose_two? =
          Enum.any?(r.beats, fn b ->
            d = b.decision
            is_map(d) and d.kind == :modes and d.fallback? == false and d.prompt_requests != []
          end)

        if r.result.outcome == "win" and
             r.result.seat_stats["seat1"].fallbacks == 0 and
             r.result.seat_stats["seat2"].fallbacks == 0 and
             has_choose_two? do
          {r, dg}
        end
      end)

    assert modal_replay != nil
    modal_path = Path.join([dir, "replays", "#{modal_replay.id}.json.gz"])
    File.mkdir_p!(Path.dirname(modal_path))
    {:ok, _} = Replay.save!(modal_replay, modal_path)

    modal_bundle_path =
      Reproducer.save_bundle(Path.join(dir, "repro-modal"), modal_diag.decks, modal_diag, %{
        game_id: modal_replay.id,
        matchup_id: modal_replay.matchup_id,
        discovery_source: :game_first,
        card_store_digest: modal_diag.card_store_digest,
        replay_sha256: RecordingGate.fingerprint(File.read!(modal_path)),
        provenance: modal_diag.provenance
      })

    assert :ok = RecordingGate.certify_fixture(modal_path, modal_bundle_path, store, modal_replay)

    modal_out =
      TeacherBridge.build_fixture(modal_path, {[{"modal-match", modal_deck, bear_deck}], setup})

    assert modal_out.status == :complete
    assert Map.get(modal_out.stats.skipped, {:unsupported_kind, :modes}, 0) >= 1
    modal_rows = modal_out.train_rows ++ modal_out.val_rows
    assert modal_rows != []
    modal_bundle = modal_bundle_path |> File.read!() |> :erlang.binary_to_term()
    assert :ok = RowVerifier.check!(modal_bundle, modal_replay, store, modal_rows)

    # --- genuine D7 limited-search fallbacks (14-only incomplete singleton and 30-only empty menu cancel) ---
    free_alt = %{id: {:line, 1}, line: 1, kind: :alternative_cost, cost: [{:mana, %{}}]}

    giant_battery = %CardDefinition{
      oracle_id: "tb-ls-battery",
      name: "Giant Battery",
      layout: "normal",
      types: [:artifact],
      mana_value: 0,
      mana_cost: zero_cost,
      abilities: [
        %{
          id: {:line, 1},
          line: 1,
          kind: :activated,
          mana_ability?: true,
          source_zones: [:battlefield],
          cost: [:tap],
          effect: {:add_mana, :C, 30},
          text: "{T}: Add 30 {C}."
        }
      ],
      supported?: true
    }

    mv14_free = %CardDefinition{
      oracle_id: "tb-ls-mv14",
      name: "Free Fourteen Target",
      layout: "normal",
      types: [:creature],
      subtypes: ["Relic"],
      mana_value: 14,
      mana_cost: %{generic: 14},
      power: 1,
      toughness: 1,
      abilities: [free_alt],
      supported?: true
    }

    mv30_free = %CardDefinition{
      oracle_id: "tb-ls-mv30",
      name: "Free Thirty Target",
      layout: "normal",
      types: [:creature],
      subtypes: ["Relic"],
      mana_value: 30,
      mana_cost: %{generic: 30},
      power: 1,
      toughness: 1,
      abilities: [free_alt],
      supported?: true
    }

    exact_mv_blast = %CardDefinition{
      oracle_id: "tb-ls-blast",
      name: "Exact MV Blast",
      layout: "normal",
      types: [:sorcery],
      mana_value: 0,
      mana_cost: %{X: 1},
      abilities: [
        %{
          id: {:line, 1},
          line: 1,
          kind: :spell,
          targets: [
            %TargetSpec{
              id: :t1,
              filter: {:and, [{:type, :creature}, {:subtype, "Relic"}, {:mana_value_eq, :x}]},
              count: 1
            }
          ],
          effect: {:destroy, {:slot, :t1}}
        }
      ],
      supported?: true
    }

    ls_store = CardStore.new([land, giant_battery, mv14_free, mv30_free, exact_mv_blast | bears])
    ls_pool = Pool.from_supported(ls_store)
    ls_setup = [card_store: ls_store, pool: ls_pool]

    for {case_tag, target_card, expected_reason, expect_cancel?} <- [
          {"ls14", mv14_free, "limited_search_incomplete_singleton", false},
          {"ls30", mv30_free, "limited_search_empty_menu_cancel", true}
        ] do
      ls_deck =
        synthetic_card_deck(
          case_tag,
          case_tag,
          [
            %{card: giant_battery.name, count: 4},
            %{card: exact_mv_blast.name, count: 4},
            %{card: target_card.name, count: 4},
            %{card: land.name, count: 28} | bear_entries
          ]
        )

      ls_scorer = fn req ->
        answers =
          Map.new(req.questions, fn {qk, q} ->
            ans =
              case q["type"] do
                "choice" ->
                  crit = q["criteria"]
                  ks = crit |> Map.keys() |> Enum.sort()
                  bf_names = MapSet.new(req.proj.battlefield, & &1.name)

                  pick =
                    cond do
                      req.kind == :priority ->
                        Enum.find(
                          ks,
                          &(crit[&1] =~ "Giant Battery" and
                              not MapSet.member?(bf_names, "Giant Battery"))
                        ) ||
                          Enum.find(
                            ks,
                            &(crit[&1] =~ target_card.name and
                                not MapSet.member?(bf_names, target_card.name))
                          ) ||
                          if(
                            MapSet.member?(bf_names, "Giant Battery") and
                              MapSet.member?(bf_names, target_card.name),
                            do: Enum.find(ks, &(crit[&1] =~ "Exact MV Blast")),
                            else: nil
                          ) ||
                          Enum.find(ks, &String.starts_with?(crit[&1], "Cast")) ||
                          Enum.find(ks, &String.starts_with?(crit[&1], "Pass")) ||
                          hd(ks)

                      true ->
                        Enum.find(
                          ks,
                          &(crit[&1] =~ ~r/Play first|Attack|Do not block|Free/i)
                        ) || hd(ks)
                    end

                  %{"probabilities" => Map.new(ks, &{&1, if(&1 == pick, do: 1.0, else: 0.0)})}

                "noul" ->
                  %{"noul" => 1.0}

                "score" ->
                  %{"score" => 3.0}
              end

            {qk, ans}
          end)

        {:ok, answers}
      end

      {ls_replay, ls_diag, x_beat} =
        Enum.find_value(1..40, fn seed ->
          {:ok, r, dg} =
            PremeAgents.record_with_diagnostics(
              ls_deck,
              bear_deck,
              [
                id: "#{case_tag}-g#{seed}",
                matchup_id: "#{case_tag}-match",
                seed: seed,
                max_turns: 40,
                max_steps: 1500,
                seat1_backend: :local,
                seat1_client_opts: [local_scorer: ls_scorer],
                seat2_backend: :heuristic
              ] ++ ls_setup
            )

          xb =
            Enum.find(r.beats, fn b ->
              is_map(b.decision) and b.decision.kind == :choose_x and
                b.decision.fallback? == true and
                is_binary(b.decision.fallback_reason) and
                String.contains?(b.decision.fallback_reason, expected_reason)
            end)

          if r.result.outcome == "win" and xb != nil, do: {r, dg, xb}
        end)

      assert ls_replay != nil, "expected decisive game hitting #{expected_reason}"
      assert ls_replay.result.seat_stats["seat1"].fallbacks >= 1

      if expect_cancel? do
        assert match?({:respond, _, :cancel}, x_beat.decision.attempted_action)
        assert match?({:respond, _, :cancel}, x_beat.decision.applied_action)
        assert is_integer(x_beat.decision[:rolled_back_by])
      end

      ls_path = Path.join([dir, "replays", "#{ls_replay.id}.json.gz"])
      File.mkdir_p!(Path.dirname(ls_path))
      {:ok, _} = Replay.save!(ls_replay, ls_path)

      ls_bundle_path =
        Reproducer.save_bundle(Path.join(dir, "repro-#{case_tag}"), ls_diag.decks, ls_diag, %{
          game_id: ls_replay.id,
          matchup_id: ls_replay.matchup_id,
          discovery_source: :game_first,
          card_store_digest: ls_diag.card_store_digest,
          replay_sha256: RecordingGate.fingerprint(File.read!(ls_path)),
          provenance: ls_diag.provenance
        })

      # RecordingGate verifies attempt attribution & rollback markers on the authentic bundle,
      # while TeacherBridge refuses the game cleanly as :fallback with zero emitted rows.
      assert :ok = RecordingGate.certify_fixture(ls_path, ls_bundle_path, ls_store, ls_replay)

      ls_out =
        TeacherBridge.build_fixture(
          ls_path,
          {[{"#{case_tag}-match", ls_deck, bear_deck}], ls_setup}
        )

      assert ls_out.train_rows == [] and ls_out.val_rows == []
      assert ls_out.status == :fallback
    end

    # --- :other (single "score" question when 1 creature is on battlefield for up-to-2 targets) ---
    up2_entries = Enum.map(up_to_twos, &%{card: &1.name, count: 4})

    up2_deck =
      synthetic_card_deck(
        "up2",
        "Up2",
        [%{card: land.name, count: 24} | bear_entries ++ up2_entries]
      )

    up2_scorer = fn req ->
      answers =
        Map.new(req.questions, fn {key, q} ->
          ans =
            case q["type"] do
              "choice" ->
                criteria = q["criteria"]
                keys = criteria |> Map.keys() |> Enum.sort()

                bf_creatures =
                  Enum.count(req.proj.battlefield, &(:creature in (&1[:types] || [])))

                pick =
                  cond do
                    Enum.any?(keys, &String.starts_with?(criteria[&1], "Play first")) ->
                      Enum.find(keys, &String.starts_with?(criteria[&1], "Play first"))

                    bf_creatures == 0 ->
                      Enum.find(keys, &String.contains?(criteria[&1], "Fast Bear")) || hd(keys)

                    bf_creatures == 1 ->
                      Enum.find(keys, &String.contains?(criteria[&1], "Twin Touch")) ||
                        Enum.find(keys, &String.starts_with?(criteria[&1], "Attack")) ||
                        Enum.find(keys, &String.starts_with?(criteria[&1], "Pass")) ||
                        hd(keys)

                    true ->
                      Enum.find(keys, &String.starts_with?(criteria[&1], "Cast")) ||
                        Enum.find(keys, &String.starts_with?(criteria[&1], "Attack")) ||
                        Enum.find(keys, &String.starts_with?(criteria[&1], "Do not block")) ||
                        hd(keys)
                  end

                %{"probabilities" => Map.new(keys, &{&1, if(&1 == pick, do: 1.0, else: 0.0)})}

              "noul" ->
                %{"noul" => 1.0}

              "score" ->
                %{"score" => 3.0}
            end

          {key, ans}
        end)

      {:ok, answers}
    end

    {:ok, up2_replay} =
      Enum.find_value(1..20, fn seed ->
        {:ok, r} =
          PremeAgents.record(
            up2_deck,
            bear_deck,
            [
              id: "up2-g#{seed}",
              matchup_id: "up2-match",
              seed: seed,
              max_turns: 40,
              max_steps: 1500,
              seat1_backend: :local,
              seat1_client_opts: [local_scorer: up2_scorer],
              seat2_backend: :local,
              seat2_client_opts: [local_scorer: &aggressive_scorer/1]
            ] ++ setup
          )

        has_single_score_target? =
          Enum.any?(r.beats, fn b ->
            d = b.decision

            is_map(d) and d.kind == :targets and d.metric == :score and
              match?([%{questions: qs}] when map_size(qs) == 1, d.prompt_requests)
          end)

        if r.result.outcome == "win" and has_single_score_target?, do: {:ok, r}
      end)

    # pick_targets_by_score now emits req.kind == :targets (matching d.kind), so build_replay_answer hits :other directly.
    up2_path = write_verified_replay(dir, "up2_other", up2_replay, digest)

    up2_out =
      TeacherBridge.build_fixture(up2_path, {[{"up2-match", up2_deck, bear_deck}], setup})

    assert up2_out.status == :complete
    assert Map.fetch!(up2_out.stats.skipped, :score) >= 1

    # --- :exception preserves exception struct and message ---
    exc_out =
      TeacherBridge.build_fixture(
        scry_path,
        {[{"scry-match", scry_deck, bear_deck}], Keyword.delete(setup, :pool)}
      )

    assert exc_out.train_rows == [] and exc_out.val_rows == []
    status_key = exc_out.status
    assert {:exception, KeyError, exc_msg} = status_key
    assert is_binary(exc_msg) and exc_msg =~ "pool"
  end

  @tag :tmp_dir
  test "TeacherBridge counts every skipped decision with explicit reason",
       %{tmp_dir: dir} do
    {_clean_path, _bundle_path, replay, suite, digest} = record_clean_game(dir)

    # Mark one priority decision as rolled_back, another as substituted, and strip prob from one mulligan
    m_replay =
      replay
      |> update_decision_at(&(&1.kind == :priority), &Map.put(&1, :rolled_back_by, 999))
      |> update_decision_at(
        &(&1.kind == :priority and is_nil(Map.get(&1, :rolled_back_by))),
        &Map.put(&1, :substituted?, true)
      )
      |> update_decision_at(
        &(&1.kind == :mulligan),
        &Map.put(&1, :yes_prob, nil)
      )

    mod_path = write_verified_replay(dir, "skip_reasons", m_replay, digest)
    out = TeacherBridge.build_fixture(mod_path, suite)

    assert out.status == :complete
    assert out.stats.skipped[{:unsupported_kind, :play_draw}] == 1
    assert out.stats.skipped[:rolled_back] == 1
    assert out.stats.skipped[:substituted] == 1
    assert out.stats.skipped[:missing_yes_probability] == 1

    assert out.stats.used_decisions + Enum.sum(Map.values(out.stats.skipped)) ==
             out.stats.decisions_total

    assert out.stats.used_steps + Enum.sum(Map.values(out.stats.skipped_steps)) ==
             out.stats.steps_total
  end
end

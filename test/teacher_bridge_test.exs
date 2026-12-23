defmodule PremeMl.TeacherBridgeTest do
  use ExUnit.Case, async: false

  alias Preme.{CardDefinition, CardStore, ManaCost, ModeSpec, TargetSpec}
  alias Preme.Deck.Pool
  alias Preme.Playtest.Reproducer
  alias PremeAgents.Decks.Deck
  alias PremeAgents.Replay
  alias PremeMl.NativeNN.TeacherBridge
  alias PremeMl.RecordingGate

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
    %{preme: [preme_rev | _], preme_agents: [agents_rev | _]} = RecordingGate.approved_revisions()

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
    {path, replay, {[{"bears", deck, deck}], setup}, diag.card_store_digest}
  end

  @tag :tmp_dir
  test "per-seat replay settings survive recording", %{tmp_dir: dir} do
    for opts <- [[temperature: 0.25], [combat_math?: false], [debias_margin: 1.1]] do
      {path, replay, setup, _} = record_clean_game(dir, opts)
      assert Map.take(replay.decision_options["seat1"], Keyword.keys(opts)) == Map.new(opts)
      assert replay.decision_options["seat1"] != replay.decision_options["seat2"]
      result = TeacherBridge.build_fixture([path], setup, log?: false)
      assert result.status_counts == %{complete: 1}
    end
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
    {clean_path, replay, suite, digest} = record_clean_game(dir)

    unknown = %{replay | seed: 31_000_001, matchup_id: "unknown"}
    p = write_verified_replay(dir, "unknown", unknown, digest)

    assert TeacherBridge.build_fixture([p], suite, log?: false).status_counts == %{
             unknown_matchup: 1
           }

    bad = Map.put(replay, :unrecorded_options, [{"seat2", :deck_strategy}])
    p = write_verified_replay(dir, "seat-option", bad, digest)

    assert TeacherBridge.build_fixture([p], suite, log?: false).status_counts == %{
             {:unrecorded_option, "seat2", :deck_strategy} => 1
           }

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
        [changed_path],
        {matches, Keyword.put(setup, :card_store, bad_store)},
        log?: false
      )

    assert bad_out.status_counts == %{{:unknown_trigger, ":unrecognized_test_event"} => 1}
    assert bad_out.train_rows ++ bad_out.val_rows == []

    # Sanity: clean certified replay extracts rows, reports :complete, and counts every decision/step
    clean_out = TeacherBridge.build_fixture([clean_path], suite, max_concurrency: 1)
    assert clean_out.status_counts == %{complete: 1}
    assert clean_out.games_total == 1
    assert clean_out.games_complete == 1
    assert clean_out.train_rows ++ clean_out.val_rows != []
    assert clean_out.skipped == clean_out.stats.skipped
    assert clean_out.stats.decisions_total > 0

    assert clean_out.stats.rows_emitted ==
             length(clean_out.train_rows) + length(clean_out.val_rows)

    assert clean_out.stats.used_decisions + Enum.sum(Map.values(clean_out.stats.skipped)) ==
             clean_out.stats.decisions_total

    assert clean_out.stats.used_steps + Enum.sum(Map.values(clean_out.stats.skipped_steps)) ==
             clean_out.stats.steps_total

    assert clean_out.skipped[{:unsupported_kind, :play_draw}] == 1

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
      out = TeacherBridge.build_fixture([bad_path], suite, max_concurrency: 1)

      assert out.train_rows == [] and out.val_rows == [],
             "case #{idx} (#{inspect(expected_reason)}) should emit no rows"

      assert out.games_complete == 0

      assert out.status_counts == %{expected_reason => 1},
             "case #{idx}: expected %{#{inspect(expected_reason)} => 1}, got #{inspect(out.status_counts)}"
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
      TeacherBridge.build_fixture([scry_path], {[{"scry-match", scry_deck, bear_deck}], setup},
        max_concurrency: 1
      )

    assert scry_out.status_counts == %{complete: 1}
    assert Map.fetch!(scry_out.skipped, :shared) >= 1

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
        TeacherBridge.build_fixture([path], {[{"scry-match", scry_deck, bear_deck}], setup},
          log?: false
        )

      assert out.status_counts == %{reason => 1}
      assert out.train_rows ++ out.val_rows == []
    end

    # --- :fallback during replay (modal2 triggers DecisionClient fallback_with_trace) ---
    modal_deck =
      synthetic_card_deck(
        "modal",
        "Modal",
        [%{card: modal2.name, count: 4}, %{card: land.name, count: 36} | bear_entries]
      )

    {:ok, modal_replay} =
      Enum.find_value(1..20, fn seed ->
        {:ok, r} =
          PremeAgents.record(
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

        if r.result.outcome == "win" and r.result.seat_stats["seat1"].fallbacks > 0 do
          {:ok, r}
        end
      end)

    modal_path = write_verified_replay(dir, "modal_fallback", modal_replay, digest)

    modal_out =
      TeacherBridge.build_fixture(
        [modal_path],
        {[{"modal-match", modal_deck, bear_deck}], setup},
        max_concurrency: 1
      )

    assert modal_out.train_rows == [] and modal_out.val_rows == []
    assert modal_out.status_counts == %{fallback: 1}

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
      TeacherBridge.build_fixture([up2_path], {[{"up2-match", up2_deck, bear_deck}], setup},
        max_concurrency: 1
      )

    assert up2_out.status_counts == %{complete: 1}
    assert Map.fetch!(up2_out.skipped, :score) >= 1

    # --- :exception preserves exception struct and message ---
    exc_out =
      TeacherBridge.build_fixture(
        [scry_path],
        {[{"scry-match", scry_deck, bear_deck}], Keyword.delete(setup, :pool)},
        max_concurrency: 1
      )

    assert exc_out.train_rows == [] and exc_out.val_rows == []
    assert [{status_key, 1}] = Map.to_list(exc_out.status_counts)
    assert {:exception, KeyError, exc_msg} = status_key
    assert is_binary(exc_msg) and exc_msg =~ "pool"
  end

  @tag :tmp_dir
  test "TeacherBridge counts every skipped decision with explicit reason and includes timed-out games in games_total",
       %{tmp_dir: dir} do
    {clean_path, replay, suite, digest} = record_clean_game(dir)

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
    out = TeacherBridge.build_fixture([mod_path], suite, max_concurrency: 1)

    assert out.status_counts == %{complete: 1}
    assert out.games_total == 1
    assert out.games_complete == 1
    assert out.skipped[{:unsupported_kind, :play_draw}] == 1
    assert out.skipped[:rolled_back] == 1
    assert out.skipped[:substituted] == 1
    assert out.skipped[:missing_yes_probability] == 1

    assert out.stats.used_decisions + Enum.sum(Map.values(out.stats.skipped)) ==
             out.stats.decisions_total

    assert out.stats.used_steps + Enum.sum(Map.values(out.stats.skipped_steps)) ==
             out.stats.steps_total

    # Timed-out task MUST be counted in games_total and status_counts
    timed_out =
      TeacherBridge.build_fixture([clean_path], suite,
        max_concurrency: 1,
        timeout_ms: 1
      )

    assert timed_out.games_total == 1
    assert timed_out.games_complete == 0
    assert timed_out.status_counts == %{{:task_exit, :timeout} => 1}
    assert timed_out.games_total == Enum.sum(Map.values(timed_out.status_counts))

    # Mixed readable rejected + unreadable rejected prints rejected_decisions>=N (1/2 games)
    bad_path = Path.join(dir, "missing_ver.json.gz")
    File.write!(bad_path, "not gzip")

    mixed_out =
      TeacherBridge.build_fixture([clean_path, bad_path], suite,
        max_concurrency: 1,
        log?: false
      )

    # Corrupt clean_path replay for rejection count test: check format_bridge_stats directly with 1 known + 1 unknown rejected
    stats_line =
      TeacherBridge.format_bridge_stats(%{
        games_total: 2,
        games_complete: 0,
        train_rows: [],
        val_rows: [],
        status_counts: %{{:task_exit, :timeout} => 1, :kind => 1},
        stats: %{
          decisions_total: 0,
          used_decisions: 0,
          skipped: %{},
          steps_total: 0,
          used_steps: 0,
          skipped_steps: %{},
          rows_emitted: 0,
          rejected_decisions: 15,
          rejected_games_with_decision_count: 1
        }
      })

    assert mixed_out.games_total == 2
    assert stats_line =~ "rejected_decisions>=15 (1/2 games)"
  end
end

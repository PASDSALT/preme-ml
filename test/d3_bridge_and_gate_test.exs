defmodule PremeMl.D3BridgeAndGateTest do
  use ExUnit.Case, async: false

  alias Preme.{CardDefinition, CardStore, ManaCost, TargetSpec}
  alias Preme.Deck.Pool
  alias Preme.Playtest.Reproducer
  alias PremeAgents.Decks.Deck
  alias PremeAgents.Replay
  alias PremeMl.{RecordingGate}
  alias PremeMl.NativeNN.TeacherBridge

  test "production revision allowlists are exact, paired, and fail closed on mixed or unknown revisions" do
    p9 = "0066cfe81338ca49f0c827964665d5373c7aa50b"
    d7 = "ebfc7764b54188cdb6f6fc7d543c74e40f80f581"
    p6 = "3278bf9082d850bebc86ecd7774ebfe9dd800f2e"
    d6 = "6c6f3777160bae4eb7ed0798bef1f12e64463450"

    assert RecordingGate.approved_revision_pairs() == [{p9, d7}, {p6, d6}]

    assert RecordingGate.production_revisions() == %{
             preme: [p9, p6],
             preme_agents: [d7, d6]
           }

    for {preme_rev, agents_rev} <- [{p9, d7}, {p6, d6}] do
      assert :ok =
               RecordingGate.check_provenance(%{
                 preme_rev: preme_rev,
                 preme_dirty?: false,
                 preme_agents_rev: agents_rev,
                 preme_agents_dirty?: false
               })
    end

    for {preme_rev, agents_rev} <- [{p9, d6}, {p6, d7}] do
      assert {:error, {:unapproved_revision_pair, ^preme_rev, ^agents_rev}} =
               RecordingGate.check_provenance(%{
                 preme_rev: preme_rev,
                 preme_dirty?: false,
                 preme_agents_rev: agents_rev,
                 preme_agents_dirty?: false
               })
    end
  end

  test "yes and keep probabilities follow native action order for each viewer" do
    {:ok, state, _} =
      Preme.Engine.from_setup(%{turn_order: [:a, :b], players: %{a: %{}, b: %{}}, seed: 5})

    for {pid, p, chosen} <- [{:a, 0.8125, true}, {:b, 0.25, false}],
        {kind, actions, probs, answer} <- [
          {:mulligan, [:keep, :mulligan], [p, 1 - p], if(chosen, do: :keep, else: :mulligan)},
          {:confirm_may, [false, true], [1 - p, p], chosen}
        ] do
      req = %{kind: kind, proj: Preme.Projection.for_player(state, pid)}

      assert {:ok, [row]} =
               TeacherBridge.convert_decision(
                 req,
                 %{backend: :local, yes_prob: p},
                 chosen,
                 CardStore.new([]),
                 1.0
               )

      assert row.request.actions == actions
      assert row.probabilities == probs
      assert row.answer == answer
      assert Enum.at(actions, row.selected) == answer
    end
  end

  defp synthetic_deck(id, name, cards) do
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

  defp certify_game!(dir, replay, diag, store) do
    path = Path.join([dir, "replays", "#{replay.id}.json.gz"])
    File.mkdir_p!(Path.dirname(path))
    {:ok, _} = Replay.save!(replay, path)

    bundle =
      Reproducer.save_bundle(Path.join([dir, "repro", replay.id]), diag.decks, diag, %{
        game_id: replay.id,
        matchup_id: replay.matchup_id,
        discovery_source: :game_first,
        card_store_digest: diag.card_store_digest,
        replay_sha256: RecordingGate.fingerprint(File.read!(path)),
        provenance: diag.provenance
      })

    assert :ok = RecordingGate.certify_fixture(path, bundle, store, replay)
    {path, bundle}
  end

  defp write_receipt!(path, replay, store_digest, overrides \\ %{}) do
    File.mkdir_p!(Path.dirname(path))
    {:ok, _} = Replay.save!(replay, path)
    sha = :crypto.hash(:sha256, File.read!(path)) |> Base.encode16(case: :lower)

    %{preme: [preme_rev | _], preme_agents: [agents_rev | _]} =
      RecordingGate.production_revisions()

    base = %{
      "version" => RecordingGate.receipt_version(),
      "status" => "verified",
      "build_check" => "fixture",
      "sha256" => sha,
      "store_digest" => store_digest,
      "provenance" => %{
        "preme_rev" => preme_rev,
        "preme_dirty" => false,
        "preme_agents_rev" => agents_rev,
        "preme_agents_dirty" => false
      }
    }

    File.write!(path <> ".verification.json", Jason.encode!(Map.merge(base, overrides)))
    path
  end

  @tag :tmp_dir
  test "TeacherBridge replays heuristic vs local seats cleanly and emits rows only for the teacher seat",
       %{tmp_dir: dir} do
    {:ok, zero_cost} = ManaCost.parse("{0}")

    land = %CardDefinition{
      oracle_id: "h-land",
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
          oracle_id: "h-bear-#{i}",
          name: "Quick Bear #{i}",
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

    store = CardStore.new([land | bears])
    pool = Pool.from_supported(store)
    setup = [card_store: store, pool: pool]

    deck =
      synthetic_deck(
        "hbears",
        "HBears",
        [%{card: land.name, count: 40} | Enum.map(bears, &%{card: &1.name, count: 4})]
      )

    scorer = fn req ->
      answers =
        Map.new(req.questions, fn {qk, q} ->
          ans =
            case q["type"] do
              "choice" ->
                c = q["criteria"]
                ks = c |> Map.keys() |> Enum.sort()

                pick =
                  Enum.find(ks, &String.starts_with?(c[&1], "Play first")) ||
                    Enum.find(ks, &String.starts_with?(c[&1], "Cast")) ||
                    Enum.find(ks, &String.starts_with?(c[&1], "Attack")) ||
                    Enum.find(ks, &String.starts_with?(c[&1], "Do not block")) ||
                    hd(ks)

                %{"probabilities" => Map.new(ks, &{&1, if(&1 == pick, do: 1.0, else: 0.0)})}

              "noul" ->
                %{"noul" => 1.0}
            end

          {qk, ans}
        end)

      {:ok, answers}
    end

    {replay, diag} =
      Enum.find_value(1..20, fn seed ->
        {:ok, r, dg} =
          PremeAgents.record_with_diagnostics(
            deck,
            deck,
            [
              id: "vsh-g#{seed}",
              matchup_id: "hbears",
              seed: seed,
              max_turns: 30,
              max_steps: 1500,
              seat1_backend: :local,
              seat1_name: "Scholar",
              seat1_model: "scholar",
              seat1_client_opts: [local_scorer: scorer],
              seat2_backend: :heuristic,
              seat2_name: "Heuristic",
              seat2_model: "heuristic"
            ] ++ setup
          )

        if r.result.outcome == "win" and r.result.seat_stats["seat1"].fallbacks == 0,
          do: {r, dg}
      end)

    assert replay != nil
    {path, _bundle} = certify_game!(dir, replay, diag, store)

    out =
      TeacherBridge.build_fixture(path, {[{"hbears", deck, deck}], setup})

    assert out.status == :complete
    rows = out.train_rows ++ out.val_rows
    assert rows != []
    assert Enum.all?(rows, &(&1.teacher == :local))
    assert out.stats.skipped[:heuristic_backend] > 0

    assert out.stats.used_decisions + Enum.sum(Map.values(out.stats.skipped)) ==
             out.stats.decisions_total
  end

  @tag :tmp_dir
  test "TeacherBridge handles identical player names, duplicate target labels, and chosen option beyond 8th",
       %{tmp_dir: dir} do
    {:ok, zero_cost} = ManaCost.parse("{0}")

    land = %CardDefinition{
      oracle_id: "dup-land",
      name: "Mountain Field",
      layout: "normal",
      types: [:land],
      supertypes: [:basic],
      subtypes: ["Mountain"],
      supported?: true
    }

    # 6 distinct 0-cost haste creatures (distinct P/T) + 4 distinct 0-cost 1-damage burn spells.
    # Capping board at 4 creatures keeps CoordinatedDecision in :joint mode with 9..16 options
    # (>8), while identical player names produce duplicate "Scholar (20 life)" target labels!
    creatures =
      for {{p, t}, i} <- Enum.with_index([{1, 1}, {1, 2}, {1, 3}, {2, 1}, {2, 2}, {2, 3}], 1) do
        %CardDefinition{
          oracle_id: "dup-cr-#{i}",
          name: "Spark Runner #{i}",
          layout: "normal",
          types: [:creature],
          mana_value: 0,
          mana_cost: zero_cost,
          power: p,
          toughness: t,
          abilities: [%{id: {:line, 1}, line: 1, kind: :keyword, keywords: [:haste]}],
          supported?: true
        }
      end

    bolts =
      for i <- 1..4 do
        %CardDefinition{
          oracle_id: "dup-bolt-#{i}",
          name: "Direct Zap #{i}",
          layout: "normal",
          types: [:sorcery],
          mana_value: 0,
          mana_cost: zero_cost,
          abilities: [
            %{
              id: {:line, 1},
              line: 1,
              kind: :spell,
              targets: [%TargetSpec{id: :t1, filter: :player, count: 1}],
              effect: {:deal_damage, {:slot, :t1}, 1}
            }
          ],
          supported?: true
        }
      end

    store = CardStore.new([land | creatures ++ bolts])
    pool = Pool.from_supported(store)
    setup = [card_store: store, pool: pool]

    deck =
      synthetic_deck(
        "dup-match",
        "Dup Deck",
        [%{card: land.name, count: 20}] ++
          Enum.map(creatures, &%{card: &1.name, count: 4}) ++
          Enum.map(bolts, &%{card: &1.name, count: 4})
      )

    # Custom scorer that:
    # 1. On :targets with two "Scholar (20 life)" players, aims at the opponent (which is the
    #    SECOND matching label in items order for seat1!).
    # 2. On >8-option :attackers choices, puts equal mass across top-8 (0.52 total) and tail
    #    options (0.48 total) with temperature: 1.0 so a 9th+ option (absent from d.options)
    #    is frequently sampled!
    scorer = fn req ->
      answers =
        Map.new(req.questions, fn {qk, q} ->
          ans =
            case {q["type"], req.kind} do
              {"noul", _} ->
                %{"noul" => 1.0}

              {"choice", :play_draw} ->
                c = q["criteria"]
                ks = Map.keys(c)
                pick = Enum.find(ks, &String.starts_with?(c[&1], "Play first")) || hd(ks)
                %{"probabilities" => Map.new(ks, &{&1, if(&1 == pick, do: 1.0, else: 0.0)})}

              {"choice", :targets} ->
                me = req.proj.viewer_id
                c = q["criteria"]
                ks = Map.keys(c)

                pick =
                  Enum.find_value(req.items || [], fn
                    {k, {:player, pid}, _, _} when pid != me -> k
                    _ -> nil
                  end) || hd(ks)

                %{
                  "probabilities" =>
                    Map.new(
                      ks,
                      &{&1, if(&1 == pick, do: 0.99, else: 0.01 / max(1, length(ks) - 1))}
                    )
                }

              {"choice", :attackers} when is_list(req.items) and length(req.items) > 8 ->
                # Reproduces the exact real-world mechanism where the argmax option falls beyond
                # the 8-item display shortlist: top 10 options all round to the same 4-decimal
                # clamp_prob value, while the 10th key ("o009") is the strict unrounded argmax.
                ks = req.items |> Enum.map(&elem(&1, 0)) |> Enum.sort()
                pick_key = Enum.at(ks, 9) || List.last(ks)
                base = 1.0 / length(ks)

                probs =
                  Map.new(ks, fn k ->
                    p =
                      if k == pick_key, do: base + 1.0e-5, else: base - 1.0e-5 / (length(ks) - 1)

                    {k, p}
                  end)

                %{"probabilities" => probs}

              {"choice", :priority} ->
                c = q["criteria"]
                ks = c |> Map.keys() |> Enum.sort()
                me = req.proj.viewer_id

                my_creatures =
                  Enum.count(req.proj.battlefield, fn o ->
                    o.controller_id == me and :creature in (o.types || [])
                  end)

                # Cast Direct Zap on turn 1 while both players are at 20 life -> duplicate
                # "Scholar (20 life)" target labels; cast up to 4 Spark Runners to keep
                # joint attack plans in 9..16 (>8 options).
                pick =
                  Enum.find(ks, &String.contains?(c[&1], "Direct Zap")) ||
                    (my_creatures < 4 && Enum.find(ks, &String.contains?(c[&1], "Spark Runner"))) ||
                    Enum.find(ks, &String.starts_with?(c[&1], "Pass")) ||
                    hd(ks)

                %{
                  "probabilities" =>
                    Map.new(
                      ks,
                      &{&1, if(&1 == pick, do: 0.99, else: 0.01 / max(1, length(ks) - 1))}
                    )
                }

              {"choice", :blockers} ->
                c = q["criteria"]
                ks = c |> Map.keys() |> Enum.sort()
                pick = Enum.find(ks, &String.starts_with?(c[&1], "Do not block")) || hd(ks)
                %{"probabilities" => Map.new(ks, &{&1, if(&1 == pick, do: 1.0, else: 0.0)})}

              {"choice", _} ->
                c = q["criteria"]
                ks = c |> Map.keys() |> Enum.sort()
                pick = List.last(ks)
                %{"probabilities" => Map.new(ks, &{&1, if(&1 == pick, do: 1.0, else: 0.0)})}
            end

          {qk, ans}
        end)

      {:ok, answers}
    end

    # Find a decisive game that exercises BOTH:
    # 1) seat1 choosing the 2nd of two identical "Scholar (20 life)" target labels, AND
    # 2) a choice decision with >8 options whose chosen option fell outside the top-8 d.options!
    {replay, diag} =
      Enum.find_value(1..80, fn seed ->
        {:ok, r, dg} =
          PremeAgents.record_with_diagnostics(
            deck,
            deck,
            [
              id: "dup-g#{seed}",
              matchup_id: "dup-match",
              seed: seed,
              max_turns: 40,
              max_steps: 1500,
              seat1_backend: :local,
              seat1_name: "Scholar",
              seat1_model: "scholar",
              seat1_client_opts: [local_scorer: scorer],
              seat2_backend: :local,
              seat2_name: "Scholar",
              seat2_model: "scholar",
              seat2_client_opts: [local_scorer: scorer]
            ] ++ setup
          )

        ds = for b <- r.beats, d = b.decision, is_map(d), do: d

        has_dup_target? =
          Enum.any?(ds, fn d ->
            d.kind == :targets and
              d.player_id == "seat1" and
              length(d.options) >= 2 and
              length(Enum.uniq(Enum.map(d.options, & &1.label))) < length(d.options)
          end)

        has_beyond_8? =
          Enum.any?(ds, fn d ->
            is_map(d[:choice_probabilities]) and map_size(d.choice_probabilities) > 8 and
              not Enum.any?(d.options, & &1.chosen?)
          end)

        if r.result.outcome == "win" and
             r.result.seat_stats["seat1"].fallbacks == 0 and
             r.result.seat_stats["seat2"].fallbacks == 0 and
             has_dup_target? and has_beyond_8? do
          {r, dg}
        end
      end)

    assert replay != nil,
           "expected a game with both duplicate target labels and a >8th chosen option"

    {path, _bundle} = certify_game!(dir, replay, diag, store)

    out =
      TeacherBridge.build_fixture(path, {[{"dup-match", deck, deck}], setup})

    assert out.status == :complete
    rows = out.train_rows ++ out.val_rows

    assert Enum.sort(Enum.uniq_by(Enum.map(rows, & &1.request.state.viewer), & &1)) == [
             "seat1",
             "seat2"
           ]

    for row <- rows do
      assert row.value_target ==
               if(row.request.state.viewer == replay.result.winner_player_id, do: 1.0, else: 0.0)

      if row.request.kind == :priority do
        assert Enum.at(row.request.actions, row.selected) == row.answer
        assert_in_delta Enum.at(row.probabilities, row.selected), 0.99, 1.0e-6

        for {p, i} <- Enum.with_index(row.probabilities), i != row.selected do
          assert_in_delta p, 0.01 / (length(row.probabilities) - 1), 1.0e-6
        end
      end
    end

    assert Enum.any?(rows, &(&1.request.kind == :priority))
    target_rows = Enum.filter(rows, &(&1.request.kind == :choose_targets))

    assert target_rows != [],
           "duplicate-label target choices must emit training rows, not alignment_mismatch"

    assert out.stats.skipped[:alignment_mismatch] == nil

    # Verify every target row actually targeted the opponent (not self)
    for row <- target_rows do
      viewer = row.request.state.viewer
      assert [{:player, target_pid}] = row.answer
      assert target_pid != viewer
    end

    # Strictness checks (Part B item 6): changed question, changed observation, changed/missing answers
    # 1. Changed question -> :questions
    mutated_q =
      update_first_decision(replay, &(&1.prompt_requests != []), fn d ->
        [pr | rest] = d.prompt_requests
        {qk, q} = hd(Map.to_list(pr.questions))
        pr2 = %{pr | questions: Map.put(pr.questions, qk, Map.put(q, "instructions", "TAMPERED"))}
        %{d | prompt_requests: [pr2 | rest]}
      end)

    bad_q_path =
      write_receipt!(
        Path.join([dir, "replays", "mut_question.json.gz"]),
        mutated_q,
        diag.card_store_digest
      )

    bad_q_out =
      TeacherBridge.build_fixture(bad_q_path, {[{"dup-match", deck, deck}], setup})

    assert bad_q_out.status == :questions
    assert bad_q_out.train_rows == [] and bad_q_out.val_rows == []

    # 2. Changed observation -> :observation
    mutated_obs =
      update_first_decision(replay, &(&1.prompt_requests != []), fn d ->
        [pr | rest] = d.prompt_requests
        pr2 = %{pr | observation: pr.observation <> "\nTAMPERED_OBS"}
        %{d | prompt_requests: [pr2 | rest]}
      end)

    bad_obs_path =
      write_receipt!(
        Path.join([dir, "replays", "mut_obs.json.gz"]),
        mutated_obs,
        diag.card_store_digest
      )

    bad_obs_out =
      TeacherBridge.build_fixture(bad_obs_path, {[{"dup-match", deck, deck}], setup})

    assert bad_obs_out.status == :observation
    assert bad_obs_out.train_rows == [] and bad_obs_out.val_rows == []

    # 3. Missing chosen_key -> :missing_chosen_key (never falls back to labels)
    missing_key =
      update_first_decision(replay, &is_binary(&1[:chosen_key]), fn d ->
        Map.delete(d, :chosen_key)
      end)

    missing_key_path =
      write_receipt!(
        Path.join([dir, "replays", "missing_key.json.gz"]),
        missing_key,
        diag.card_store_digest
      )

    missing_key_out =
      TeacherBridge.build_fixture(missing_key_path, {[{"dup-match", deck, deck}], setup})

    assert missing_key_out.status == :missing_chosen_key

    # 4. Unknown chosen_key -> :unknown_chosen_key
    unknown_key =
      update_first_decision(replay, &is_binary(&1[:chosen_key]), fn d ->
        Map.put(d, :chosen_key, "nonexistent_key_999")
      end)

    unknown_key_path =
      write_receipt!(
        Path.join([dir, "replays", "unknown_key.json.gz"]),
        unknown_key,
        diag.card_store_digest
      )

    unknown_key_out =
      TeacherBridge.build_fixture(unknown_key_path, {[{"dup-match", deck, deck}], setup})

    assert unknown_key_out.status == :unknown_chosen_key

    # 5. Missing yes_answer -> :missing_yes_answer (never falls back to first word of label)
    missing_yes =
      update_first_decision(
        replay,
        &(&1.kind == :mulligan and is_boolean(&1[:yes_answer])),
        fn d -> Map.delete(d, :yes_answer) end
      )

    missing_yes_path =
      write_receipt!(
        Path.join([dir, "replays", "missing_yes.json.gz"]),
        missing_yes,
        diag.card_store_digest
      )

    missing_yes_out =
      TeacherBridge.build_fixture(missing_yes_path, {[{"dup-match", deck, deck}], setup})

    assert missing_yes_out.status == :missing_yes_answer

    # 6. Changing a recorded chosen_key to a DIFFERENT valid key rejects the game via divergence!
    mutated_answer =
      update_first_decision(replay, &(&1.kind == :targets and is_binary(&1[:chosen_key])), fn d ->
        other_key =
          d.choice_probabilities
          |> Map.keys()
          |> Enum.find(&(&1 != d.chosen_key))

        Map.put(d, :chosen_key, other_key)
      end)

    bad_ans_path =
      write_receipt!(
        Path.join([dir, "replays", "mut_answer.json.gz"]),
        mutated_answer,
        diag.card_store_digest
      )

    bad_ans_out =
      TeacherBridge.build_fixture(bad_ans_path, {[{"dup-match", deck, deck}], setup})

    assert bad_ans_out.status != :complete
    assert bad_ans_out.train_rows == [] and bad_ans_out.val_rows == []

    # 7. Flipping a recorded yes_answer on mulligan rejects the game via divergence!
    mutated_noul =
      update_first_decision(
        replay,
        &(&1.kind == :mulligan and is_boolean(&1[:yes_answer])),
        fn d ->
          Map.put(d, :yes_answer, not d.yes_answer)
        end
      )

    bad_noul_path =
      write_receipt!(
        Path.join([dir, "replays", "mut_noul.json.gz"]),
        mutated_noul,
        diag.card_store_digest
      )

    bad_noul_out =
      TeacherBridge.build_fixture(bad_noul_path, {[{"dup-match", deck, deck}], setup})

    assert bad_noul_out.status != :complete
    assert bad_noul_out.train_rows == [] and bad_noul_out.val_rows == []
  end

  @tag :tmp_dir
  test "TeacherBridge completes sequential attacker and blocker decisions without kind mismatch",
       %{tmp_dir: dir} do
    {:ok, zero_cost} = ManaCost.parse("{0}")

    land = %CardDefinition{
      oracle_id: "seq-land",
      name: "Plain Meadow",
      layout: "normal",
      types: [:land],
      supertypes: [:basic],
      subtypes: ["Plains"],
      supported?: true
    }

    # 10 distinct 0-cost haste creatures (different P/T so CoordinatedDecision cannot collapse them,
    # triggering sequential attackers and sequential blockers once >=5 are on board!)
    creatures =
      for i <- 1..10 do
        %CardDefinition{
          oracle_id: "seq-cr-#{i}",
          name: "Squad Unit #{i}",
          layout: "normal",
          types: [:creature],
          mana_value: 0,
          mana_cost: zero_cost,
          power: 1 + rem(i, 3),
          toughness: 2 + rem(i, 4),
          abilities: [%{id: {:line, 1}, line: 1, kind: :keyword, keywords: [:haste]}],
          supported?: true
        }
      end

    store = CardStore.new([land | creatures])
    pool = Pool.from_supported(store)
    setup = [card_store: store, pool: pool]

    deck =
      synthetic_deck(
        "seq-combat",
        "Seq Combat",
        [%{card: land.name, count: 20} | Enum.map(creatures, &%{card: &1.name, count: 4})]
      )

    scorer = fn req ->
      answers =
        Map.new(req.questions, fn {qk, q} ->
          ans =
            case q["type"] do
              "noul" ->
                %{"noul" => 1.0}

              "choice" ->
                c = q["criteria"]
                ks = c |> Map.keys() |> Enum.sort()

                pick =
                  Enum.find(ks, &String.starts_with?(c[&1], "Play first")) ||
                    Enum.find(ks, &String.starts_with?(c[&1], "Cast")) ||
                    Enum.find(ks, &String.starts_with?(c[&1], "Attack")) ||
                    Enum.find(ks, &String.starts_with?(c[&1], "Do not block")) ||
                    hd(ks)

                %{"probabilities" => Map.new(ks, &{&1, if(&1 == pick, do: 1.0, else: 0.0)})}
            end

          {qk, ans}
        end)

      {:ok, answers}
    end

    {replay, diag} =
      Enum.find_value(1..40, fn seed ->
        {:ok, r, dg} =
          PremeAgents.record_with_diagnostics(
            deck,
            deck,
            [
              id: "seq-g#{seed}",
              matchup_id: "seq-combat",
              seed: seed,
              max_turns: 25,
              max_steps: 2000,
              seat1_backend: :local,
              seat1_name: "Scholar",
              seat1_model: "scholar",
              seat1_client_opts: [local_scorer: scorer],
              seat2_backend: :local,
              seat2_name: "Scholar",
              seat2_model: "scholar",
              seat2_client_opts: [local_scorer: scorer]
            ] ++ setup
          )

        ds = for b <- r.beats, d = b.decision, is_map(d), do: d

        has_seq_atk? =
          Enum.any?(ds, fn d ->
            d.kind == :attackers and is_list(d.sub_decisions) and length(d.sub_decisions) >= 2
          end)

        has_seq_blk? =
          Enum.any?(ds, fn d ->
            d.kind == :blockers and is_list(d.sub_decisions) and length(d.sub_decisions) >= 2
          end)

        if r.result.outcome == "win" and has_seq_atk? and has_seq_blk?, do: {r, dg}
      end)

    assert replay != nil, "expected a game with sequential attackers and sequential blockers"
    {path, _bundle} = certify_game!(dir, replay, diag, store)

    out =
      TeacherBridge.build_fixture(path, {[{"seq-combat", deck, deck}], setup})

    assert out.status == :complete
    assert out.stats.skipped[:multi_step] > 0
  end

  @tag :tmp_dir
  @tag timeout: 180_000
  test "RecordingGate stamps provenance and refuses missing, dirty, unapproved, mismatched, and outdated recordings",
       %{tmp_dir: dir} do
    {a, b, setup} = PremeAgents.Demo.setup()
    store = setup[:card_store]

    {replay, diag} =
      Enum.find_value(1..30, fn seed ->
        {:ok, r, dg} =
          PremeAgents.record_with_diagnostics(
            a,
            b,
            [id: "gate-g#{seed}", matchup_id: "demo", seed: seed, max_turns: 40] ++ setup
          )

        if r.result.outcome == "win", do: {r, dg}
      end)

    assert replay != nil
    {path, bundle_path} = certify_game!(dir, replay, diag, store)

    stripped = Path.join(dir, "unstamped.json.gz")
    {:ok, _} = Replay.save!(Map.delete(replay, :provenance), stripped)

    assert {:error, :missing_provenance} =
             RecordingGate.certify_fixture(stripped, bundle_path, store)

    # 1. Valid receipt carries version 4 and exact provenance stamp
    receipt = Jason.decode!(File.read!(path <> ".verification.json"))
    assert receipt["version"] == 4
    assert receipt["status"] == "verified"
    assert receipt["provenance"]["preme_rev"] == diag.provenance.preme_rev
    assert receipt["provenance"]["preme_dirty"] == false
    assert receipt["provenance"]["preme_agents_rev"] == diag.provenance.preme_agents_rev
    assert receipt["provenance"]["preme_agents_dirty"] == false
    assert {:ok, _} = RecordingGate.load_fixture(path)

    # 2. Bundle-level certification rejections (each with its own visible reason)
    orig_bundle = bundle_path |> File.read!() |> :erlang.binary_to_term()

    altered = Path.join(dir, "changed.json.gz")

    {:ok, _} =
      Replay.save!(
        update_first_decision(replay, fn _ -> true end, &Map.put(&1, :yes_prob, 0.123)),
        altered
      )

    assert {:error, :changed_replay} = RecordingGate.certify_fixture(altered, bundle_path, store)

    index = Enum.find_index(orig_bundle.attempts, &(&1.decision_ref != nil))

    for {key, value} <- [
          decision_ref: :unknown,
          outcome: {:cancelled, %{root_attempt: 1, rolled_back_attempts: [1]}}
        ] do
      tampered =
        Map.update!(orig_bundle, :attempts, fn attempts ->
          List.update_at(attempts, index, &Map.put(&1, key, value))
        end)

      bad_path = Path.join(dir, "changed.etf")
      File.write!(bad_path, :erlang.term_to_binary(tampered))
      result = RecordingGate.certify_fixture(path, bad_path, store)

      if key == :decision_ref,
        do: assert(result == {:error, :decision_refs}),
        else: assert(result == {:error, :unmarked_rollback})
    end

    bad =
      Map.update!(orig_bundle, :attempts, fn ats ->
        List.update_at(ats, 0, &Map.put(&1, :step_after, -1))
      end)

    bad_path = Path.join(dir, "engine.etf")
    File.write!(bad_path, :erlang.term_to_binary(bad))
    assert {:error, {:diverged, 1, _, _}} = RecordingGate.certify_fixture(path, bad_path, store)
    assert :ok = RecordingGate.certify_fixture(path, bundle_path, store)

    [{p9, d7}, {p6, d6}] = RecordingGate.approved_revision_pairs()

    cert_cases = [
      {:missing_provenance,
       put_in(orig_bundle, [:meta], Map.delete(orig_bundle.meta, :provenance))},
      {:dirty_preme, put_in(orig_bundle, [:meta, :provenance, :preme_dirty?], true)},
      {:dirty_preme_agents,
       put_in(orig_bundle, [:meta, :provenance, :preme_agents_dirty?], true)},
      {{:unapproved_preme_revision, "0000000000000000000000000000000000000000"},
       put_in(
         orig_bundle,
         [:meta, :provenance, :preme_rev],
         "0000000000000000000000000000000000000000"
       )},
      {{:unapproved_preme_agents_revision, "1111111111111111111111111111111111111111"},
       put_in(
         orig_bundle,
         [:meta, :provenance, :preme_agents_rev],
         "1111111111111111111111111111111111111111"
       )},
      {{:unapproved_revision_pair, p6, d7},
       orig_bundle
       |> put_in([:meta, :provenance, :preme_rev], p6)
       |> put_in([:meta, :provenance, :preme_agents_rev], d7)},
      {{:unapproved_revision_pair, p9, d6},
       orig_bundle
       |> put_in([:meta, :provenance, :preme_rev], p9)
       |> put_in([:meta, :provenance, :preme_agents_rev], d6)}
    ]

    for {expected_err, bad_bundle} <- cert_cases do
      bad_b_path = Path.join(dir, "bad_bundle_#{System.unique_integer([:positive])}.etf")

      # Strip replay.provenance so we isolate the bundle stamp check (except mismatch tested below)
      replay_no_prov = Map.delete(replay, :provenance)
      r_path = Path.join(dir, "r_#{System.unique_integer([:positive])}.json.gz")
      {:ok, _} = Replay.save!(replay_no_prov, r_path)
      File.write!(bad_b_path, :erlang.term_to_binary(bad_bundle))

      assert {:error, ^expected_err} = RecordingGate.certify_fixture(r_path, bad_b_path, store)
      assert {:error, {:rejected, _}} = RecordingGate.load_fixture(r_path)
    end

    # Provenance mismatch between replay and bundle
    mismatched_replay = put_in(replay, [:provenance, :preme_dirty?], true)
    mismatch_path = Path.join(dir, "mismatch.json.gz")
    {:ok, _} = Replay.save!(mismatched_replay, mismatch_path)

    assert {:error, :provenance_mismatch} =
             RecordingGate.certify_fixture(mismatch_path, bundle_path, store)

    # 3. Historical P6/D6 receipts remain verifiable, while mixed and unknown revisions fail closed
    hist_p6_d6_path = Path.join(dir, "historical_p6_d6.json.gz")

    hist_replay =
      replay
      |> put_in([:provenance, :preme_rev], p6)
      |> put_in([:provenance, :preme_agents_rev], d6)
      |> put_in([:provenance, :build_check], :verified)

    write_receipt!(hist_p6_d6_path, hist_replay, RecordingGate.approved_store(), %{
      "build_check" => "verified",
      "provenance" => %{
        "preme_rev" => p6,
        "preme_dirty" => false,
        "preme_agents_rev" => d6,
        "preme_agents_dirty" => false
      }
    })

    assert {:ok, _} = RecordingGate.load(hist_p6_d6_path)

    # 4. Receipt-level load rejections (old versions, missing/dirty/mixed/unknown provenance)
    load_cases = [
      {{:outdated_verification, 1}, %{"version" => 1}},
      {{:outdated_verification, 2}, %{"version" => 2}},
      {:missing_provenance, %{"provenance" => nil}},
      {:dirty_preme, %{"provenance" => Map.put(receipt["provenance"], "preme_dirty", true)}},
      {:dirty_preme_agents,
       %{"provenance" => Map.put(receipt["provenance"], "preme_agents_dirty", true)}},
      {{:unapproved_preme_revision, "deadbeef"},
       %{"provenance" => Map.put(receipt["provenance"], "preme_rev", "deadbeef")}},
      {{:unapproved_preme_agents_revision, "cafebabe"},
       %{"provenance" => Map.put(receipt["provenance"], "preme_agents_rev", "cafebabe")}},
      {{:unapproved_revision_pair, p6, d7},
       %{
         "provenance" => %{
           "preme_rev" => p6,
           "preme_dirty" => false,
           "preme_agents_rev" => d7,
           "preme_agents_dirty" => false
         }
       }},
      {{:unapproved_revision_pair, p9, d6},
       %{
         "provenance" => %{
           "preme_rev" => p9,
           "preme_dirty" => false,
           "preme_agents_rev" => d6,
           "preme_agents_dirty" => false
         }
       }}
    ]

    for {expected_err, overrides} <- load_cases do
      p = Path.join(dir, "load_case_#{System.unique_integer([:positive])}.json.gz")
      write_receipt!(p, replay, diag.card_store_digest, overrides)
      assert {:error, ^expected_err} = RecordingGate.load_fixture(p)
    end
  end

  defp update_first_decision(replay, pred, fun) do
    {beats_rev, found?} =
      Enum.reduce(replay.beats, {[], false}, fn b, {acc, done?} ->
        if not done? and is_map(b.decision) and pred.(b.decision) do
          {[%{b | decision: fun.(b.decision)} | acc], true}
        else
          {[b | acc], done?}
        end
      end)

    assert found?, "expected to find matching decision"
    %{replay | beats: Enum.reverse(beats_rev)}
  end
end

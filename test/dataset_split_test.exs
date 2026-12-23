defmodule PremeMl.DatasetSplitTest do
  use ExUnit.Case, async: true

  alias Preme.{CardDefinition, CardStore, ManaCost}
  alias Preme.Deck.Pool
  alias PremeAgents.Decks.Deck
  alias PremeAgents.Replay
  alias PremeMl.{Bench, Dataset, RecordingGate}
  alias PremeMl.NativeNN.TeacherBridge

  defp synthetic_replay(matchup_id, game_id, seed) do
    proj = %{
      turn_number: 2,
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

    dec = %{
      player_id: "seat1",
      backend: :gemini,
      kind: :priority,
      metric: :probability,
      fallback?: false,
      choice_probabilities: %{"a" => 0.7, "b" => 0.3},
      prompt_requests: [
        %{
          observation: "Turn 2",
          questions: %{
            "q" => %{
              "type" => "choice",
              "criteria" => %{"a" => "Pass priority", "b" => "Play land: Island"}
            }
          }
        }
      ],
      options: [
        %{label: "Pass priority", prob: 0.7, chosen?: true},
        %{label: "Play land: Island", prob: 0.3, chosen?: false}
      ]
    }

    %{
      schema_version: Replay.schema_version(),
      id: game_id,
      matchup_id: matchup_id,
      category: :preset,
      title: "Test",
      recorded_at: "2026-12-22T00:00:00Z",
      mode: :demo,
      seed: seed,
      seats: %{},
      result: %{outcome: "win", winner_player_id: "seat1"},
      initial_projection: proj,
      beats: [
        %{
          index: 1,
          seq: 2,
          turn: 2,
          phase: :precombat_main,
          step: :main,
          delay_ms: 500,
          projection: proj,
          frames: [],
          event_log: [],
          decision: dec
        }
      ]
    }
  end

  defp save_with_receipt(dir, replay, store_digest \\ "fixture") do
    path = Path.join([dir, "replays", "#{replay.id}.json.gz"])
    File.mkdir_p!(Path.dirname(path))
    {:ok, _} = Replay.save!(replay, path)
    sha = :crypto.hash(:sha256, File.read!(path)) |> Base.encode16(case: :lower)

    %{preme: [preme_rev | _], preme_agents: [agents_rev | _]} = RecordingGate.approved_revisions()

    File.write!(
      path <> ".verification.json",
      Jason.encode!(%{
        version: RecordingGate.receipt_version(),
        status: "verified",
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

  @tag :tmp_dir
  @tag timeout: 180_000
  test "every Bench mirror pair stays on the same side of train/val across many seeds in Dataset.extract",
       %{tmp_dir: dir} do
    matchups =
      for {m_id, _, _} <- Bench.matchups(:all14) do
        {m_id, :d1, :d2}
      end

    jobs = Bench.build_jobs(matchups, 5, 1_600_000)
    pairs = Enum.group_by(jobs, &{&1.matchup_id, &1.seed})
    assert map_size(pairs) == 70

    splits_seen =
      Enum.map(pairs, fn {{m_id, seed}, [j1, j2]} ->
        assert j1.game_id != j2.game_id
        assert j1.swap? != j2.swap?

        pair_dir = Path.join(dir, "#{m_id}_#{seed}")
        save_with_receipt(pair_dir, synthetic_replay(m_id, j1.game_id, seed))
        save_with_receipt(pair_dir, synthetic_replay(m_id, j2.game_id, seed))

        ds = Dataset.extract_fixture([pair_dir], val_mod: 10, max_concurrency: 2, log?: false)
        assert ds.games == 2

        expected_split = Dataset.split_for_deal(m_id, seed, 10)

        case expected_split do
          :train ->
            assert length(ds.policy_train) == 2
            assert ds.policy_val == []
            assert length(ds.value_train) == 2
            assert ds.value_val == []

          :val ->
            assert ds.policy_train == []
            assert length(ds.policy_val) == 2
            assert ds.value_train == []
            assert length(ds.value_val) == 2
        end

        expected_split
      end)

    assert :train in splits_seen
    assert :val in splits_seen
  end

  @tag :tmp_dir
  @tag timeout: 180_000
  test "TeacherBridge and Dataset put twin games of one deal in the same split even across different folders",
       %{tmp_dir: dir} do
    {:ok, zero_cost} = ManaCost.parse("{0}")

    land = %CardDefinition{
      oracle_id: "sp-land",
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
          oracle_id: "sp-bear-#{i}",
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

    store = CardStore.new([land | bears])
    pool = Pool.from_supported(store)
    setup = [card_store: store, pool: pool]
    digest = CardStore.snapshot_digest(store)

    deck = %Deck{
      id: "bears",
      name: "Bears",
      by: "Test",
      credit: "Test",
      category: :custom,
      cards: [%{card: land.name, count: 40} | Enum.map(bears, &%{card: &1.name, count: 4})],
      total_cards: 60
    }

    scorer = fn req ->
      answers =
        Map.new(req.questions, fn {key, q} ->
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

              "score" ->
                %{"score" => 3.0}
            end

          {key, ans}
        end)

      {:ok, answers}
    end

    find_clean_game = fn target_split ->
      Enum.find_value(1..100, fn seed ->
        if Dataset.split_for_deal("bears", seed, 4) == target_split do
          {:ok, r} =
            PremeAgents.record(
              deck,
              deck,
              [
                id: "bears-g01",
                matchup_id: "bears",
                seed: seed,
                max_turns: 40,
                max_steps: 1500,
                seat1_backend: :local,
                seat1_name: "A",
                seat1_model: "a",
                seat1_client_opts: [local_scorer: scorer],
                seat2_backend: :local,
                seat2_name: "B",
                seat2_model: "b",
                seat2_client_opts: [local_scorer: scorer]
              ] ++ setup
            )

          no_subs? =
            Enum.all?(r.beats, fn b ->
              not is_map(b.decision) or Map.get(b.decision, :sub_decisions, []) == []
            end)

          if r.result.outcome == "win" and no_subs?, do: {seed, r}
        end
      end)
    end

    for expected <- [:train, :val] do
      {seed, r1} = find_clean_game.(expected)
      r2 = %{r1 | id: "bears-g02"}

      # Deliberately put the twins in an un-suffixed folder and an -r17 folder:
      # folder-based splitting would put them on opposite sides!
      dir_a = Path.join(dir, "s#{seed}/bears")
      dir_b = Path.join(dir, "s#{seed}/bears-r17")
      p1 = save_with_receipt(dir_a, r1, digest)
      p2 = save_with_receipt(dir_b, r2, digest)

      tb =
        TeacherBridge.extract_replays([p1, p2], {[{"bears", deck, deck}], setup},
          val_mod: 4,
          max_concurrency: 2
        )

      assert tb.status_counts == %{complete: 2}

      ds = Dataset.extract_fixture([dir_a, dir_b], val_mod: 4, max_concurrency: 2)
      assert ds.games == 2

      case expected do
        :train ->
          assert tb.train_rows != [] and tb.val_rows == []
          assert ds.policy_train != [] and ds.policy_val == []

        :val ->
          assert tb.train_rows == [] and tb.val_rows != []
          assert ds.policy_train == [] and ds.policy_val != []
      end
    end
  end
end

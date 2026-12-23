defmodule PremeMl.DatasetCountsTest do
  use ExUnit.Case, async: false

  import ExUnit.CaptureIO

  alias Preme.{CardDefinition, CardStore, ManaCost}
  alias PremeAgents.Replay
  alias PremeMl.{Dataset, RecordingGate}
  alias PremeMl.NativeNN.{ExpertIteration, Runtime, Trainer}

  defp approved_receipt_provenance do
    %{preme: [preme_rev | _], preme_agents: [agents_rev | _]} = RecordingGate.approved_revisions()

    %{
      "preme_rev" => preme_rev,
      "preme_dirty" => false,
      "preme_agents_rev" => agents_rev,
      "preme_agents_dirty" => false
    }
  end

  defp base_proj(turn \\ 3) do
    %{
      turn_number: turn,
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
  end

  defp good_choice_dec(overrides \\ %{}) do
    Map.merge(
      %{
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
      },
      overrides
    )
  end

  defp good_noul_dec(overrides \\ %{}) do
    Map.merge(
      %{
        player_id: "seat1",
        backend: :gemini,
        kind: :mulligan,
        metric: :yes_no,
        fallback?: false,
        yes_answer: true,
        yes_prob: 0.9,
        prompt_requests: [
          %{
            observation: "Turn 0",
            questions: %{"mull" => %{"type" => "noul", "instructions" => "Keep hand?"}}
          }
        ],
        options: [
          %{label: "Keep hand", prob: 0.9, chosen?: true},
          %{label: "Mulligan", prob: 0.1, chosen?: false}
        ]
      },
      overrides
    )
  end

  defp make_beat(idx, dec, proj \\ base_proj()) do
    %{
      index: idx,
      seq: idx + 1,
      turn: if(is_map(proj), do: proj.turn_number, else: 0),
      phase: :precombat_main,
      step: :main,
      delay_ms: 500,
      projection: proj,
      frames: [],
      event_log: [],
      decision: dec
    }
  end

  defp save_verified_replay(dir, id, beats, initial_proj \\ base_proj()) do
    path = Path.join([dir, "replays", "#{id}.json.gz"])
    File.mkdir_p!(Path.dirname(path))

    replay = %{
      schema_version: Replay.schema_version(),
      id: id,
      matchup_id: "counts-matchup",
      category: :preset,
      title: "Counts Test",
      recorded_at: "2026-12-22T00:00:00Z",
      mode: :demo,
      seed: 123,
      seats: %{},
      result: %{outcome: "win", winner_player_id: "seat1"},
      initial_projection: initial_proj,
      beats: beats
    }

    {:ok, _} = Replay.save!(replay, path)
    sha = :crypto.hash(:sha256, File.read!(path)) |> Base.encode16(case: :lower)

    File.write!(
      path <> ".verification.json",
      Jason.encode!(%{
        version: RecordingGate.receipt_version(),
        status: "verified",
        sha256: sha,
        store_digest: "fixture",
        provenance: approved_receipt_provenance()
      })
    )

    path
  end

  @tag :tmp_dir
  test "Dataset.extract counts every skip reason including multi_step, prints summary, and numbers add up",
       %{tmp_dir: dir} do
    multi_step_dec = %{
      player_id: "seat1",
      backend: :gemini,
      kind: :blockers,
      metric: :probability,
      fallback?: false,
      options: [],
      sub_decisions: [
        %{
          subject: "Bear",
          question_key: "blk_1",
          options: [%{label: "No block", prob: 0.9, chosen?: true}]
        }
      ],
      prompt_requests: [
        %{
          observation: "Turn 3",
          questions: %{"blk_1" => %{"type" => "choice", "criteria" => %{"a" => "No block"}}}
        }
      ]
    }

    missing_opts_choice =
      good_choice_dec(%{options: []}) |> Map.delete(:choice_probabilities)

    bad_align_choice =
      good_choice_dec(%{choice_probabilities: %{"wrong_key" => 1.0}})

    out_of_range_choice =
      good_choice_dec(%{
        prompt_requests: [
          %{
            observation: "Turn 3",
            questions: %{
              "q" => %{
                "type" => "choice",
                "criteria" => %{"a" => "Only one"}
              }
            }
          }
        ]
      })

    multi_question_prompt =
      good_choice_dec(%{
        prompt_requests: [
          %{
            observation: "Turn 3",
            questions: %{
              "q1" => %{"type" => "choice", "criteria" => %{"a" => "A", "b" => "B"}},
              "q2" => %{"type" => "choice", "criteria" => %{"a" => "A", "b" => "B"}}
            }
          }
        ]
      })

    beats = [
      # Non-decision beat: must not be counted in decisions_total
      make_beat(1, nil),
      # Used policy decision (also used for value)
      make_beat(2, good_choice_dec()),
      # Used noul decision (pregame/mulligan, skipped for value)
      make_beat(3, good_noul_dec(), base_proj(0)),
      # Whole-decision gates:
      make_beat(4, good_choice_dec(%{fallback?: true})),
      make_beat(5, good_choice_dec(%{rolled_back_by: 9})),
      make_beat(6, good_choice_dec(%{substituted?: true, recovery: %{path: :pass}})),
      make_beat(7, good_choice_dec(%{backend: :heuristic})),
      # Policy/noul-specific skips:
      make_beat(8, multi_step_dec),
      make_beat(9, good_choice_dec(%{kind: :play_draw})),
      make_beat(10, good_choice_dec(%{prompt_requests: []})),
      make_beat(11, multi_question_prompt),
      make_beat(12, missing_opts_choice),
      make_beat(13, out_of_range_choice),
      make_beat(14, bad_align_choice),
      make_beat(15, good_noul_dec() |> Map.delete(:yes_prob)),
      make_beat(16, good_noul_dec(%{yes_prob: nil})),
      make_beat(17, good_choice_dec(%{metric: :score})),
      make_beat(18, good_choice_dec(%{backend: :jev}))
    ]

    save_verified_replay(dir, "g01", beats)

    output =
      capture_io(fn ->
        ds = Dataset.extract_fixture([dir], policy_backends: [:gemini], max_concurrency: 1)
        send(self(), {:dataset_result, ds})
      end)

    assert_receive {:dataset_result, ds}

    assert ds.games == 1
    assert ds.rejected == []
    assert ds.skipped == ds.stats.skipped

    # Exact skip counts
    assert ds.skipped[:fallback] == 1
    assert ds.skipped[:rolled_back] == 1
    assert ds.skipped[:substituted] == 1
    assert ds.skipped[:heuristic_backend] == 1
    assert ds.skipped[:multi_step] == 1
    assert ds.skipped[:play_draw] == 1
    assert ds.skipped[:missing_prompt] == 1
    assert ds.skipped[:prompt_mismatch] == 1
    assert ds.skipped[:missing_options] == 1
    assert ds.skipped[:option_count_out_of_range] == 1
    assert ds.skipped[:alignment_mismatch] == 1
    assert ds.skipped[:missing_yes_probability] == 2
    assert ds.skipped[:unsupported_metric] == 1
    assert ds.skipped[:filtered_backend] == 1

    # Used counts match actual emitted examples
    assert ds.stats.used_policy == length(ds.policy_train) + length(ds.policy_val)
    assert Enum.map(ds.policy_train ++ ds.policy_val, & &1.probs) == [[0.8, 0.2]]
    assert ds.stats.used_noul == length(ds.noul_train) + length(ds.noul_val)
    assert ds.stats.used_value == length(ds.value_train) + length(ds.value_val)
    assert ds.stats.used_policy == 1
    assert Enum.map(ds.noul_train ++ ds.noul_val, & &1.prob) == [0.9]
    assert ds.stats.used_noul == 1

    # Every single decision in accepted games is either used or counted — exact sum identities!
    assert ds.stats.decisions_total == 17

    assert ds.stats.used_policy + ds.stats.used_noul + Enum.sum(Map.values(ds.stats.skipped)) ==
             ds.stats.decisions_total

    assert ds.stats.used_value + Enum.sum(Map.values(ds.stats.value_skipped)) ==
             ds.stats.decisions_total

    # Summary was printed when building the dataset
    assert output =~ "[Dataset]"
    assert output =~ "decisions=17"
    assert output =~ "multi_step: 1"
    assert output =~ "fallback: 1"
    assert output =~ "rolled_back: 1"
    assert output =~ "substituted: 1"
  end

  @tag :tmp_dir
  test "Dataset printed summary includes rejection reasons and known decision counts in rejected games",
       %{tmp_dir: dir} do
    # 1. Valid replay (accepted)
    save_verified_replay(dir, "ok_g", [make_beat(1, good_choice_dec())])

    # 2. Certified non-decisive replay with 3 decisions (rejected with known decision count)
    draw_path = Path.join([dir, "replays", "draw_g.json.gz"])

    draw_replay = %{
      schema_version: Replay.schema_version(),
      id: "draw_g",
      matchup_id: "counts-matchup",
      category: :preset,
      title: "Draw Test",
      recorded_at: "2026-12-22T00:00:00Z",
      mode: :demo,
      seed: 124,
      seats: %{},
      result: %{outcome: "draw", winner_player_id: nil},
      initial_projection: base_proj(),
      beats: [
        make_beat(1, good_choice_dec()),
        make_beat(2, good_choice_dec()),
        make_beat(3, good_choice_dec())
      ]
    }

    {:ok, _} = Replay.save!(draw_replay, draw_path)
    sha = :crypto.hash(:sha256, File.read!(draw_path)) |> Base.encode16(case: :lower)

    File.write!(
      draw_path <> ".verification.json",
      Jason.encode!(%{
        version: RecordingGate.receipt_version(),
        status: "verified",
        sha256: sha,
        store_digest: "fixture",
        provenance: approved_receipt_provenance()
      })
    )

    # 3. Unreadable corrupt gzip replay (rejected with unknown decision count)
    bad_path = Path.join([dir, "replays", "corrupt_g.json.gz"])
    File.write!(bad_path, "not gzip")
    bad_sha = :crypto.hash(:sha256, File.read!(bad_path)) |> Base.encode16(case: :lower)

    File.write!(
      bad_path <> ".verification.json",
      Jason.encode!(%{
        version: RecordingGate.receipt_version(),
        status: "verified",
        sha256: bad_sha,
        store_digest: "fixture",
        provenance: approved_receipt_provenance()
      })
    )

    output =
      capture_io(fn ->
        ds = Dataset.extract_fixture([dir], policy_backends: [:gemini], max_concurrency: 1)
        send(self(), {:ds_rej, ds})
      end)

    assert_receive {:ds_rej, ds}
    assert ds.games == 1
    assert length(ds.rejected) == 2
    assert ds.stats.rejected_reasons[:non_decisive] == 1
    assert ds.stats.rejected_decisions_known == 3
    assert ds.stats.rejected_games_with_decision_count == 1
    assert output =~ "rejected=2 (reasons="
    assert output =~ "non_decisive: 1"
    assert output =~ "rejected_decisions>=3 (1/2 games)"
  end

  @tag :tmp_dir
  test "M7: ExpertIteration.collect_value_games produces zero rows for a drawn game", %{
    tmp_dir: dir
  } do
    {:ok, zero_cost} = ManaCost.parse("{0}")

    land = %CardDefinition{
      oracle_id: "draw-land",
      name: "Plain Field",
      layout: "normal",
      supported?: true,
      types: [:land],
      supertypes: [:basic],
      subtypes: ["Plains"]
    }

    # Simultaneous lethal life loss for both players ends the game in status: :finished, outcome: :draw.
    mutual_ko_spells =
      for i <- 1..15 do
        %CardDefinition{
          oracle_id: "draw-ko-#{i}",
          name: "Mutual Doom #{i}",
          layout: "normal",
          supported?: true,
          types: [:sorcery],
          mana_value: 0,
          mana_cost: zero_cost,
          abilities: [
            %{
              id: {:line, 1},
              line: 1,
              kind: :spell,
              targets: [],
              text: "Each player loses 20 life.",
              effect: {:change_life, :lose, :each_player, 20}
            }
          ]
        }
      end

    store = CardStore.new([land | mutual_ko_spells])
    deck = Enum.flat_map(mutual_ko_spells, &List.duplicate(&1, 4))
    assert length(deck) == 60
    decks = %{a: deck, b: deck}

    # Confirm the game genuinely finishes with outcome: :draw (not turn_limit or error)
    {:ok, rec} =
      PremeMl.Native.record(store, decks, %{a: :teacher, b: :teacher},
        seed: 1,
        max_turns: 20,
        check_invariants?: false,
        on_cancel: :drop_cancelled
      )

    assert rec.game.status == :finished
    assert rec.game.outcome == :draw
    assert rec.rows != []

    # Now run ExpertIteration.collect_value_games on this guaranteed-draw matchup:
    # must succeed (games_ok == 2, failures == []) AND emit 0 rows (no draws scored as losses!).
    rt = Trainer.init_bundle(preset: :tiny, seed: 7) |> Runtime.compile()

    collected =
      ExpertIteration.collect_value_games(store, [{"draw-mirror", decks}], rt,
        games_per_matchup: 2,
        opp_samples_per_game: 8,
        max_concurrency: 1,
        ledger_dir: dir
      )

    assert collected.failures == []
    assert collected.summary.games_ok == 2
    assert collected.rows == []
  end
end

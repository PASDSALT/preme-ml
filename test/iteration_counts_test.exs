defmodule PremeMl.IterationCountsTest do
  use ExUnit.Case, async: false

  alias Preme.{CardDefinition, CardStore, ManaCost}
  alias PremeMl.NativeNN.{ExpertIteration, Runtime, Trainer}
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

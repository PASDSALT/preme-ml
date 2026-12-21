# Run with mix run examples/play.exs from native/.
alias Preme.{CardDefinition, CardStore}
alias PremeMl.Native
alias PremeMl.Native.Ranker

land = %CardDefinition{
  name: "Source",
  oracle_id: "source",
  layout: "normal",
  supported?: true,
  types: [:land],
  supertypes: [:basic],
  subtypes: ["Island"]
}

cards =
  for i <- 1..9 do
    %CardDefinition{
      name: "Creature #{i}",
      oracle_id: "unit-#{i}",
      layout: "normal",
      supported?: true,
      types: [:creature],
      mana_cost: %{generic: 1},
      mana_value: 1,
      power: 3,
      toughness: 2
    }
  end

store = CardStore.new([land | cards])
deck = List.duplicate(land, 24) ++ Enum.flat_map(cards, &List.duplicate(&1, 4))
decks = %{a: deck, b: deck}

{:ok, recording} =
  Native.record(store, decks, %{a: :teacher, b: :teacher}, seed: 44, max_turns: 60)

model =
  case System.argv() do
    [] ->
      Ranker.fit(recording.rows)

    ["rollout"] ->
      {rows, stats} = Native.Rollout.label(store, decks, recording, seed: 907)

      IO.inspect(Enum.frequencies_by(Map.values(stats), & &1.status),
        label: "rollout comparisons"
      )

      rows |> Native.GraphPolicy.fit() |> Native.GraphPolicy.scorer()

    ["graph"] ->
      recording.rows |> Native.GraphPolicy.fit() |> Native.GraphPolicy.scorer()
  end

game =
  Native.play(store, decks, %{a: Native.seat(model), b: Native.seat(:teacher)},
    seed: 88,
    max_turns: 60
  )

:finished = game.status
IO.inspect(%{training_examples: length(recording.rows), outcome: game.outcome, turns: game.turns})

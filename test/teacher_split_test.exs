defmodule PremeMl.TeacherSplitTest do
  use ExUnit.Case, async: true

  alias Preme.{CardDefinition, CardStore, ManaCost}
  alias Preme.Deck.Pool
  alias PremeAgents.Decks.Deck
  alias PremeAgents.Replay
  alias PremeMl.RecordingGate
  alias PremeMl.NativeNN.TeacherBridge

  defp save_with_receipt(dir, replay, store_digest) do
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

  test "key-based choice_probabilities aligns duplicate labels and >8 options" do
    items =
      for i <- 0..10 do
        {"o#{String.pad_leading(Integer.to_string(i), 3, "0")}", {:target, i}, "Target Scholar",
         "Scholar (20 life)"}
      end

    probs = Map.new(items, fn {k, _, _, _} -> {k, if(k == "o010", do: 0.7, else: 0.03)} end)

    assert {:ok, aligned} = TeacherBridge.choice_probabilities(items, probs)
    assert map_size(aligned) == 11
    assert aligned["o010"] == 0.7
    assert :ambiguous = TeacherBridge.choice_probabilities(items, Map.delete(probs, "o000"))
    assert :ambiguous = TeacherBridge.choice_probabilities(items, Map.put(probs, "o000", -0.1))
  end

  @tag :tmp_dir
  @tag timeout: 180_000
  test "TeacherBridge puts twin games of one deal in the same split even across different folders",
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
        if TeacherBridge.split_for_deal("bears", seed, 4) == target_split do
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
        TeacherBridge.build_fixture([p1, p2], {[{"bears", deck, deck}], setup},
          val_mod: 4,
          max_concurrency: 2
        )

      assert tb.status_counts == %{complete: 2}

      case expected do
        :train ->
          assert tb.train_rows != [] and tb.val_rows == []

        :val ->
          assert tb.train_rows == [] and tb.val_rows != []
      end
    end
  end
end

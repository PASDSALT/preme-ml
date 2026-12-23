defmodule PremeMl.FixedGames do
  alias Preme.{CardStore, CardDefinition, TargetSpec}

  def setup do
    {a, b, setup} = PremeAgents.Demo.setup()
    {:ok, zero} = Preme.ManaCost.parse("{0}")

    cards =
      for c <- Map.values(setup[:card_store].by_oracle_id) do
        case c.types do
          [:land] ->
            %{
              c
              | abilities: [
                  %{
                    id: {:line, 1},
                    line: 1,
                    kind: :replacement,
                    event: :enters_battlefield,
                    applies_to: :self,
                    replace_with: {:optional, {:pay_life, 2}, [], [:tapped]}
                  }
                ]
            }

          _ ->
            i = String.to_integer(String.last(c.name))

            if i <= 3 do
              special =
                if i == 1,
                  do: [],
                  else: [
                    %{
                      id: {:line, 1},
                      line: 1,
                      kind: if(i == 2, do: :kicker, else: :buyback),
                      cost: [{:mana, %{generic: 1}}]
                    }
                  ]

              spell = %{
                id: {:line, 2},
                line: 2,
                kind: :spell,
                targets: [%TargetSpec{id: :t1, filter: :player, count: 1}],
                effect:
                  {:seq,
                   [{:deal_damage, {:slot, :t1}, 2}, {:may, :controller, {:mill, :controller, 1}}]}
              }

              %CardDefinition{
                oracle_id: c.oracle_id,
                name: c.name,
                layout: "normal",
                types: [:sorcery],
                mana_value: 0,
                mana_cost: zero,
                abilities: special ++ [spell],
                supported?: true
              }
            else
              %{c | mana_value: 0, mana_cost: zero, power: 5, toughness: 2}
            end
        end
      end

    store = CardStore.new(cards)
    {[{"fixed", a, b}], [card_store: store, pool: Preme.Deck.Pool.from_supported(store)]}
  end

  def score(req) do
    {:ok,
     Map.new(req.questions, fn {key, q} ->
       value =
         case q["type"] do
           "choice" ->
             weights =
               for {k, a, _, _} <- req.items do
                 w =
                   case a do
                     :pass_priority -> 0.1
                     {:play_land, _} -> 5
                     {:play_land, _, _} -> 5
                     m when is_map(m) -> map_size(m) + 0.2
                     _ -> 1
                   end

                 {k, w + :erlang.phash2(a, 1000) / 1000}
               end

             total = Enum.sum_by(weights, &elem(&1, 1))
             %{"probabilities" => Map.new(weights, fn {k, w} -> {k, w / total} end)}

           "noul" ->
             first =
               req.kind == :mulligan and Process.put({:mull, req.proj.viewer_id}, true) == nil

             %{"noul" => if(first or req.kind == :choose_buyback, do: 0.21, else: 0.78)}

           "score" ->
             %{"score" => 2.0}
         end

       {key, value}
     end)}
  end

  def game({[{"fixed", a, b}], setup}, seed) do
    for seat <- ["seat1", "seat2"], do: Process.delete({:mull, seat})

    opts = [
      id: "fixed-#{seed}",
      matchup_id: "fixed",
      seed: seed,
      max_turns: 20,
      seat1_backend: :local,
      seat2_backend: :local,
      seat1_client_opts: [local_scorer: &score/1],
      seat2_client_opts: [local_scorer: &score/1]
    ]

    PremeAgents.record_with_diagnostics(a, b, opts ++ setup)
  end
end

defmodule PremeMl.RowCheckTest do
  use ExUnit.Case
  alias PremeMl.{FixedGames, RecordingGate, RowCheck}
  @tag :tmp_dir
  test "every row kind is independently checked before dataset admission", %{tmp_dir: dir} do
    suite = FixedGames.setup()
    store = elem(suite, 1)[:card_store]

    for seed <- [1, 2] do
      {:ok, r, d} = FixedGames.game(suite, seed)
      for seat <- ["seat1", "seat2"], do: Process.delete({:mull, seat})

      for %{decision: d} <- r.beats, is_map(d), pr <- d.prompt_requests do
        req = %{
          questions: pr.questions,
          kind: d.kind,
          proj: %{viewer_id: d.player_id},
          items: for({k, x} <- pr.offered_actions, do: {k, x, nil, nil})
        }

        {:ok, direct} = FixedGames.score(req)
        assert direct == pr.answers
      end

      path = Path.join([dir, "replays", r.id <> ".json.gz"])
      File.mkdir_p!(Path.dirname(path))
      {:ok, _} = PremeAgents.Replay.save!(r, path)

      Preme.Playtest.Reproducer.save_bundle(
        Path.join([dir, "ledger", "repro", r.id]),
        d.decks,
        d,
        %{
          game_id: r.id,
          matchup_id: r.matchup_id,
          discovery_source: :game_first,
          card_store_digest: d.card_store_digest,
          replay_sha256: RecordingGate.fingerprint(File.read!(path)),
          provenance: d.provenance
        }
      )
    end

    assert_raise ArgumentError, ~r/row check/, fn -> RowCheck.load_fixture!(dir, store) end
    games = RowCheck.check_fixture_batch!(dir, suite)
    kinds = MapSet.new(Enum.flat_map(games, &Map.keys(&1.kinds)))

    assert kinds ==
             MapSet.new(
               ~w(priority choose_targets mulligan_decision mulligan_bottom declare_attackers declare_blockers confirm_may choose_kicker choose_buyback pay_optional_cost)a
             )

    assert_raise ArgumentError, fn -> RowCheck.load!(dir, store) end

    results =
      for p <- RowCheck.paths(dir),
          do: PremeMl.NativeNN.TeacherBridge.build_for_check([p], suite, log?: false)

    loaded = RowCheck.load_fixture!(dir, store)

    compared = RowCheck.compared_fields()
    # Prompt metadata is derived by projection. Actions and prompt source are checked separately.
    skipped = %{prompt: "projection-specific prompt metadata"}

    for row <- loaded.train_rows ++ loaded.val_rows do
      assert Enum.sort(Map.keys(row.request.state)) ==
               Enum.sort(compared.state ++ Map.keys(skipped))
    end

    for split <- [:train_rows, :val_rows],
        do: assert(loaded[split] == Enum.flat_map(results, & &1[split]))

    for file <- ["checked-rows.etf", "replays/fixed-1.json.gz.verification.json"] do
      file = Path.join(dir, file)
      old = File.read!(file)
      File.write!(file, old <> " ")
      assert_raise ArgumentError, fn -> RowCheck.load_fixture!(dir, store) end
      File.write!(file, old)
    end

    extra = Path.join(dir, "replays/extra.json.gz")
    File.cp!(hd(RowCheck.paths(dir)), extra)
    assert_raise ArgumentError, fn -> RowCheck.load_fixture!(dir, store) end
    File.rm!(extra)
    path = hd(RowCheck.paths(dir))
    {:ok, replay} = PremeAgents.Replay.load(path)

    [bundle_path] =
      Path.wildcard(Path.join([dir, "ledger", "repro", replay.id, "findings", "*.etf"]))

    bundle = :erlang.binary_to_term(File.read!(bundle_path))
    one = PremeMl.NativeNN.TeacherBridge.build_for_check([path], suite, log?: false)
    [row | rest] = one.train_rows ++ one.val_rows

    for corrupt <- [
          rest,
          [row, row | rest],
          [%{row | value_target: 1 - row.value_target} | rest],
          [%{row | answer: :wrong} | rest],
          [%{row | probabilities: Enum.reverse(row.probabilities)} | rest]
        ] do
      assert_raise RuntimeError, fn ->
        RowCheck.check!(bundle, replay, elem(suite, 1)[:card_store], corrupt)
      end
    end

    File.write!(hd(RowCheck.paths(dir)), "changed")
    assert_raise ArgumentError, ~r/stale/, fn -> RowCheck.load_fixture!(dir, store) end
  end

  test "an attached Aura keeps otherwise equal attackers distinct" do
    state = %{
      nodes: %{1 => %{}, 2 => %{}, 3 => %{types: [:enchantment]}},
      edges: [{3, :attached_to, {:object, 1}}]
    }

    plan = %{1 => {:player, "seat2"}}

    [row] =
      PremeMl.NativeNN.TeacherBridge.decompose_joint_combat(
        state,
        :declare_attackers,
        [1, 2],
        [{plan, 0.8}, {%{}, 0.2}],
        plan,
        1.0
      )

    assert row.request.source == 1
    assert_in_delta Enum.at(row.probabilities, row.selected), 0.8, 1.0e-6
  end
end

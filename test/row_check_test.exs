defmodule PremeMl.FixedGames do
  alias Preme.{CardStore, CardDefinition, TargetSpec}

  def setup(creature_abilities \\ []) do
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
              %{
                c
                | mana_value: 0,
                  mana_cost: zero,
                  power: 5,
                  toughness: 2,
                  abilities: creature_abilities
              }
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

  defp target_game(suite) do
    {:ok, replay, d} = FixedGames.game(suite, 1)
    decks = Map.new(d.decks, fn {p, cards} -> {p, Enum.map(cards, & &1.name)} end)
    bundle = Map.put(d, :deck_names, decks)
    result = PremeMl.NativeNN.TeacherBridge.build_game!(replay, suite)
    {bundle, replay, elem(suite, 1)[:card_store], result.train_rows ++ result.val_rows}
  end

  test "a dies trigger asks for a target without exposing its departed source" do
    trigger = %{
      id: {:line, 1},
      line: 1,
      kind: :triggered,
      event: :dies,
      filter: :self,
      targets: [%Preme.TargetSpec{id: :t1, filter: :player, count: 1}],
      effect: {:deal_damage, {:slot, :t1}, 1}
    }

    {bundle, replay, store, rows} = target_game(FixedGames.setup([trigger]))
    i = Enum.find_index(rows, &(&1.request.kind == :choose_targets and is_nil(&1.request.source)))
    assert is_integer(i)
    assert :ok = RowCheck.check!(bundle, replay, store, rows)

    # Inventing an invisible/departed source ID on a dies trigger must be refused.
    invented_id = hd(Map.keys(Enum.at(rows, i).request.state.nodes))
    invented = List.update_at(rows, i, &put_in(&1.request.source, invented_id))

    assert_raise RuntimeError, ~r/wrong source/, fn ->
      RowCheck.check!(bundle, replay, store, invented)
    end
  end

  test "a visible target prompt source cannot be omitted" do
    {bundle, replay, store, rows} = target_game(FixedGames.setup())

    i =
      Enum.find_index(rows, fn %{request: rq} ->
        rq.kind == :choose_targets and is_map_key(rq.state.nodes, rq.source)
      end)

    assert is_integer(i)
    changed = List.update_at(rows, i, &put_in(&1.request.source, nil))

    assert_raise RuntimeError, ~r/wrong source/, fn ->
      RowCheck.check!(bundle, replay, store, changed)
    end
  end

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
          do: PremeMl.NativeNN.TeacherBridge.build_fixture(p, suite)

    loaded = RowCheck.load_fixture!(dir, store)

    expected = %{
      player: ~w(life mana_pool mana_supply hand_size library_size counters)a,
      state:
        ~w(version viewer turn step active phase priority passed combat blocked prompt players nodes edges)a,
      object:
        ~w(zone owner_id controller_id tapped? damage_marked counters kind face_down? power toughness loyalty defense mana_value types supertypes subtypes colors mana_cost printed abilities keywords keyword_spec repeatable_mana_colors summoning_sick? renowned? token? position stack)a,
      prompt:
        ~w(min max count min_targets max_targets optional? has_x? face_down_count earlier_choices)a,
      request: ~w(kind source assigned actions)a,
      row: ~w(value_target selected answer probabilities step_subcount teacher)a
    }

    assert Map.new(expected, fn {k, v} -> {k, Enum.sort(v)} end) ==
             Map.new(PremeMl.RowVerifier.compared_fields(), fn {k, v} -> {k, Enum.sort(v)} end)

    for r <- loaded.train_rows ++ loaded.val_rows do
      st = r.request.state
      assert Map.keys(r) -- [:request | expected.row] == []
      assert Map.keys(r.request) -- [:state | expected.request] == []
      assert Map.keys(st) -- expected.state == []
      assert Map.keys(st.prompt) -- expected.prompt == []
      for p <- Map.values(st.players), do: assert(Map.keys(p) -- expected.player == [])
      for n <- Map.values(st.nodes), do: assert(Map.keys(n) -- expected.object == [])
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

    receipt = Path.join(dir, "row-check.json")
    original = File.read!(receipt)
    stamp = Jason.decode!(original)
    File.write!(receipt, Jason.encode!(%{stamp | "mode" => "verified", "clean" => false}))
    assert_raise ArgumentError, ~r/missing, dirty/, fn -> RowCheck.load!(dir, store) end
    File.write!(receipt, original)

    assert_raise ArgumentError, ~r/missing, dirty/, fn ->
      RowCheck.load_fixture!(dir, Preme.CardStore.new([]))
    end

    # An empty index makes tracked files appear untracked without touching the checkout.
    index = System.get_env("GIT_INDEX_FILE")

    try do
      System.put_env("GIT_INDEX_FILE", Path.join(dir, "empty-index"))
      RowCheck.check_fixture_batch!(dir, suite)
      refute Jason.decode!(File.read!(receipt))["clean"]
    after
      if index,
        do: System.put_env("GIT_INDEX_FILE", index),
        else: System.delete_env("GIT_INDEX_FILE")
    end

    File.write!(
      receipt,
      Jason.encode!(Map.put(Jason.decode!(original), "commit", String.duplicate("0", 40)))
    )

    assert_raise ArgumentError, fn -> RowCheck.load_fixture!(dir, store) end
    File.write!(receipt, original)
    extra = Path.join(dir, "replays/extra.json.gz")
    File.cp!(hd(RowCheck.paths(dir)), extra)
    assert_raise ArgumentError, fn -> RowCheck.load_fixture!(dir, store) end
    copy = Path.join(dir, "ledger/repro/extra")
    File.cp_r!(Path.join(dir, "ledger/repro/fixed-1"), copy)

    assert_raise ArgumentError, ~r/duplicate game/, fn ->
      RowCheck.check_fixture_batch!(dir, suite)
    end

    File.rm!(extra)
    RowCheck.check_fixture_batch!(dir, suite)
    path = hd(RowCheck.paths(dir))
    {:ok, replay} = PremeAgents.Replay.load(path)

    [bundle_path] =
      Path.wildcard(Path.join([dir, "ledger", "repro", replay.id, "findings", "*.etf"]))

    bundle = :erlang.binary_to_term(File.read!(bundle_path))
    one = PremeMl.NativeNN.TeacherBridge.build_fixture(path, suite)
    [row | rest] = one.train_rows ++ one.val_rows
    bytes = File.read!(path)
    [{seat, config} | _] = Map.to_list(replay.seats)
    hosted = put_in(replay.seats[seat], %{config | backend: :gemini})
    PremeAgents.Replay.save!(hosted, path)

    assert_raise ArgumentError, ~r/hosted teachers/, fn ->
      RowCheck.check_fixture_batch!(dir, suite)
    end

    File.write!(path, bytes)

    # Play the opening decision through the policy callback used by Native.play.
    decks =
      Map.new(bundle.deck_names, fn {pid, names} ->
        {pid, Enum.map(names, &Map.fetch!(store.by_name, &1))}
      end)

    {:awaiting_input, _, _, initial, _} =
      Preme.Playtest.Attempt.new_game(store, decks, bundle.turn_order, bundle.seed)

    [a | _] = bundle.attempts

    {{:ok, gs, _}, _, _} =
      Preme.Playtest.Session.run(Preme.Playtest.Session.new(), initial, a.player_id, a.action,
        card_store: store
      )

    pid = gs.pending_prompt.player_id

    {mod, ctx} =
      PremeMl.Native.seat(fn rq ->
        send(self(), {:native, rq})
        List.duplicate(1.0, length(rq.actions))
      end)

    mod.answer_prompt(
      Preme.Projection.for_player(gs, pid),
      Preme.Projection.describe_prompt(gs, pid),
      [%{type: :draw_card, player_id: pid}],
      Map.put(ctx, :card_store, store)
    )

    assert_received {:native, rq}
    assert rq == row.request

    [p, q] = row.probabilities

    for corrupt <- [
          Enum.drop([row | rest], -1),
          [%{row | probabilities: [p + 0.02, q - 0.02]} | rest],
          rest,
          [Map.put(row, :value_weight, 0.0) | rest],
          [Map.put(row, :policy_weight, 0.0) | rest],
          [row, row | rest],
          [%{row | value_target: 1 - row.value_target} | rest],
          [%{row | answer: :wrong} | rest],
          [%{row | probabilities: Enum.reverse(row.probabilities)} | rest]
        ] do
      assert_raise RuntimeError, fn ->
        RowCheck.check!(bundle, replay, elem(suite, 1)[:card_store], corrupt)
      end
    end

    rows = [row | rest]
    id = hd(Map.keys(row.request.state.nodes))
    player = row.request.state.viewer

    roots = %{
      row: [],
      request: [:request],
      state: [:request, :state],
      player: [:request, :state, :players, player],
      object: [:request, :state, :nodes, id],
      prompt: [:request, :state, :prompt]
    }

    for {group, fields} <- expected, key <- fields do
      path = roots[group] ++ [key]

      bad =
        case key do
          :probabilities -> Enum.reverse(row.probabilities)
          :selected -> -1
          :actions -> []
          k when k in [:players, :nodes] -> %{}
          :edges -> [{99, :attached_to, {:object, 1}}]
          _ -> :bad
        end

      assert_raise RuntimeError, fn ->
        RowCheck.check!(bundle, replay, store, [put_in(row, path, bad) | rest])
      end
    end

    i =
      Enum.find_index(
        rows,
        &(&1.request.kind in [:declare_attackers, :declare_blockers] and
            &1.request.assigned != %{})
      )

    assert is_integer(i)

    for key <- [:source, :assigned] do
      bad = List.update_at(rows, i, &put_in(&1, [:request, key], :bad))
      assert_raise RuntimeError, fn -> RowCheck.check!(bundle, replay, store, bad) end
    end

    changed =
      update_in(bundle.attempts, &List.update_at(&1, 0, fn a -> %{a | outcome: :wrong} end))

    assert_raise RuntimeError, ~r/attempt diverged/, fn ->
      RowCheck.check!(changed, replay, store, rows)
    end

    File.write!(hd(RowCheck.paths(dir)), "changed")
    assert_raise ArgumentError, ~r/stale/, fn -> RowCheck.load_fixture!(dir, store) end

    # Mismatch the bridge's label with the raw teacher answer without affecting game actions.
    bad =
      update_in(replay.beats, fn beats ->
        Enum.map(beats, fn
          %{decision: %{kind: :mulligan} = d} = beat -> %{beat | decision: %{d | yes_prob: 0.5}}
          beat -> beat
        end)
      end)

    {:ok, _} = PremeAgents.Replay.save!(bad, path)
    bundle = put_in(bundle.meta.replay_sha256, RecordingGate.fingerprint(File.read!(path)))
    File.write!(bundle_path, :erlang.term_to_binary(bundle))

    assert_raise RuntimeError, ~r/wrong mulligan_decision/, fn ->
      RowCheck.check_fixture_batch!(dir, suite)
    end

    for file <- ["checked-rows.etf", "row-check.json"],
        do: refute(File.exists?(Path.join(dir, file)))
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

  test "a stack ability only links to live visible sources, retaining its other targets" do
    ability = %{
      kind: :ability,
      stack_data: %{source_object_id: 286, targets: %{a: [{:object, 246}]}}
    }

    state = %{zones: %{stack: [257]}, objects: %{257 => ability}}
    assert PremeMl.RowVerifier.stack_links(state, [257, 246]) == [{257, :targets, {:object, 246}}]

    assert PremeMl.RowVerifier.stack_links(state, [257, 246, 286]) ==
             [{257, :source, {:object, 286}}, {257, :targets, {:object, 246}}]

    assert PremeMl.RowVerifier.stack_links(state, [257]) == [{257, :targets, {:object, nil}}]
  end

  test "seven interchangeable attackers use exact sampling without replacement" do
    ids = Enum.to_list(1..7)
    state = %{nodes: Map.new(ids, &{&1, %{}}), edges: []}
    target = {:player, "seat2"}
    plan = Map.new(1..3, &{&1, target})

    rows =
      PremeMl.NativeNN.TeacherBridge.decompose_joint_combat(
        state,
        :declare_attackers,
        ids,
        [{plan, 0.9}, {%{}, 0.1}],
        plan,
        1.0
      )

    assert length(rows) == 7
    [first, second | _] = rows
    assert_in_delta Enum.at(first.probabilities, first.selected), 0.9 * 3 / 7, 1.0e-9
    assert_in_delta Enum.at(second.probabilities, second.selected), 2 / 6, 1.0e-9
  end
end

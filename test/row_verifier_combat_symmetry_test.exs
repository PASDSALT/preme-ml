defmodule PremeMl.RowVerifierCombatSymmetryTest do
  @moduledoc """
  Regression and specification tests for `PremeMl.RowVerifier` combat candidate
  interchangeability and independent conditional probability verification.

  Covers:
    * Reciprocal Layer 6 keyword and ability grants (different grant source IDs)
    * Summoning sickness distinction on `:declare_blockers`
    * Differing attachments (attached vs unattached, identical Auras with distinct
      grant source IDs, and same-named attachments with differing live state)
    * Genuine ability differences (printed abilities, granted keywords, and live
      non-mana granted abilities)
    * Object ID permutations
    * Asymmetric plan distributions on otherwise interchangeable creatures
    * Conditioning on earlier choices across 3 interchangeable creatures
    * Corrupted probability and corrupted selection refusal
    * Explicit cross-checks against `PremeAgents.ActionDedup` (producer) and
      `PremeMl.NativeNN.TeacherBridge` (native) grouping semantics
  """

  use ExUnit.Case

  alias Preme.{CardDefinition, CardStore, ContinuousEffect, Engine, ManaCost, Projection}
  alias Preme.Deck.Pool
  alias PremeAgents.{ActionDedup, CoordinatedDecision}
  alias PremeAgents.Decks.Deck
  alias PremeMl.{RecordingGate, RowCheck, RowVerifier}
  alias PremeMl.Native.State
  alias PremeMl.NativeNN.TeacherBridge

  defp zero_cost do
    {:ok, zero} = ManaCost.parse("{0}")
    zero
  end

  defp goblin_lord(opts \\ []) do
    name = Keyword.get(opts, :name, "Synthetic Chieftain")
    grant_kw = Keyword.get(opts, :grant_kw, :haste)
    own_kws = Keyword.get(opts, :own_kws, [:haste])
    extra_abilities = Keyword.get(opts, :extra_abilities, [])

    own_kw_ab =
      if own_kws == [],
        do: [],
        else: [%{id: {:line, 1}, line: 1, kind: :keyword, keywords: own_kws}]

    static_ab = %{
      id: {:line, 2},
      line: 2,
      kind: :static,
      text: "Other Goblin creatures you control get +1/+1 and have #{grant_kw}.",
      filter:
        {:and,
         [:other, :permanent, {:type, :creature}, {:subtype, "Goblin"}, {:controller, :you}]},
      modifications: [layer7c: {:modify_pt, {1, 1}}, layer6: {:grant_keyword, grant_kw}],
      source_zones: [:battlefield]
    }

    %CardDefinition{
      oracle_id: "sym-#{name}",
      name: name,
      layout: "normal",
      types: [:creature],
      subtypes: ["Goblin"],
      colors: [:red],
      mana_cost: zero_cost(),
      mana_value: 0,
      power: 2,
      toughness: 2,
      supported?: true,
      abilities: own_kw_ab ++ [static_ab] ++ extra_abilities
    }
  end

  defp creature(name, opts \\ []) do
    %CardDefinition{
      oracle_id: "sym-#{name}",
      name: name,
      layout: "normal",
      types: [:creature],
      subtypes: Keyword.get(opts, :subtypes, ["Bear"]),
      colors: Keyword.get(opts, :colors, [:green]),
      mana_cost: Keyword.get(opts, :mana_cost, zero_cost()),
      mana_value: Keyword.get(opts, :mana_value, 0),
      power: Keyword.get(opts, :power, 2),
      toughness: Keyword.get(opts, :toughness, 2),
      supported?: true,
      abilities: Keyword.get(opts, :abilities, [])
    }
  end

  defp aura(name, abilities) do
    %CardDefinition{
      oracle_id: "sym-#{name}",
      name: name,
      layout: "normal",
      types: [:enchantment],
      subtypes: ["Aura"],
      colors: [:white],
      mana_cost: zero_cost(),
      mana_value: 0,
      supported?: true,
      abilities: abilities
    }
  end

  defp equipment(name, abilities \\ []) do
    %CardDefinition{
      oracle_id: "sym-#{name}",
      name: name,
      layout: "normal",
      types: [:artifact],
      subtypes: ["Equipment"],
      colors: [],
      mana_cost: zero_cost(),
      mana_value: 0,
      supported?: true,
      abilities: abilities
    }
  end

  defp basic_mountain do
    %CardDefinition{
      oracle_id: "sym-mountain",
      name: "Mountain",
      layout: "normal",
      supertypes: [:basic],
      types: [:land],
      subtypes: ["Mountain"],
      mana_value: 0,
      supported?: true,
      abilities: []
    }
  end

  defp cantrip(idx) do
    %CardDefinition{
      oracle_id: "sym-cantrip-#{idx}",
      name: "Zero Draw #{idx}",
      layout: "normal",
      types: [:sorcery],
      mana_cost: zero_cost(),
      mana_value: 0,
      supported?: true,
      abilities: [
        %{
          id: {:line, 1},
          line: 1,
          kind: :spell,
          targets: [],
          effect: {:draw_cards, :controller, 2}
        }
      ]
    }
  end

  defp deck(name, entries) when is_list(entries) do
    total = Enum.sum_by(entries, &elem(&1, 1))

    %Deck{
      id: String.downcase(name),
      name: name,
      by: "test",
      credit: "test",
      total_cards: total,
      cards: Enum.map(entries, fn {c, n} -> %{card: c.name, count: n} end)
    }
  end

  defp store_from_state(state) do
    state.objects
    |> Map.values()
    |> Enum.map(& &1.base)
    |> Enum.uniq_by(& &1.oracle_id)
    |> CardStore.new()
  end

  defp save_fixture_game(dir, replay, diag) do
    path = Path.join([dir, "replays", replay.id <> ".json.gz"])
    File.mkdir_p!(Path.dirname(path))
    {:ok, _} = PremeAgents.Replay.save!(replay, path)

    Preme.Playtest.Reproducer.save_bundle(
      Path.join([dir, "ledger", "repro", replay.id]),
      diag.decks,
      diag,
      %{
        game_id: replay.id,
        matchup_id: replay.matchup_id,
        discovery_source: :game_first,
        card_store_digest: diag.card_store_digest,
        replay_sha256: RecordingGate.fingerprint(File.read!(path)),
        provenance: diag.provenance
      }
    )

    path
  end

  defp with_combat_prompt(state, kind, player_id, candidates) do
    prompt = %Preme.Prompt{
      id: 99,
      player_id: player_id,
      kind: kind,
      message: "combat",
      options: %{candidates: candidates},
      continuation: nil
    }

    %{state | pending_prompt: prompt}
  end

  defp canonical_groups(groups) do
    groups |> Enum.map(&Enum.sort/1) |> Enum.sort()
  end

  defp producer_groups(state, player_id, ids) do
    proj = Projection.for_player(state, player_id)
    by_id = Preme.Playtest.StateFormatter.index_objects(proj)
    ctx = ActionDedup.equivalence_context(proj, combat_individuals?: false)

    ids
    |> Enum.group_by(&ActionDedup.object_equivalence_key(Map.get(by_id, &1), &1, ctx))
    |> Map.values()
    |> canonical_groups()
  end

  defp producer_attack_plan_count(state, player_id, ids) do
    proj = Projection.for_player(state, player_id)
    opp = Enum.find(Map.keys(proj.players), &(&1 != player_id))

    pretty = fn
      %{name: n}, _ -> n
      {:player, p}, _ -> p
      other, _ -> inspect(other)
    end

    {:joint, plans} =
      CoordinatedDecision.plan_attackers(proj, ids, [{:player, opp}], pretty, [])

    length(plans)
  end

  defp native_groups(state, player_id, ids, store) do
    proj = Projection.for_player(state, player_id)
    ns = State.build(proj, [], store)

    ids
    |> Enum.group_by(fn cid ->
      n = Map.fetch!(ns.nodes, cid)

      attached =
        for {aid, :attached_to, {:object, ^cid}} <- ns.edges,
            do: Map.drop(Map.fetch!(ns.nodes, aid), [:position])

      {Map.drop(n, [:position]), Enum.sort(attached)}
    end)
    |> Map.values()
    |> canonical_groups()
  end

  defp bf_oids_for(state, controller, name) do
    state.zones.battlefield
    |> Enum.filter(fn oid ->
      o = state.objects[oid]
      o.controller_id == controller and o.base.name == name
    end)
    |> Enum.sort()
  end

  @tag :tmp_dir
  test "reciprocal Layer 6 keyword grants pass end-to-end RowCheck and reject corrupted probabilities or selections",
       %{tmp_dir: dir} do
    lord = goblin_lord()
    mtn = basic_mountain()
    draws = for i <- 1..14, do: cantrip(i)
    store = CardStore.new([lord, mtn | draws])
    pool = Pool.from_supported(store)
    d1 = deck("Lords", [{lord, 4} | Enum.map(draws, &{&1, 4})])
    d2 = deck("Mountains", [{mtn, 60}])
    setup = [card_store: store, pool: pool]
    suite = {[{"lords", d1, d2}], setup}

    # Cast draw spells until 2 lords are on battlefield, cast 2 lords, then pass to combat.
    # Known representative plan distribution on the 2-lord attack offer:
    #   P(0) = 0.2, P(1) = 0.3, P(2) = 0.5.
    scorer = fn req ->
      ans =
        Map.new(req.questions, fn {qk, q} ->
          val =
            case {q["type"], req.kind} do
              {"choice", :priority} ->
                my_lords_on_bf =
                  Enum.count(req.proj.battlefield, fn o ->
                    o.controller_id == req.proj.viewer_id and o.name == "Synthetic Chieftain"
                  end)

                hand_by_id =
                  Map.new(req.proj.players[req.proj.viewer_id].hand || [], &{&1.object_id, &1})

                ps =
                  Enum.map(req.items, fn {k, a, _, _} ->
                    w =
                      case a do
                        {:cast_spell, oid, _} when my_lords_on_bf < 2 ->
                          if get_in(hand_by_id, [oid, :name]) == "Synthetic Chieftain",
                            do: 20.0,
                            else: 5.0

                        :pass_priority ->
                          1.0

                        _ ->
                          0.05
                      end

                    {k, w}
                  end)

                z = Enum.sum_by(ps, &elem(&1, 1))
                %{"probabilities" => Map.new(ps, fn {k, w} -> {k, w / z} end)}

              {"choice", :attackers} ->
                weights =
                  Enum.map(req.items, fn {k, plan, _, _} ->
                    w =
                      case map_size(plan) do
                        0 -> 0.2
                        1 -> 0.3
                        2 -> 0.5
                        _ -> 0.1
                      end

                    {k, w}
                  end)

                z = Enum.sum_by(weights, &elem(&1, 1))
                %{"probabilities" => Map.new(weights, fn {k, w} -> {k, w / z} end)}

              {"choice", _} ->
                ks = Map.keys(q["criteria"])
                %{"probabilities" => Map.new(ks, &{&1, 1.0 / length(ks)})}

              {"noul", _} ->
                %{"noul" => 0.9}

              {"score", _} ->
                %{"score" => 2.0}
            end

          {qk, val}
        end)

      {:ok, ans}
    end

    {:ok, replay, diag} =
      PremeAgents.record_with_diagnostics(
        d1,
        d2,
        [
          id: "lords-g01",
          matchup_id: "lords",
          seed: 7,
          max_turns: 20,
          seat1_backend: :local,
          seat2_backend: :heuristic,
          seat1_client_opts: [local_scorer: scorer],
          seat2_client_opts: []
        ] ++ setup
      )

    assert replay.result.outcome == "win"
    assert replay.result.winner_player_id == "seat1"

    save_fixture_game(dir, replay, diag)

    built = TeacherBridge.build_game!(replay, suite)
    all_rows = built.train_rows ++ built.val_rows
    atk_idx = Enum.find_index(all_rows, &(&1.request.kind == :declare_attackers))
    assert is_integer(atk_idx)

    # Independent exact conditionals for exchangeable pair {L1, L2} with P(0)=0.2, P(1)=0.3, P(2)=0.5:
    #   L1: P(nil) = 0.2 + 0.5*0.3 = 0.35, P(atk) = 0.5*0.3 + 0.5 = 0.65.
    #   L2 | L1=atk: P(nil) = (0.5*0.3)/0.65 = 3/13, P(atk) = 0.5/0.65 = 10/13.
    r1 = Enum.at(all_rows, atk_idx)
    r2 = Enum.at(all_rows, atk_idx + 1)
    assert r1.step_subcount == 2
    assert r2.step_subcount == 2
    assert_in_delta Enum.at(r1.probabilities, 0), 0.35, 1.0e-9
    assert_in_delta Enum.at(r1.probabilities, 1), 0.65, 1.0e-9
    assert_in_delta Enum.at(r2.probabilities, 0), 3.0 / 13.0, 1.0e-9
    assert_in_delta Enum.at(r2.probabilities, 1), 10.0 / 13.0, 1.0e-9

    # Production fixture RowCheck + load must pass cleanly.
    games = RowCheck.check_fixture_batch!(dir, suite)
    assert length(games) == 1
    loaded = RowCheck.load_fixture!(dir, store)
    assert loaded.train_rows ++ loaded.val_rows == all_rows

    # Fault injections: corrupted probability and corrupted selection MUST fail RowVerifier.check!.
    [bp] = Path.wildcard(Path.join([dir, "ledger", "repro", "lords-g01", "findings", "*.etf"]))
    bundle = bp |> File.read!() |> :erlang.binary_to_term()

    # Old buggy un-symmetrized probabilities [0.2, 0.8] must now be refused.
    bad_prob_rows = List.update_at(all_rows, atk_idx, &%{&1 | probabilities: [0.2, 0.8]})

    assert_raise RuntimeError, ~r/wrong declare_attackers row/, fn ->
      RowVerifier.check!(bundle, replay, store, bad_prob_rows)
    end

    # Corrupted conditional on second creature must be refused.
    bad_cond_rows = List.update_at(all_rows, atk_idx + 1, &%{&1 | probabilities: [0.5, 0.5]})

    assert_raise RuntimeError, ~r/wrong declare_attackers row/, fn ->
      RowVerifier.check!(bundle, replay, store, bad_cond_rows)
    end

    # Corrupted selection index or answer must be refused.
    bad_sel_rows = List.update_at(all_rows, atk_idx, &%{&1 | selected: 0})

    assert_raise RuntimeError, ~r/wrong declare_attackers row/, fn ->
      RowVerifier.check!(bundle, replay, store, bad_sel_rows)
    end

    bad_ans_rows = List.update_at(all_rows, atk_idx, &%{&1 | answer: nil})

    assert_raise RuntimeError, ~r/wrong declare_attackers row/, fn ->
      RowVerifier.check!(bundle, replay, store, bad_ans_rows)
    end
  end

  test "different grant source IDs (redundant keyword, new keyword, and granted activated ability) preserve interchangeability" do
    # 1. Reciprocal redundant keyword grant (two Chieftains granting :haste to each other)
    lord = goblin_lord(name: "Chieftain", own_kws: [:haste], grant_kw: :haste)

    {:ok, st_red, _} =
      Engine.from_setup(%{
        turn_order: ["seat1", "seat2"],
        active_player_id: "seat1",
        step: :declare_attackers,
        seed: 1,
        players: %{
          "seat1" => %{battlefield: [%{card_def: lord}, %{card_def: lord}]},
          "seat2" => %{}
        }
      })

    store_red = store_from_state(st_red)
    [l1, l2] = bf_oids_for(st_red, "seat1", "Chieftain")
    # Confirm raw layered abilities actually carry distinct from_object_id stamps!
    chars_red = Preme.Layers.evaluate_all(st_red)
    refute chars_red[l1].abilities == chars_red[l2].abilities

    assert canonical_groups(RowVerifier.combat_groups(st_red, [l1, l2], store_red)) == [[l1, l2]]
    assert producer_groups(st_red, "seat1", [l1, l2]) == [[l1, l2]]
    assert native_groups(st_red, "seat1", [l1, l2], store_red) == [[l1, l2]]

    # 2. Reciprocal NON-redundant new keyword grant (two lords without printed vigilance granting vigilance)
    # AND reciprocal granted activated ability ("Other Goblins have '{T}: Draw a card'").
    granted_draw = %{
      kind: :activated,
      cost: [:tap],
      targets: [],
      effect: {:draw_cards, :controller, 1},
      source_zones: [:battlefield],
      text: "{T}: Draw a card."
    }

    grant_lord =
      goblin_lord(
        name: "Vigilant Lord",
        own_kws: [:haste],
        grant_kw: :vigilance,
        extra_abilities: [
          %{
            id: {:line, 3},
            line: 3,
            kind: :static,
            text: "Other Goblin creatures you control have \"{T}: Draw a card.\"",
            filter:
              {:and,
               [:other, :permanent, {:type, :creature}, {:subtype, "Goblin"}, {:controller, :you}]},
            modifications: [layer6: {:grant_ability, granted_draw}],
            source_zones: [:battlefield]
          }
        ]
      )

    {:ok, st_new, _} =
      Engine.from_setup(%{
        turn_order: ["seat1", "seat2"],
        active_player_id: "seat1",
        step: :declare_attackers,
        seed: 2,
        players: %{
          "seat1" => %{battlefield: [%{card_def: grant_lord}, %{card_def: grant_lord}]},
          "seat2" => %{}
        }
      })

    store_new = store_from_state(st_new)
    [v1, v2] = bf_oids_for(st_new, "seat1", "Vigilant Lord")

    assert canonical_groups(RowVerifier.combat_groups(st_new, [v1, v2], store_new)) == [[v1, v2]]
    assert native_groups(st_new, "seat1", [v1, v2], store_new) == [[v1, v2]]
    assert producer_groups(st_new, "seat1", [v1, v2]) == [[v1, v2]]
    assert producer_attack_plan_count(st_new, "seat1", [v1, v2]) == 3
  end

  test "summoning sickness distinguishes otherwise identical blockers in producer, native, and RowVerifier" do
    mana_elf =
      creature("Mana Elf",
        subtypes: ["Elf"],
        power: 1,
        toughness: 1,
        abilities: [
          %{
            id: {:line, 1},
            line: 1,
            kind: :activated,
            cost: [:tap],
            targets: [],
            effect: {:add_mana, %{G: 1}, 1},
            source_zones: [:battlefield],
            text: "{T}: Add {G}."
          }
        ]
      )

    attacker = creature("Goblin Raider", subtypes: ["Goblin"], power: 2, toughness: 2)

    {:ok, st0, _} =
      Engine.from_setup(%{
        turn_order: ["seat1", "seat2"],
        active_player_id: "seat1",
        turn_number: 3,
        step: :declare_blockers,
        seed: 3,
        players: %{
          "seat1" => %{battlefield: [%{card_def: attacker}]},
          "seat2" => %{battlefield: [%{card_def: mana_elf}, %{card_def: mana_elf}]}
        }
      })

    [atk_id] = bf_oids_for(st0, "seat1", "Goblin Raider")
    [elf_old, elf_sick] = bf_oids_for(st0, "seat2", "Mana Elf")

    # Make elf_old non-summoning-sick (controlled since turn start) and elf_sick summoning-sick (entered this turn).
    st =
      st0
      |> put_in(
        [Access.key(:objects), elf_old, Access.key(:controlled_since_turn_start)],
        "seat2"
      )
      |> put_in([Access.key(:objects), elf_sick, Access.key(:controlled_since_turn_start)], nil)
      |> with_combat_prompt(:declare_blockers, "seat2", [elf_old, elf_sick])

    store = store_from_state(st)
    chars = Preme.Layers.evaluate_all(st)
    refute Preme.Characteristics.summoning_sick_for?(st.objects[elf_old], chars[elf_old])
    assert Preme.Characteristics.summoning_sick_for?(st.objects[elf_sick], chars[elf_sick])

    # All three systems must keep elf_old and elf_sick DISTINCT.
    assert canonical_groups(RowVerifier.combat_groups(st, [elf_old, elf_sick], store)) == [
             [elf_old],
             [elf_sick]
           ]

    assert producer_groups(st, "seat2", [elf_old, elf_sick]) == [[elf_old], [elf_sick]]
    assert native_groups(st, "seat2", [elf_old, elf_sick], store) == [[elf_old], [elf_sick]]

    # Independent conditional calculation must NOT average elf_sick's block mass onto elf_old.
    pairs = [{%{elf_sick => [atk_id]}, 0.8}, {%{}, 0.2}]
    chosen = %{elf_sick => [atk_id]}

    labels = RowVerifier.combat_labels(:declare_blockers, st, chosen, pairs, store)
    assert [{:declare_blockers, ^elf_sick, %{}, [^atk_id], odds}] = labels
    assert_in_delta odds[nil], 0.2, 1.0e-12
    assert_in_delta odds[[atk_id]], 0.8, 1.0e-12

    # Matches TeacherBridge independently.
    ns = State.build(Projection.for_player(st, "seat2"), [], store)

    [tb_row] =
      TeacherBridge.decompose_joint_combat(
        ns,
        :declare_blockers,
        [elf_old, elf_sick],
        pairs,
        chosen,
        1.0
      )

    assert tb_row.request.source == elf_sick
    assert_in_delta Enum.at(tb_row.probabilities, 0), 0.2, 1.0e-12
    assert_in_delta Enum.at(tb_row.probabilities, 1), 0.8, 1.0e-12
  end

  test "differing attachments preserve distinctions while identical attachments with distinct grant IDs remain interchangeable" do
    bear = creature("Bear")

    buff_aura =
      aura("Blessing", [
        %{
          id: {:line, 1},
          line: 1,
          kind: :static,
          filter: :attached,
          modifications: [layer7c: {:modify_pt, {1, 1}}, layer6: {:grant_keyword, :vigilance}],
          source_zones: [:battlefield]
        }
      ])

    # 1. Attached vs unattached
    {:ok, st1, _} =
      Engine.from_setup(%{
        turn_order: ["seat1", "seat2"],
        active_player_id: "seat1",
        step: :declare_attackers,
        seed: 4,
        players: %{
          "seat1" => %{
            battlefield: [%{card_def: bear}, %{card_def: bear}, %{card_def: buff_aura}]
          },
          "seat2" => %{}
        }
      })

    [b1, b2] = bf_oids_for(st1, "seat1", "Bear")
    [a1] = bf_oids_for(st1, "seat1", "Blessing")
    st_att = put_in(st1.objects[a1].attached_to, b1)
    store1 = store_from_state(st_att)

    assert canonical_groups(RowVerifier.combat_groups(st_att, [b1, b2], store1)) == [[b1], [b2]]
    assert producer_groups(st_att, "seat1", [b1, b2]) == [[b1], [b2]]
    assert native_groups(st_att, "seat1", [b1, b2], store1) == [[b1], [b2]]

    # 2. Identical Auras attached to two identical Bears (each Aura grants vigilance with a different source ID)
    {:ok, st2, _} =
      Engine.from_setup(%{
        turn_order: ["seat1", "seat2"],
        active_player_id: "seat1",
        step: :declare_attackers,
        seed: 5,
        players: %{
          "seat1" => %{
            battlefield: [
              %{card_def: bear},
              %{card_def: bear},
              %{card_def: buff_aura},
              %{card_def: buff_aura}
            ]
          },
          "seat2" => %{}
        }
      })

    [c1, c2] = bf_oids_for(st2, "seat1", "Bear")
    [au1, au2] = bf_oids_for(st2, "seat1", "Blessing")

    st_both =
      st2
      |> put_in([Access.key(:objects), au1, Access.key(:attached_to)], c1)
      |> put_in([Access.key(:objects), au2, Access.key(:attached_to)], c2)

    store2 = store_from_state(st_both)

    assert canonical_groups(RowVerifier.combat_groups(st_both, [c1, c2], store2)) == [[c1, c2]]
    assert producer_groups(st_both, "seat1", [c1, c2]) == [[c1, c2]]
    assert producer_attack_plan_count(st_both, "seat1", [c1, c2]) == 3
    assert native_groups(st_both, "seat1", [c1, c2], store2) == [[c1, c2]]

    # 3. Same-named Equipment with differing live state (charge counters on one, zero on the other)
    jitte = equipment("Charge Blade")

    {:ok, st3, _} =
      Engine.from_setup(%{
        turn_order: ["seat1", "seat2"],
        active_player_id: "seat1",
        step: :declare_attackers,
        seed: 6,
        players: %{
          "seat1" => %{
            battlefield: [
              %{card_def: bear},
              %{card_def: bear},
              %{card_def: jitte},
              %{card_def: jitte}
            ]
          },
          "seat2" => %{}
        }
      })

    [d1, d2] = bf_oids_for(st3, "seat1", "Bear")
    [eq1, eq2] = bf_oids_for(st3, "seat1", "Charge Blade")

    st_eq =
      st3
      |> put_in([Access.key(:objects), eq1, Access.key(:attached_to)], d1)
      |> put_in([Access.key(:objects), eq1, Access.key(:counters)], %{"charge" => 2})
      |> put_in([Access.key(:objects), eq2, Access.key(:attached_to)], d2)

    store3 = store_from_state(st_eq)

    # RowVerifier, Producer (equivalence_context / CoordinatedDecision), and Native all preserve
    # the meaningful live counter distinction on attached Charge Blades.
    assert canonical_groups(RowVerifier.combat_groups(st_eq, [d1, d2], store3)) == [[d1], [d2]]
    assert producer_groups(st_eq, "seat1", [d1, d2]) == [[d1], [d2]]
    assert producer_attack_plan_count(st_eq, "seat1", [d1, d2]) == 4
    assert native_groups(st_eq, "seat1", [d1, d2], store3) == [[d1], [d2]]
  end

  test "genuine ability differences (printed, granted keyword, and granted non-mana activated ability) keep candidates distinct" do
    # 1. Printed ability difference with identical stats/types/subtypes/cost
    pinger =
      creature("Goblin Pinger",
        subtypes: ["Goblin"],
        colors: [:red],
        power: 1,
        toughness: 1,
        abilities: [
          %{
            id: {:line, 1},
            line: 1,
            kind: :activated,
            cost: [:tap],
            targets: [%Preme.TargetSpec{id: :t1, filter: :player, count: 1}],
            effect: {:deal_damage, {:slot, :t1}, 1},
            source_zones: [:battlefield]
          }
        ]
      )

    vanilla =
      creature("Goblin Vanilla", subtypes: ["Goblin"], colors: [:red], power: 1, toughness: 1)

    {:ok, st_pr, _} =
      Engine.from_setup(%{
        turn_order: ["seat1", "seat2"],
        active_player_id: "seat1",
        step: :declare_attackers,
        seed: 8,
        players: %{
          "seat1" => %{battlefield: [%{card_def: pinger}, %{card_def: vanilla}]},
          "seat2" => %{}
        }
      })

    store_pr = store_from_state(st_pr)
    [p_id] = bf_oids_for(st_pr, "seat1", "Goblin Pinger")
    [v_id] = bf_oids_for(st_pr, "seat1", "Goblin Vanilla")

    assert canonical_groups(RowVerifier.combat_groups(st_pr, [p_id, v_id], store_pr)) == [
             [p_id],
             [v_id]
           ]

    assert producer_groups(st_pr, "seat1", [p_id, v_id]) == [[p_id], [v_id]]
    assert native_groups(st_pr, "seat1", [p_id, v_id], store_pr) == [[p_id], [v_id]]

    # 2. Granted keyword on one of two identical Bears
    bear = creature("Bear")

    {:ok, st_b0, _} =
      Engine.from_setup(%{
        turn_order: ["seat1", "seat2"],
        active_player_id: "seat1",
        step: :declare_attackers,
        seed: 9,
        players: %{
          "seat1" => %{battlefield: [%{card_def: bear}, %{card_def: bear}]},
          "seat2" => %{}
        }
      })

    [b1, b2] = bf_oids_for(st_b0, "seat1", "Bear")
    store_b = store_from_state(st_b0)

    fly_eff = %ContinuousEffect{
      id: 501,
      source_object_id: b1,
      controller_id: "seat1",
      duration: :until_end_of_turn,
      affected_object_ids: MapSet.new([b1]),
      modifications: [layer6: {:grant_keyword, :flying}],
      timestamp: 501
    }

    st_fly = %{st_b0 | continuous_effects: [fly_eff | st_b0.continuous_effects]}

    assert canonical_groups(RowVerifier.combat_groups(st_fly, [b1, b2], store_b)) == [[b1], [b2]]
    assert producer_groups(st_fly, "seat1", [b1, b2]) == [[b1], [b2]]
    assert native_groups(st_fly, "seat1", [b1, b2], store_b) == [[b1], [b2]]

    # 3. Dynamically granted non-mana activated ability on one of two identical Bears
    draw_ab = %{
      kind: :activated,
      cost: [:tap],
      targets: [],
      effect: {:draw_cards, :controller, 1},
      source_zones: [:battlefield],
      text: "{T}: Draw a card."
    }

    grant_eff = %ContinuousEffect{
      id: 502,
      source_object_id: b1,
      controller_id: "seat1",
      duration: :until_end_of_turn,
      affected_object_ids: MapSet.new([b1]),
      modifications: [layer6: {:grant_ability, draw_ab}],
      timestamp: 502
    }

    st_ab = %{st_b0 | continuous_effects: [grant_eff | st_b0.continuous_effects]}

    # RowVerifier and Producer both keep b1 and b2 distinct.
    assert canonical_groups(RowVerifier.combat_groups(st_ab, [b1, b2], store_b)) == [[b1], [b2]]
    assert producer_groups(st_ab, "seat1", [b1, b2]) == [[b1], [b2]]
    assert producer_attack_plan_count(st_ab, "seat1", [b1, b2]) == 4
    # Documented native blind spot: Native.State drops non-mana granted abilities, so native
    # grouping merges b1 and b2 (relying on Producer offering all 4 plans in live play).
    assert native_groups(st_ab, "seat1", [b1, b2], store_b) == [[b1, b2]]
  end

  test "ID permutations, asymmetric plans, and 3-creature prefix conditioning compute exact independent conditionals" do
    lord = goblin_lord()

    {:ok, st0, _} =
      Engine.from_setup(%{
        turn_order: ["seat1", "seat2"],
        active_player_id: "seat1",
        step: :declare_attackers,
        seed: 10,
        players: %{
          "seat1" => %{battlefield: [%{card_def: lord}, %{card_def: lord}, %{card_def: lord}]},
          "seat2" => %{}
        }
      })

    [c1, c2, c3] = bf_oids_for(st0, "seat1", "Synthetic Chieftain")
    store = store_from_state(st0)
    target = {:player, "seat2"}

    # 1. 3-creature conditioning on earlier choices (both atk and nil in prefix!)
    # Representative plans: 0->0.1, 1({c1})->0.2, 2({c1, c2})->0.3, 3({c1, c2, c3})->0.4.
    # Chosen plan: c1=atk, c2=nil, c3=atk.
    # Exact independent math:
    #   c1: P(nil)=1/3, P(atk)=2/3
    #   c2 | c1=atk: P(nil)=1/4, P(atk)=3/4
    #   c3 | c1=atk, c2=nil: P(nil)=0.4, P(atk)=0.6
    st_cond = with_combat_prompt(st0, :declare_attackers, "seat1", [c1, c2, c3])

    rep_plans = [
      {%{}, 0.1},
      {%{c1 => target}, 0.2},
      {%{c1 => target, c2 => target}, 0.3},
      {%{c1 => target, c2 => target, c3 => target}, 0.4}
    ]

    chosen3 = %{c1 => target, c3 => target}

    [l1, l2, l3] =
      RowVerifier.combat_labels(:declare_attackers, st_cond, chosen3, rep_plans, store)

    assert {:declare_attackers, ^c1, %{}, ^target, o1} = l1
    assert {:declare_attackers, ^c2, %{^c1 => ^target}, nil, o2} = l2
    assert {:declare_attackers, ^c3, %{^c1 => ^target}, ^target, o3} = l3

    assert_in_delta o1[nil], 1.0 / 3.0, 1.0e-12
    assert_in_delta o1[target], 2.0 / 3.0, 1.0e-12
    assert_in_delta o2[nil], 0.25, 1.0e-12
    assert_in_delta o2[target], 0.75, 1.0e-12
    assert_in_delta o3[nil], 0.4, 1.0e-12
    assert_in_delta o3[target], 0.6, 1.0e-12

    # Cross-check against TeacherBridge independently
    ns3 = State.build(Projection.for_player(st_cond, "seat1"), [], store)

    [t1, t2, t3] =
      TeacherBridge.decompose_joint_combat(
        ns3,
        :declare_attackers,
        [c1, c2, c3],
        rep_plans,
        chosen3,
        1.0
      )

    assert_in_delta Enum.at(t1.probabilities, 0), 1.0 / 3.0, 1.0e-12
    assert_in_delta Enum.at(t2.probabilities, 0), 0.25, 1.0e-12
    assert_in_delta Enum.at(t3.probabilities, 0), 0.4, 1.0e-12

    # 2. ID permutation invariance: swap candidate ordering and object_id mapping c1 <-> c3
    st_perm = with_combat_prompt(st0, :declare_attackers, "seat1", [c3, c2, c1])

    perm_plans = [
      {%{}, 0.1},
      {%{c3 => target}, 0.2},
      {%{c3 => target, c2 => target}, 0.3},
      {%{c3 => target, c2 => target, c1 => target}, 0.4}
    ]

    chosen_perm = %{c3 => target, c1 => target}

    [p1, p2, p3] =
      RowVerifier.combat_labels(:declare_attackers, st_perm, chosen_perm, perm_plans, store)

    assert {:declare_attackers, ^c3, %{}, ^target, po1} = p1
    assert {:declare_attackers, ^c2, %{^c3 => ^target}, nil, po2} = p2
    assert {:declare_attackers, ^c1, %{^c3 => ^target}, ^target, po3} = p3

    assert_in_delta po1[nil], o1[nil], 1.0e-12
    assert_in_delta po1[target], o1[target], 1.0e-12
    assert_in_delta po2[nil], o2[nil], 1.0e-12
    assert_in_delta po2[target], o2[target], 1.0e-12
    assert_in_delta po3[nil], o3[nil], 1.0e-12
    assert_in_delta po3[target], o3[target], 1.0e-12

    # 3. Asymmetric plans on interchangeable creatures MUST NOT be symmetrized!
    # Both {c1} (0.7) and {c2} (0.1) are explicitly offered alongside {} (0.2).
    st_asym = with_combat_prompt(st0, :declare_attackers, "seat1", [c1, c2])
    asym_plans = [{%{}, 0.2}, {%{c1 => target}, 0.7}, {%{c2 => target}, 0.1}]
    chosen_asym = %{c2 => target}

    [a1, a2] =
      RowVerifier.combat_labels(:declare_attackers, st_asym, chosen_asym, asym_plans, store)

    assert {:declare_attackers, ^c1, %{}, nil, ao1} = a1
    assert {:declare_attackers, ^c2, %{}, ^target, ao2} = a2
    assert_in_delta ao1[nil], 0.3, 1.0e-12
    assert_in_delta ao1[target], 0.7, 1.0e-12
    assert_in_delta ao2[nil], 2.0 / 3.0, 1.0e-12
    assert_in_delta ao2[target], 1.0 / 3.0, 1.0e-12

    ns_asym = State.build(Projection.for_player(st_asym, "seat1"), [], store)

    [ta1, ta2] =
      TeacherBridge.decompose_joint_combat(
        ns_asym,
        :declare_attackers,
        [c1, c2],
        asym_plans,
        chosen_asym,
        1.0
      )

    assert_in_delta Enum.at(ta1.probabilities, 0), 0.3, 1.0e-12
    assert_in_delta Enum.at(ta1.probabilities, 1), 0.7, 1.0e-12
    assert_in_delta Enum.at(ta2.probabilities, 0), 2.0 / 3.0, 1.0e-12
    assert_in_delta Enum.at(ta2.probabilities, 1), 1.0 / 3.0, 1.0e-12
  end
end

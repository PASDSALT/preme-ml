defmodule PremeMl.EntityTest do
  use ExUnit.Case, async: true

  alias PremeMl.EntityBot
  alias PremeMl.EntityFeatures
  alias PremeMl.Features

  test "EntityFeatures respects hidden information (opponent hand + face-down morph)" do
    base_proj = %{
      viewer_id: "seat1",
      turn_number: 5,
      active_player_id: "seat1",
      phase: :precombat_main,
      stack: [],
      battlefield: [
        %{
          object_id: 10,
          controller_id: "seat1",
          name: "Ornithopter",
          types: [:artifact, :creature],
          subtypes: ["Thopter"],
          keywords: [:flying],
          power: 0,
          toughness: 2,
          mana_value: 0,
          tapped?: false,
          attached_to: nil,
          abilities: [%{kind: :static, from_keyword?: true, text: "Flying"}]
        },
        %{
          object_id: 11,
          controller_id: "seat1",
          name: "Cranial Plating",
          types: [:artifact],
          subtypes: ["Equipment"],
          keywords: [:equip],
          mana_value: 2,
          tapped?: false,
          attached_to: 10,
          abilities: [
            %{
              kind: :static,
              from_keyword?: false,
              text: "Equipped creature gets +1/+0 for each artifact you control."
            }
          ]
        },
        %{
          object_id: 20,
          controller_id: "seat2",
          name: "Exalted Angel",
          types: [:creature],
          subtypes: ["Angel"],
          keywords: [:flying, :lifelink],
          power: 4,
          toughness: 5,
          mana_value: 6,
          tapped?: false,
          face_down?: true,
          abilities: [%{kind: :triggered, from_keyword?: false, text: "Lifelink"}]
        }
      ],
      players: %{
        "seat1" => %{
          life: 18,
          hand: [
            %{
              object_id: 30,
              controller_id: "seat1",
              name: "Zombify",
              types: [:sorcery],
              mana_value: 4,
              abilities: [
                %{
                  kind: :spell,
                  from_keyword?: false,
                  text: "Return target creature card from your graveyard to the battlefield."
                }
              ]
            }
          ],
          graveyard: [
            %{
              object_id: 40,
              controller_id: "seat1",
              name: "Sire of Seven Deaths",
              types: [:creature],
              subtypes: ["Eldrazi"],
              keywords: [:lifelink, :vigilance, :trample],
              power: 7,
              toughness: 7,
              mana_value: 7,
              abilities: []
            }
          ],
          library: %{count: 45}
        },
        "seat2" => %{
          life: 16,
          hand: [%{object_id: 99, name: "Wrath of God", types: [:sorcery], mana_value: 4}],
          graveyard: [],
          library: %{count: 46}
        }
      }
    }

    # Swap opponent's hidden hand AND swap hidden identity of opponent's face-down morph!
    swapped_proj =
      base_proj
      |> put_in([:players, "seat2", :hand], [
        %{object_id: 99, name: "Mountain", types: [:land], mana_value: 0}
      ])
      |> update_in([:battlefield], fn bf ->
        Enum.map(bf, fn obj ->
          if obj.object_id == 20 do
            %{obj | name: "Zoetic Cavern", power: 0, toughness: 0, mana_value: 0, keywords: []}
          else
            obj
          end
        end)
      end)

    {stats1, texts1} = EntityFeatures.extract_entities(base_proj, "seat1")
    {stats2, texts2} = EntityFeatures.extract_entities(swapped_proj, "seat1")

    assert stats1 == stats2
    assert texts1 == texts2
    assert length(stats1) == 5
    assert Enum.all?(stats1, &(length(&1) == EntityFeatures.entity_stat_dim()))
    assert "creature face-down 2/2" in texts1
    refute Enum.any?(texts1, &String.contains?(&1, "Exalted Angel"))
    refute Enum.any?(texts1, &String.contains?(&1, "Wrath of God"))
    refute Enum.any?(texts1, &String.contains?(&1, "Cranial Plating"))
    assert Enum.any?(texts1, &String.contains?(&1, "+1/+0 for each artifact"))
  end

  test "EntityBot Value & Policy attention networks build, infer, and round-trip save!/load!" do
    vm = EntityBot.build_value_model()
    {vi, vp} = Axon.build(vm, compiler: EXLA)

    v_in = %{
      "global_x" => Nx.broadcast(0.0, {2, Features.state_dim()}) |> Nx.as_type(:f32),
      "ent_stats" =>
        Nx.broadcast(0.0, {2, EntityFeatures.max_entities(), EntityFeatures.entity_stat_dim()})
        |> Nx.as_type(:f32),
      "ent_embs" =>
        Nx.broadcast(0.0, {2, EntityFeatures.max_entities(), 384}) |> Nx.as_type(:f32),
      "ent_mask" => Nx.broadcast(1.0, {2, EntityFeatures.max_entities()}) |> Nx.as_type(:f32)
    }

    v_params = vi.(v_in, Axon.ModelState.empty())
    v_out = vp.(v_params, v_in)
    assert Nx.shape(v_out) == {2, 1}

    pm = EntityBot.build_policy_model()
    {pi, pp} = Axon.build(pm, compiler: EXLA)

    p_in =
      Map.merge(v_in, %{
        "opt_struct" => Nx.broadcast(0.0, {2, 16, Features.combined_dim()}) |> Nx.as_type(:f32),
        "opt_embs" => Nx.broadcast(0.0, {2, 16, 384}) |> Nx.as_type(:f32),
        "opt_mask" => Nx.broadcast(1.0, {2, 16}) |> Nx.as_type(:f32)
      })

    p_params = pi.(p_in, Axon.ModelState.empty())
    p_out = pp.(p_params, p_in)
    assert Nx.shape(p_out) == {2, 16}

    # Verify save!/load! portability
    tmp =
      Path.join(System.tmp_dir!(), "preme_ml_entity_rt_#{System.unique_integer([:positive])}.etf")

    bundle = %{kind: :entity_v1, value: %{params: v_params}, policy: %{params: p_params}}
    EntityBot.save!(bundle, tmp)
    assert File.stat!(tmp).size > 50_000
    loaded = EntityBot.load!(tmp)
    v_out2 = vp.(loaded.value.params, v_in)
    assert_in_delta Nx.to_number(Nx.sum(Nx.abs(Nx.subtract(v_out, v_out2)))), 0.0, 1.0e-5
    File.rm!(tmp)
  end

  test "MctsBot wave-batched multi-ply PUCT plays a clean zero-fallback Demo game" do
    root_scorer = fn req ->
      answers =
        Map.new(req.questions, fn {qk, q} ->
          case q["type"] do
            "choice" ->
              keys = q["criteria"] |> Map.keys() |> Enum.sort()
              p = 1.0 / max(length(keys), 1)
              {qk, %{"probabilities" => Map.new(keys, &{&1, p})}}

            "noul" ->
              {qk, %{"noul" => 0.7}}

            "score" ->
              {qk, %{"score" => 3.5}}
          end
        end)

      {:ok, answers}
    end

    value_batch_fn = fn pairs -> Enum.map(pairs, fn _ -> 0.55 end) end

    fast_policy_fn = fn _proj, _pid, _kind, opts ->
      List.duplicate(1.0 / max(length(opts), 1), length(opts))
    end

    mcts_scorer =
      PremeMl.MctsBot.scorer(root_scorer, value_batch_fn, fast_policy_fn,
        num_worlds: 3,
        num_waves: 2,
        wave_size: 4,
        max_depth: 3
      )

    {deck1, deck2, setup} = PremeAgents.Demo.setup()

    {:ok, res} =
      PremeAgents.play(
        deck1,
        deck2,
        [
          seed: 43,
          max_turns: 10,
          seat1_backend: :local,
          seat1_name: "MctsTest",
          seat1_model: "preme-ml/mcts-test",
          seat1_client_opts: [local_scorer: mcts_scorer],
          seat2_backend: :heuristic
        ] ++ setup
      )

    assert res.seat_stats["seat1"].fallbacks == 0
    assert res.seat_stats["seat1"].api_calls > 0
  end

  test "EntityBot.blend_scorers performs weighted product-of-experts pooling" do
    s1 = fn _req ->
      {:ok,
       %{
         "q1" => %{"probabilities" => %{"a" => 0.8, "b" => 0.2}},
         "q2" => %{"noul" => 0.9},
         "q3" => %{"score" => 4.0}
       }}
    end

    s2 = fn _req ->
      {:ok,
       %{
         "q1" => %{"probabilities" => %{"a" => 0.2, "b" => 0.8}},
         "q2" => %{"noul" => 0.3},
         "q3" => %{"score" => 2.0}
       }}
    end

    blended = EntityBot.blend_scorers([{s1, 0.75}, {s2, 0.25}])

    {:ok, ans} =
      blended.(%{
        questions: %{
          "q1" => %{"type" => "choice", "criteria" => %{"a" => "Cast A", "b" => "Pass"}},
          "q2" => %{"type" => "noul"},
          "q3" => %{"type" => "score"}
        }
      })

    probs = ans["q1"]["probabilities"]
    assert_in_delta probs["a"] + probs["b"], 1.0, 1.0e-6
    assert probs["a"] > 0.65
    assert_in_delta ans["q2"]["noul"], 0.75, 1.0e-6
    assert_in_delta ans["q3"]["score"], 3.5, 1.0e-6
  end

  test "Rung 7 EntityFeatures v2 + Option-to-Entity Links are morph/hidden-info safe and bind targets" do
    proj_a = %{
      viewer_id: "seat1",
      turn_number: 5,
      active_player_id: "seat1",
      phase: :precombat_main,
      stack: [],
      battlefield: [
        %{
          object_id: 1,
          controller_id: "seat2",
          name: "Sheoldred, the Apocalypse",
          supertypes: [:legendary],
          types: [:creature],
          subtypes: ["Phyrexian", "Praetor"],
          keywords: [:deathtouch],
          power: 4,
          toughness: 5,
          mana_value: 4,
          tapped?: false,
          counters: %{plus_one_plus_one: 1},
          abilities: []
        },
        %{
          object_id: 2,
          controller_id: "seat2",
          name: "Exalted Angel",
          types: [:creature],
          power: 4,
          toughness: 5,
          mana_value: 6,
          face_down?: true,
          abilities: []
        }
      ],
      players: %{
        "seat1" => %{
          life: 16,
          hand: [
            %{
              object_id: 3,
              controller_id: "seat1",
              name: "Go for the Throat",
              types: [:instant],
              mana_value: 2,
              abilities: []
            }
          ],
          graveyard: [],
          library: %{count: 45}
        },
        "seat2" => %{
          life: 18,
          hand: [%{object_id: 99, name: "Damnation", types: [:sorcery], mana_value: 4}],
          graveyard: [
            %{
              object_id: 4,
              controller_id: "seat2",
              name: "Grave Titan",
              types: [:creature],
              power: 6,
              toughness: 6,
              mana_value: 6,
              abilities: []
            }
          ],
          library: %{count: 44}
        }
      }
    }

    proj_b =
      proj_a
      |> put_in([:players, "seat2", :hand], [
        %{object_id: 99, name: "Swamp", types: [:land], mana_value: 0}
      ])
      |> update_in([:battlefield], fn bf ->
        Enum.map(bf, fn o ->
          if o.object_id == 2, do: %{o | name: "Zoetic Cavern", power: 0, toughness: 0}, else: o
        end)
      end)

    res_a =
      {stats_a, texts_a, names_a, ztags_a} = EntityFeatures.extract_entities_v2(proj_a, "seat1")

    res_b = EntityFeatures.extract_entities_v2(proj_b, "seat1")

    assert res_a == res_b
    assert Enum.all?(stats_a, &(length(&1) == EntityFeatures.entity_stat_dim_v2()))
    assert "" in names_a
    assert :opp_gy in ztags_a
    assert "Sheoldred, the Apocalypse" in names_a
    assert not Enum.any?(texts_a, &String.contains?(&1, "Exalted Angel"))

    opts = [
      "Cast Go for the Throat targeting Sheoldred, the Apocalypse",
      "Cast Go for the Throat targeting Exalted Angel",
      "Pass priority"
    ]

    links = EntityFeatures.compute_option_entity_links_sparse(opts, names_a, ztags_a)
    sheoldred_e = Enum.find_index(names_a, &(&1 == "Sheoldred, the Apocalypse"))
    gftt_e = Enum.find_index(names_a, &(&1 == "Go for the Throat"))

    # Option 0 links Go for the Throat as source+hand_cast (1+2+8=11) and Sheoldred as target (1+4=5)
    assert Enum.any?(links, fn {k, e, m} ->
             k == 0 and e == gftt_e and Bitwise.band(m, 2) > 0 and Bitwise.band(m, 8) > 0
           end)

    assert Enum.any?(links, fn {k, e, m} ->
             k == 0 and e == sheoldred_e and Bitwise.band(m, 4) > 0
           end)

    # Hidden morph name NEVER matches any entity slot!
    refute Enum.any?(links, fn {k, e, _m} -> k == 1 and e != gftt_e end)
  end

  test "Rung 7 EntityLinkBot builds and infers cleanly, and IsmctsBot combat_minimax plays demo game" do
    val_model =
      PremeMl.EntityLinkBot.build_value_model(Features.state_dim(),
        d_model: 32,
        num_heads: 4,
        num_layers: 1
      )

    {vi, vp} = Axon.build(val_model, compiler: EXLA)

    v_in = %{
      "global_x" => Nx.broadcast(0.0, {2, Features.state_dim()}) |> Nx.as_type(:f32),
      "ent_stats" =>
        Nx.broadcast(
          0.0,
          {2, EntityFeatures.max_entities_v2(), EntityFeatures.entity_stat_dim_v2()}
        )
        |> Nx.as_type(:f32),
      "ent_embs" =>
        Nx.broadcast(0.0, {2, EntityFeatures.max_entities_v2(), 384}) |> Nx.as_type(:f32),
      "ent_mask" => Nx.broadcast(1.0, {2, EntityFeatures.max_entities_v2()}) |> Nx.as_type(:f32)
    }

    v_params = vi.(v_in, Axon.ModelState.empty())
    assert Nx.shape(vp.(v_params, v_in)) == {2, 1}

    pol_model =
      PremeMl.EntityLinkBot.build_policy_model(Features.state_dim(), 8,
        d_model: 32,
        num_heads: 4,
        num_layers: 1,
        xattn_layers: 1
      )

    {pi, pp} = Axon.build(pol_model, compiler: EXLA)

    p_in =
      Map.merge(v_in, %{
        "opt_struct" => Nx.broadcast(0.0, {2, 8, Features.combined_dim()}) |> Nx.as_type(:f32),
        "opt_embs" => Nx.broadcast(0.0, {2, 8, 384}) |> Nx.as_type(:f32),
        "opt_mask" => Nx.broadcast(1.0, {2, 8}) |> Nx.as_type(:f32),
        "opt_links" =>
          Nx.broadcast(0.0, {2, 8, EntityFeatures.max_entities_v2(), EntityFeatures.link_dim()})
          |> Nx.as_type(:f32)
      })

    p_params = pi.(p_in, Axon.ModelState.empty())
    assert Nx.shape(pp.(p_params, p_in)) == {2, 8}

    # Verify IsmctsBot with combat_minimax?: true plays a clean zero-fallback Demo game
    root_scorer = fn req ->
      answers =
        Map.new(req.questions, fn {qk, q} ->
          case q["type"] do
            "choice" ->
              ks = Map.keys(q["criteria"] || %{})
              p = 1.0 / max(length(ks), 1)
              {qk, %{"probabilities" => Map.new(ks, &{&1, p})}}

            "noul" ->
              {qk, %{"noul" => 0.7}}

            "score" ->
              {qk, %{"score" => 3.0}}
          end
        end)

      {:ok, answers}
    end

    minimax_sc =
      PremeMl.IsmctsBot.scorer(root_scorer, fn pairs -> Enum.map(pairs, fn _ -> 0.55 end) end,
        mode: :tactical,
        num_worlds: 2,
        max_candidates: 3,
        rollout_steps: 6,
        proj_batch?: true,
        combat_minimax?: true,
        minimax_blocks: 3
      )

    {deck1, deck2, setup} = PremeAgents.Demo.setup()

    {:ok, res} =
      PremeAgents.play(
        deck1,
        deck2,
        [
          seed: 44,
          max_turns: 12,
          seat1_backend: :local,
          seat1_name: "MinimaxTest",
          seat1_model: "preme-ml/minimax-test",
          seat1_client_opts: [local_scorer: minimax_sc],
          seat2_backend: :heuristic
        ] ++ setup
      )

    assert res.seat_stats["seat1"].fallbacks == 0
    assert res.seat_stats["seat1"].api_calls > 0
  end
end

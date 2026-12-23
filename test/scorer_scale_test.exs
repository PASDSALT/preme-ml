defmodule PremeMl.ScorerScaleTest do
  use ExUnit.Case, async: false

  alias PremeAgents.DecisionClient

  alias PremeMl.{
    AxonBot,
    BumblebeeBot,
    EntityBot,
    EntityFeatures,
    EntityLinkBot,
    Features,
    ScholarBot
  }

  defp offline_encoder do
    serving =
      Nx.Serving.new(fn _opts ->
        fn batch ->
          Nx.broadcast(0.05, {batch.size, 384}) |> Nx.as_type(:f32)
        end
      end)
      |> Nx.Serving.client_preprocessing(fn texts ->
        batch = Nx.Batch.concatenate([Nx.tensor(Enum.map(texts, fn _ -> [1.0] end), type: :f32)])
        {batch, length(texts)}
      end)
      |> Nx.Serving.client_postprocessing(fn {output, _meta}, n ->
        for i <- 0..(n - 1), do: %{embedding: output[i]}
      end)

    cache = :ets.new(:scorer_scale_test_cache, [:set, :public])
    %{repo: "test/offline-minilm", serving: serving, batch_size: 32, cache: cache}
  end

  defp sample_proj_and_ctx(scorer) do
    {deck1, deck2, setup} = PremeAgents.Demo.setup()
    store = Keyword.fetch!(setup, :card_store)
    pool = Keyword.fetch!(setup, :pool)
    eng_d1 = PremeAgents.Decks.expand_for_engine(deck1, pool)
    eng_d2 = PremeAgents.Decks.expand_for_engine(deck2, pool)

    {:awaiting_input, pid, prompt, gs0, _evs} =
      Preme.Engine.new_game(%{
        turn_order: ["seat1", "seat2"],
        decks: %{"seat1" => eng_d1, "seat2" => eng_d2},
        seed: 7,
        player_names: %{"seat1" => "Bot", "seat2" => "Opp"},
        predefined_tokens: Preme.CardStore.predefined_tokens(store)
      })

    {:awaiting_input, _pid2, _mull_prompt, gs, _evs2} =
      Preme.Engine.handle_action(gs0, pid, {:respond, prompt.id, "seat1"}, card_store: store)

    proj =
      Preme.Projection.for_player(gs, "seat1")
      |> Map.put(:turn_number, 2)
      |> Map.put(:phase, :precombat_main)
      |> Map.put(:step, :precombat_main)
      |> Map.put(:active_player_id, "seat1")
      |> Map.put(:priority_player_id, "seat1")

    hand_cards = proj.players["seat1"].hand
    assert length(hand_cards) >= 5
    first_hand_oid = hd(hand_cards).object_id

    ctx =
      DecisionClient.new_ctx(
        backend: :local,
        model: "test-bot",
        player_name: "Bot",
        deck_name: deck1.name,
        deck_cards: deck1.cards,
        deck_card_names: Enum.map(deck1.cards, & &1.card),
        opponent_deck_name: deck2.name,
        opponent_deck_cards: deck2.cards,
        card_store: store,
        local_scorer: scorer
      )

    {proj, hand_cards, first_hand_oid, ctx}
  end

  defp unit_scaler(dim), do: %{mean: List.duplicate(0.0, dim), std: List.duplicate(1.0, dim)}

  defp extreme_noul_pred(target_p) do
    # Return exact logit forcing sigmoid(z) to extreme 0 (~1.4e-11) or 1 (~1.0 - 1.4e-11),
    # matching real neural model outputs at the endpoints of [0, 1].
    logit = if target_p <= 0.0, do: -50.0, else: 50.0
    fn _params, _x -> Nx.tensor([[logit]], type: :f32) end
  end

  defp build_scholar_scorer(target_p) do
    s_dim = Features.state_dim()
    c_dim = Features.combined_dim()
    n_dim = s_dim + 8
    bias = if target_p <= 0.0, do: -50.0, else: 50.0

    bundle = %{
      kind: :scholar_v1,
      value: %{
        mean: List.duplicate(0.0, s_dim),
        std: List.duplicate(1.0, s_dim),
        weights: List.duplicate(0.0, s_dim),
        bias: 0.0
      },
      policy: %{
        mean: List.duplicate(0.0, c_dim),
        std: List.duplicate(1.0, c_dim),
        weights: List.duplicate(0.0, c_dim),
        bias: 0.0,
        temp: 1.0
      },
      noul: %{
        mean: List.duplicate(0.0, n_dim),
        std: List.duplicate(1.0, n_dim),
        weights: List.duplicate(0.0, n_dim),
        bias: bias
      }
    }

    ScholarBot.scorer(bundle)
  end

  defp build_axon_scorer(target_p) do
    s_dim = Features.state_dim()
    c_dim = Features.combined_dim()
    n_dim = s_dim + 8

    {v_init, _} = Axon.build(AxonBot.build_value_model(s_dim), compiler: EXLA)
    {p_init, _} = Axon.build(AxonBot.build_policy_model(c_dim, 16), compiler: EXLA)
    {n_init, _} = Axon.build(AxonBot.build_noul_model(n_dim), compiler: EXLA)

    vp = v_init.(Nx.broadcast(0.0, {1, s_dim}) |> Nx.as_type(:f32), Axon.ModelState.empty())

    pp =
      p_init.(
        %{
          "x" => Nx.broadcast(0.0, {1, 16, c_dim}) |> Nx.as_type(:f32),
          "mask" => Nx.broadcast(1.0, {1, 16}) |> Nx.as_type(:f32)
        },
        Axon.ModelState.empty()
      )

    np = n_init.(Nx.broadcast(0.0, {1, n_dim}) |> Nx.as_type(:f32), Axon.ModelState.empty())

    bundle = %{
      kind: :axon_v1,
      max_k: 16,
      value: %{params: vp, scaler: unit_scaler(s_dim)},
      policy: %{params: pp, scaler: unit_scaler(c_dim)},
      noul: %{params: np, scaler: unit_scaler(n_dim)}
    }

    rt = AxonBot.compile_runtime(bundle) |> Map.put(:noul_pred, extreme_noul_pred(target_p))
    AxonBot.scorer(rt)
  end

  defp build_bumblebee_scorer(mode, encoder, target_p) do
    c_dim = Features.combined_dim()
    {init_fn, _} = Axon.build(BumblebeeBot.build_model(mode, 16), compiler: EXLA)

    base_in = %{
      "obs_emb" => Nx.broadcast(0.0, {1, 384}) |> Nx.as_type(:f32),
      "opt_emb" => Nx.broadcast(0.0, {1, 16, 384}) |> Nx.as_type(:f32),
      "mask" => Nx.broadcast(1.0, {1, 16}) |> Nx.as_type(:f32)
    }

    inp =
      if mode == :hybrid,
        do: Map.put(base_in, "struct_x", Nx.broadcast(0.0, {1, 16, c_dim}) |> Nx.as_type(:f32)),
        else: base_in

    params = init_fn.(inp, Axon.ModelState.empty())

    bundle = %{
      kind: :bumblebee_v1,
      mode: mode,
      repo: encoder.repo,
      max_k: 16,
      params: params,
      struct_scaler: if(mode == :hybrid, do: unit_scaler(c_dim), else: nil)
    }

    noul_fn = fn _proj, _vid, _kind, _q -> target_p * 1.0 end
    rt = BumblebeeBot.compile_runtime(bundle, encoder, noul_fn)
    BumblebeeBot.scorer(rt)
  end

  defp build_entity_runtime(encoder, target_p) do
    s_dim = Features.state_dim()
    c_dim = Features.combined_dim()
    n_dim = s_dim + 8
    arch = [d_model: 32, num_heads: 4, num_layers: 1, xattn_layers: 1]

    {vi, _} = Axon.build(EntityBot.build_value_model(s_dim, arch), compiler: EXLA)
    {pi, _} = Axon.build(EntityBot.build_policy_model(s_dim, 16, arch), compiler: EXLA)
    {ni, _} = Axon.build(EntityBot.build_noul_model(n_dim), compiler: EXLA)

    v_in = %{
      "global_x" => Nx.broadcast(0.0, {1, s_dim}) |> Nx.as_type(:f32),
      "ent_stats" =>
        Nx.broadcast(0.0, {1, EntityFeatures.max_entities(), EntityFeatures.entity_stat_dim()})
        |> Nx.as_type(:f32),
      "ent_embs" =>
        Nx.broadcast(0.0, {1, EntityFeatures.max_entities(), 384}) |> Nx.as_type(:f32),
      "ent_mask" => Nx.broadcast(1.0, {1, EntityFeatures.max_entities()}) |> Nx.as_type(:f32)
    }

    p_in =
      Map.merge(v_in, %{
        "opt_struct" => Nx.broadcast(0.0, {1, 16, c_dim}) |> Nx.as_type(:f32),
        "opt_embs" => Nx.broadcast(0.0, {1, 16, 384}) |> Nx.as_type(:f32),
        "opt_mask" => Nx.broadcast(1.0, {1, 16}) |> Nx.as_type(:f32)
      })

    bundle = %{
      kind: :entity_v2,
      arch: arch,
      repo: encoder.repo,
      max_e: EntityFeatures.max_entities(),
      max_k: 16,
      value: %{params: vi.(v_in, Axon.ModelState.empty()), state_scaler: unit_scaler(s_dim)},
      policy: %{
        params: pi.(p_in, Axon.ModelState.empty()),
        state_scaler: unit_scaler(s_dim),
        opt_scaler: unit_scaler(c_dim)
      },
      noul: %{
        params: ni.(Nx.broadcast(0.0, {1, n_dim}) |> Nx.as_type(:f32), Axon.ModelState.empty()),
        scaler: unit_scaler(n_dim)
      }
    }

    EntityBot.compile_runtime(bundle, encoder)
    |> Map.put(:noul_pred, extreme_noul_pred(target_p))
  end

  defp build_entity_link_scorer(encoder, target_p) do
    s_dim = Features.state_dim()
    c_dim = Features.combined_dim()
    n_dim = s_dim + 8
    arch = [d_model: 32, num_heads: 4, num_layers: 1, xattn_layers: 1]

    {vi, _} = Axon.build(EntityLinkBot.build_value_model(s_dim, arch), compiler: EXLA)
    {pi, _} = Axon.build(EntityLinkBot.build_policy_model(s_dim, 16, arch), compiler: EXLA)
    {ni, _} = Axon.build(EntityLinkBot.build_noul_model(n_dim), compiler: EXLA)

    v_in = %{
      "global_x" => Nx.broadcast(0.0, {1, s_dim}) |> Nx.as_type(:f32),
      "ent_stats" =>
        Nx.broadcast(
          0.0,
          {1, EntityFeatures.max_entities_v2(), EntityFeatures.entity_stat_dim_v2()}
        )
        |> Nx.as_type(:f32),
      "ent_embs" =>
        Nx.broadcast(0.0, {1, EntityFeatures.max_entities_v2(), 384}) |> Nx.as_type(:f32),
      "ent_mask" => Nx.broadcast(1.0, {1, EntityFeatures.max_entities_v2()}) |> Nx.as_type(:f32)
    }

    p_in =
      Map.merge(v_in, %{
        "opt_struct" => Nx.broadcast(0.0, {1, 16, c_dim}) |> Nx.as_type(:f32),
        "opt_embs" => Nx.broadcast(0.0, {1, 16, 384}) |> Nx.as_type(:f32),
        "opt_mask" => Nx.broadcast(1.0, {1, 16}) |> Nx.as_type(:f32),
        "opt_links" =>
          Nx.broadcast(0.0, {1, 16, EntityFeatures.max_entities_v2(), EntityFeatures.link_dim()})
          |> Nx.as_type(:f32)
      })

    bundle = %{
      kind: :entity_link_v1,
      arch: arch,
      max_e: EntityFeatures.max_entities_v2(),
      e_stat_dim: EntityFeatures.entity_stat_dim_v2(),
      max_k: 16,
      link_dim: EntityFeatures.link_dim(),
      value: %{params: vi.(v_in, Axon.ModelState.empty()), state_scaler: unit_scaler(s_dim)},
      policy: %{
        params: pi.(p_in, Axon.ModelState.empty()),
        state_scaler: unit_scaler(s_dim),
        opt_scaler: unit_scaler(c_dim)
      },
      noul: %{
        params: ni.(Nx.broadcast(0.0, {1, n_dim}) |> Nx.as_type(:f32), Axon.ModelState.empty()),
        scaler: unit_scaler(n_dim)
      }
    }

    rt =
      EntityLinkBot.compile_runtime(bundle, encoder)
      |> Map.put(:noul_pred, extreme_noul_pred(target_p))

    EntityLinkBot.scorer(rt)
  end

  test "PremeMl.prob_to_score maps [0, 1] onto 0..4 scale" do
    assert PremeMl.prob_to_score(0) == 0.0
    assert PremeMl.prob_to_score(0.0) == 0.0
    assert_in_delta PremeMl.prob_to_score(0.5), 2.0, 1.0e-9
    assert PremeMl.prob_to_score(1) == 4.0
    assert PremeMl.prob_to_score(1.0) == 4.0
  end

  @tag timeout: 180_000
  test "every remaining bot answers choice, noul, and score (at p=0 and p=1) and preme-agents accepts every answer" do
    encoder = offline_encoder()

    bots = [
      {"ScholarBot", &build_scholar_scorer/1},
      {"AxonBot", &build_axon_scorer/1},
      {"BumblebeeBot (:hybrid)", &build_bumblebee_scorer(:hybrid, encoder, &1)},
      {"BumblebeeBot (:text_only)", &build_bumblebee_scorer(:text_only, encoder, &1)},
      {"EntityBot.scorer", fn p -> EntityBot.scorer(build_entity_runtime(encoder, p)) end},
      {"EntityBot.ensemble_scorer",
       fn p ->
         rt = build_entity_runtime(encoder, p)
         EntityBot.ensemble_scorer([{rt, 0.6}, {rt, 0.4}])
       end},
      {"EntityLinkBot", &build_entity_link_scorer(encoder, &1)}
    ]

    for {name, build_fn} <- bots, target_p <- [0.0, 1.0] do
      scorer = build_fn.(target_p)
      {proj, hand_cards, first_hand_oid, ctx} = sample_proj_and_ctx(scorer)

      # Direct score-range check on all 3 question types
      {:ok, direct} =
        scorer.(%{
          proj: proj,
          kind: :mulligan_bottom,
          observation: "Turn 0",
          questions: %{
            "q_choice" => %{
              "type" => "choice",
              "criteria" => %{"o000" => "Pass priority", "o001" => "Cast: Test Card 1"}
            },
            "q_noul" => %{"type" => "noul", "instructions" => "Keep hand?"},
            "q_score" => %{
              "type" => "score",
              "instructions" => "Put on bottom?",
              "criteria" => ["Strongly no", "Lean no", "Neutral", "Lean yes", "Strongly yes"]
            }
          }
        })

      choice_probs = direct["q_choice"]["probabilities"]
      assert_in_delta choice_probs["o000"] + choice_probs["o001"], 1.0, 1.0e-5

      noul_p = direct["q_noul"]["noul"]
      assert is_number(noul_p) and noul_p >= 0.0 and noul_p <= 1.0

      score_val = direct["q_score"]["score"]

      assert is_number(score_val) and score_val >= 0.0 and score_val <= 4.0,
             "#{name} (p=#{target_p}) returned out-of-range score #{inspect(score_val)}"

      if target_p == 0.0 do
        assert score_val < 0.01, "#{name} at p=0 expected score near 0.0, got #{score_val}"
      else
        assert score_val > 3.99 and score_val <= 4.0,
               "#{name} at p=1 expected score near 4.0, got #{score_val}"
      end

      # 1. preme-agents accepts "choice" via DecisionClient.choose_action
      {_act, choice_trace, ctx1} =
        DecisionClient.choose_action(
          proj,
          [:pass_priority, {:cast_spell, first_hand_oid, %{using: :normal}}],
          [],
          ctx
        )

      assert choice_trace.fallback? == false, "#{name} choice fell back: #{inspect(choice_trace)}"
      assert ctx1.stats.fallbacks == 0

      # 2. preme-agents accepts "noul" via DecisionClient.answer_prompt(:mulligan_decision)
      {_mull_ans, noul_trace, ctx2} =
        DecisionClient.answer_prompt(
          proj,
          %{
            kind: :mulligan_decision,
            message: "Mulligan?",
            options: %{choices: [:keep, :mulligan]}
          },
          [],
          ctx1
        )

      assert noul_trace.fallback? == false, "#{name} noul fell back: #{inspect(noul_trace)}"
      assert ctx2.stats.fallbacks == 0

      # 3. preme-agents accepts "score" via DecisionClient.answer_prompt(:mulligan_bottom, count: 4)
      {_bot_ans, score_trace, ctx3} =
        DecisionClient.answer_prompt(
          proj,
          %{
            kind: :mulligan_bottom,
            message: "Put 4 cards on bottom",
            options: %{count: 4, hand: hand_cards}
          },
          [],
          ctx2
        )

      assert score_trace.metric == :score

      assert score_trace.fallback? == false,
             "#{name} (p=#{target_p}) score fell back: #{inspect(score_trace.fallback_reason)}"

      assert ctx3.stats.fallbacks == 0
    end
  end
end

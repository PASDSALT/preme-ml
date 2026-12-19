defmodule PremeMl.BotsTest do
  use ExUnit.Case

  alias PremeMl.AxonBot
  alias PremeMl.Features
  alias PremeMl.IsmctsBot
  alias PremeMl.ScholarBot

  test "ScholarBot trains on tiny dataset and scores choices + plays demo game" do
    s_dim = Features.state_dim()
    c_dim = Features.combined_dim()
    n_dim = s_dim + 8

    mk_vec = fn d, seed ->
      for i <- 1..d, do: :math.sin((seed + i) * 0.37)
    end

    ds = %{
      value_train:
        for(i <- 1..40, do: {mk_vec.(s_dim, i), if(rem(i, 2) == 0, do: 1.0, else: 0.0)}),
      value_val:
        for(i <- 41..50, do: {mk_vec.(s_dim, i), if(rem(i, 2) == 0, do: 1.0, else: 0.0)}),
      policy_train:
        for i <- 1..30 do
          %{
            kind: :priority,
            rows: [mk_vec.(c_dim, i * 2), mk_vec.(c_dim, i * 2 + 1)],
            probs: [0.8, 0.2],
            won?: rem(i, 2) == 0
          }
        end,
      policy_val:
        for i <- 31..35 do
          %{
            kind: :priority,
            rows: [mk_vec.(c_dim, i * 2), mk_vec.(c_dim, i * 2 + 1)],
            probs: [0.7, 0.3],
            won?: true
          }
        end,
      noul_train:
        for(
          i <- 1..20,
          do: %{
            kind: :mulligan,
            vec: mk_vec.(n_dim, i),
            prob: if(rem(i, 2) == 0, do: 0.9, else: 0.2),
            won?: true
          }
        ),
      noul_val:
        for(i <- 21..25, do: %{kind: :mulligan, vec: mk_vec.(n_dim, i), prob: 0.8, won?: true})
    }

    bundle = ScholarBot.train(ds, ridge_alpha: 10.0, value_max_iter: 20)
    scorer = ScholarBot.scorer(bundle)
    value_fn = fn proj, vid -> ScholarBot.predict_value(bundle, proj, vid) end

    # Also wrap Scholar inside IsmctsBot and play a complete Demo match vs Heuristic!
    ismcts_scorer =
      IsmctsBot.scorer(scorer, value_fn, num_worlds: 2, max_candidates: 3, rollout_steps: 8)

    {deck1, deck2, setup} = PremeAgents.Demo.setup()

    {:ok, res} =
      PremeAgents.play(
        deck1,
        deck2,
        [
          seed: 42,
          max_turns: 12,
          seat1_backend: :local,
          seat1_name: "Scholar-ISMCTS",
          seat1_model: "preme-ml/test-ismcts",
          seat1_client_opts: [local_scorer: ismcts_scorer],
          seat2_backend: :heuristic
        ] ++ setup
      )

    assert res.seat_stats["seat1"].fallbacks == 0
    assert res.seat_stats["seat1"].api_calls > 0
  end

  test "AxonBot value and set-context policy models build and infer cleanly" do
    val_model = AxonBot.build_value_model()
    {v_init, v_pred} = Axon.build(val_model, compiler: EXLA)
    vx = Nx.broadcast(0.0, {2, Features.state_dim()}) |> Nx.as_type(:f32)
    vp = v_init.(vx, Axon.ModelState.empty())
    vo = v_pred.(vp, vx)
    assert Nx.shape(vo) == {2, 1}

    pol_model = AxonBot.build_policy_model()
    {p_init, p_pred} = Axon.build(pol_model, compiler: EXLA)

    pin = %{
      "x" => Nx.broadcast(0.0, {2, 16, Features.combined_dim()}) |> Nx.as_type(:f32),
      "mask" => Nx.broadcast(1.0, {2, 16}) |> Nx.as_type(:f32)
    }

    pp = p_init.(pin, Axon.ModelState.empty())
    po = p_pred.(pp, pin)
    assert Nx.shape(po) == {2, 16}

    # Verify save!/load! round-trip persists real tensor weights (not EXLA NIF refs)
    tmp_path =
      Path.join(
        System.tmp_dir!(),
        "preme_ml_axon_roundtrip_#{System.unique_integer([:positive])}.etf"
      )

    bundle = %{
      kind: :axon_v1,
      max_k: 16,
      value: %{
        params: vp,
        scaler: %{
          mean: List.duplicate(0.0, Features.state_dim()),
          std: List.duplicate(1.0, Features.state_dim())
        }
      },
      policy: %{
        params: pp,
        scaler: %{
          mean: List.duplicate(0.0, Features.combined_dim()),
          std: List.duplicate(1.0, Features.combined_dim())
        }
      },
      noul: %{params: vp, scaler: %{mean: [], std: []}}
    }

    AxonBot.save!(bundle, tmp_path)
    assert File.stat!(tmp_path).size > 20_000
    loaded = AxonBot.load!(tmp_path)
    vo2 = v_pred.(loaded.value.params, vx)
    assert_in_delta Nx.to_number(Nx.sum(Nx.abs(Nx.subtract(vo, vo2)))), 0.0, 1.0e-5
    File.rm!(tmp_path)
  end

  test "BumblebeeBot text_only and hybrid scoring heads build and infer cleanly" do
    for mode <- [:text_only, :hybrid] do
      m = PremeMl.BumblebeeBot.build_model(mode, 16)
      {init_fn, pred_fn} = Axon.build(m, compiler: EXLA)

      base = %{
        "obs_emb" => Nx.broadcast(0.0, {2, 384}) |> Nx.as_type(:f32),
        "opt_emb" => Nx.broadcast(0.0, {2, 16, 384}) |> Nx.as_type(:f32),
        "mask" => Nx.broadcast(1.0, {2, 16}) |> Nx.as_type(:f32)
      }

      inp =
        if mode == :hybrid,
          do:
            Map.put(
              base,
              "struct_x",
              Nx.broadcast(0.0, {2, 16, Features.combined_dim()}) |> Nx.as_type(:f32)
            ),
          else: base

      params = init_fn.(inp, Axon.ModelState.empty())
      out = pred_fn.(params, inp)
      assert Nx.shape(out) == {2, 16}
    end
  end

  test "BumblebeeBot.compact_obs skips static deck headers and keeps live stack/board/hand" do
    raw = """
    TOURNAMENT MATCHUP (Open Top 8 Decklists):
    Your deck (2004 UW Control): Wrath/Vengeance sweepers.
    Opponent deck (2004 Mirrodin Affinity): Ravager Affinity.

    GAME STATE | You: seat2 | Turn 10 (OPPONENT'S TURN) | Phase: precombat_main | Active: seat1 | Priority: "seat2" | Untapped mana: 2 (1W 1U)

    PLAYERS:
      seat2 (YOU): life=15 hand=3 lib=49 gy=3
      seat1 (OPP): life=20 hand=3 lib=45 gy=4 untapped=3 (1U 1B 1C)

    STACK (top first):
      1. [#182] Shrapnel Blast (ctrl=seat1) -> [player seat2] — Shrapnel Blast deals 5 damage to any target.

    BATTLEFIELD:
      seat2 (YOU):
        Lands: 1x Island(u), 1x Plains(u)
      seat1 (OPP):
        [#147] Frogmite {4} (artifact creature - Frog 9/3) — Affinity for artifacts

    YOUR HAND:
      [#127] Mana Leak {1}{U} (instant) — Counter target spell unless its controller pays {3}.

    YOUR DECKLIST:
      4x Wrath of God
    """

    compact = PremeMl.BumblebeeBot.compact_obs(raw, :live_state)
    refute String.contains?(compact, "TOURNAMENT MATCHUP")
    refute String.contains?(compact, "Wrath of God")
    refute String.contains?(compact, "[#182]")
    assert String.contains?(compact, "Turn 10")
    assert String.contains?(compact, "Shrapnel Blast")
    assert String.contains?(compact, "Frogmite")
    assert String.contains?(compact, "Mana Leak")

    role = PremeMl.BumblebeeBot.compact_obs(raw, :role)
    assert String.contains?(role, "2004 UW Control")
    refute String.contains?(role, "Wrath of God")
  end
end

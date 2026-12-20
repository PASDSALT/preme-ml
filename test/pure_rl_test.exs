defmodule PremeMl.PureRlTest do
  use ExUnit.Case

  alias PremeMl.AxonBot
  alias PremeMl.PureRl

  test "PureRl initializes tabula rasa bundle, generates self-play, trains Gen 1, and plays with pure-neural search" do
    bundle0 = PureRl.init_random_bundle(7)
    assert bundle0.kind == :axon_v1
    assert bundle0.pure_rl? == true
    assert bundle0.generation == 0

    {deck1, deck2, setup} = PremeAgents.Demo.setup()
    loaded_ms = [{"demo-mirror", deck1, deck2}]

    sp =
      PureRl.generate_self_play(loaded_ms, setup, nil,
        pairs_per_matchup: 3,
        seed_base: 77_000,
        max_concurrency: 4,
        max_turns: 70,
        random?: true
      )

    assert sp.stats.total_games == 6
    assert sp.stats.decisive_games >= 1
    assert sp.stats.value_states > 0
    assert sp.stats.policy_decs > 0

    # Ensure tiny 4-game test splits always have >=1 val example
    ensure_split = fn tr, va ->
      cond do
        tr != [] and va != [] -> {tr, va}
        tr != [] -> {tr, Enum.take(tr, max(div(length(tr), 5), 1))}
        va != [] -> {va, va}
        true -> {[], []}
      end
    end

    {v_tr, v_va} = ensure_split.(sp.v_tr, sp.v_va)
    {p_tr, p_va} = ensure_split.(sp.p_tr, sp.p_va)
    {n_tr, n_va} = ensure_split.(sp.n_tr, sp.n_va)

    buf = %{v_tr: v_tr, v_va: v_va, p_tr: p_tr, p_va: p_va, n_tr: n_tr, n_va: n_va}

    bundle1 =
      PureRl.train_generation(buf,
        generation: 1,
        init_bundle: bundle0,
        value_epochs: 1,
        policy_epochs: 1,
        noul_epochs: 1,
        batch_size: 16
      )

    assert bundle1.pure_rl? == true
    assert bundle1.generation == 1
    assert is_number(bundle1.metrics.value.acc)
    assert is_number(bundle1.metrics.policy.top1)

    rt1 = AxonBot.compile_runtime(bundle1)

    # Play a complete Demo game using PureRl's pure-neural tactical lookahead (zero Heuristic)
    sc =
      PureRl.scorer(rt1,
        search?: true,
        num_worlds: 2,
        max_candidates: 3,
        rollout_steps: 4
      )

    {:ok, res} =
      PremeAgents.play(
        deck1,
        deck2,
        [
          seed: 99,
          max_turns: 12,
          seat1_backend: :local,
          seat1_name: "PureRL-Test",
          seat1_model: "preme-ml/pure-rl-test",
          seat1_client_opts: [local_scorer: sc],
          seat2_backend: :heuristic
        ] ++ setup
      )

    assert res.seat_stats["seat1"].fallbacks == 0
    assert res.seat_stats["seat1"].api_calls > 0
  end
end

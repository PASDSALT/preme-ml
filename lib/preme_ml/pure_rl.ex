defmodule PremeMl.PureRl do
  @moduledoc """
  Zero-Imitation Pure Reinforcement Learning (Tabula Rasa AlphaZero + Advantage-Weighted
  Regression) built strictly with `Nx`, `EXLA`, `Axon`, `Polaris`, and `Preme.Engine`.

  Learns *Magic: The Gathering* completely from scratch with **zero** Jev replays,
  **zero** Gemini replays, **zero** Heuristic demonstrations, and **zero** Heuristic
  rollouts — using only exact binary game outcomes (`z in {0, 1}`) from `Preme.Engine`:

    1. **Gen 0 (Tabula Rasa):** Plays self-play games with uniform random legal actions
       to seed the initial Value network `V_1(s)` (exact win/loss BCE) and first Policy
       `pi_1(a|s)` via Advantage-Weighted Regression (`w = exp(beta * (z - V(s)))`).
    2. **Gen 1..G (Pure-Neural Expert Iteration + AWR):** On tactical and contested
       decisions, runs bounded hidden-information-safe lookahead directly on `Preme.Engine`,
       settling combat/stack strictly with the bot's own neural policy `pi_g` (never
       `Heuristic`) and scoring settled leaves with `V_g(s')`. Distills the resulting
       search-improved distribution `pi_search` back into `pi_{g+1}` weighted by outcome
       advantage while recalibrating `V_{g+1}` and `n_{g+1}` on a rolling self-play buffer.
  """

  import Nx.Defn

  alias Preme.Engine
  alias Preme.PaymentPlanner
  alias Preme.Projection
  alias PremeAgents.ActionDedup
  alias PremeAgents.CoordinatedDecision
  alias PremeMl.AxonBot
  alias PremeMl.Features

  @max_k 16

  @doc """
  Initializes a fresh tabula rasa `AxonBot`-compatible bundle with zero external data,
  fitted with identity scalers (replaced on Gen 0 self-play states before Gen 1 training).
  """
  def init_random_bundle(_seed \\ 42) do
    {vi, _vp} = Axon.build(AxonBot.build_value_model(), compiler: EXLA)

    {pi, _pp} =
      Axon.build(AxonBot.build_policy_model(Features.combined_dim(), @max_k), compiler: EXLA)

    {ni, _np} = Axon.build(AxonBot.build_noul_model(), compiler: EXLA)

    v_params =
      vi.(
        Nx.broadcast(0.0, {2, Features.state_dim()}) |> Nx.as_type(:f32),
        Axon.ModelState.empty()
      )

    p_params =
      pi.(
        %{
          "x" => Nx.broadcast(0.0, {2, @max_k, Features.combined_dim()}) |> Nx.as_type(:f32),
          "mask" => Nx.broadcast(1.0, {2, @max_k}) |> Nx.as_type(:f32)
        },
        Axon.ModelState.empty()
      )

    n_params =
      ni.(
        Nx.broadcast(0.0, {2, Features.state_dim() + 8}) |> Nx.as_type(:f32),
        Axon.ModelState.empty()
      )

    %{
      kind: :axon_v1,
      pure_rl?: true,
      generation: 0,
      max_k: @max_k,
      value: %{params: v_params, scaler: identity_scaler(Features.state_dim())},
      policy: %{params: p_params, scaler: identity_scaler(Features.combined_dim())},
      noul: %{params: n_params, scaler: identity_scaler(Features.state_dim() + 8)},
      metrics: %{generation: 0}
    }
  end

  @doc """
  Returns a `PremeAgents` `:local_scorer` backed strictly by the agent's own neural
  networks (`runtime`) and optional pure-neural lookahead (ZERO Heuristic).

  Options:
    * `:random?` — uniform random tabula rasa policy for Gen 0 (default `false`)
    * `:search?` — enable pure-neural engine lookahead using `V(s)` & `pi(a|s)` (default `true`)
    * `:num_worlds` — determinized worlds per search (default `3`)
    * `:max_candidates` — max candidates searched (default `5`)
    * `:rollout_steps` — max pure-neural settlement steps (default `6`)
    * `:prior_weight` — weight on `log(pi)` during search (default `0.75`)
    * `:value_weight` — weight on `logit(Q_V)` during search (default `1.15`)
    * `:explore_temp` — Gumbel exploration noise scale for self-play turns `<= :explore_max_turn` (default `0.0`)
    * `:explore_max_turn` — max turn for exploration noise (default `12`)
    * `:recorder_ets` — optional ETS table ref recording `{game_id, step}` trajectories in memory
    * `:game_id` — identifier key used with `:recorder_ets`
  """
  def scorer(runtime, opts \\ []) do
    cfg = %{
      random?: Keyword.get(opts, :random?, false),
      search?: Keyword.get(opts, :search?, true),
      num_worlds: Keyword.get(opts, :num_worlds, 3),
      max_candidates: Keyword.get(opts, :max_candidates, 5),
      rollout_steps: Keyword.get(opts, :rollout_steps, 6),
      prior_weight: Keyword.get(opts, :prior_weight, 0.75),
      value_weight: Keyword.get(opts, :value_weight, 1.15),
      explore_temp: Keyword.get(opts, :explore_temp, 0.0),
      explore_max_turn: Keyword.get(opts, :explore_max_turn, 12),
      recorder_ets: Keyword.get(opts, :recorder_ets),
      game_id: Keyword.get(opts, :game_id)
    }

    fn req ->
      proj = req.proj || %{}
      viewer_id = Map.get(proj, :viewer_id, "seat1")
      kind = req.kind || :priority
      turn = Map.get(proj, :turn_number, 0)

      answers =
        Map.new(req.questions, fn {qk, q} ->
          case q["type"] do
            "choice" ->
              crit = q["criteria"] || %{}
              pairs = crit |> Enum.sort_by(&elem(&1, 0))
              keys = Enum.map(pairs, &elem(&1, 0))
              texts = Enum.map(pairs, &elem(&1, 1))
              k_len = length(keys)

              {s_vec, rows} = Features.featurize_options(proj, viewer_id, kind, texts)

              base_probs =
                if cfg.random? or is_nil(runtime) do
                  List.duplicate(1.0 / max(k_len, 1), k_len)
                else
                  AxonBot.score_choice(runtime, proj, viewer_id, kind, texts)
                end

              prior_map = Enum.zip(keys, base_probs) |> Map.new()

              {target_map, searched?} =
                if not cfg.random? and cfg.search? and should_pure_search?(req, keys, cfg) do
                  case run_pure_neural_lookahead(req, prior_map, runtime, cfg) do
                    {:ok, smap} -> {smap, true}
                    :skip -> {prior_map, false}
                  end
                else
                  {prior_map, false}
                end

              played_map =
                if cfg.random? do
                  add_gumbel_noise(prior_map, 1.0)
                else
                  if cfg.explore_temp > 0.0 and turn <= cfg.explore_max_turn do
                    add_gumbel_noise(target_map, cfg.explore_temp)
                  else
                    target_map
                  end
                end

              if cfg.recorder_ets && kind != :play_draw && k_len >= 2 && k_len <= @max_k do
                {chosen_k, _} = Enum.max_by(played_map, &elem(&1, 1))
                chosen_idx = Enum.find_index(keys, &(&1 == chosen_k)) || 0
                target_probs = Enum.map(keys, &Map.get(target_map, &1, 0.0))

                :ets.insert(
                  cfg.recorder_ets,
                  {cfg.game_id,
                   {:choice, viewer_id, turn, kind, s_vec, rows, target_probs, chosen_idx,
                    searched?}}
                )
              end

              {qk, %{"probabilities" => played_map}}

            "noul" ->
              q_text = Map.get(q, "instructions", "")
              n_vec = Features.noul_features(proj, viewer_id, kind, q_text)

              base_p =
                if cfg.random? or is_nil(runtime) do
                  # Mild exploratory randomization around 0.65 keep rate at Gen 0
                  if :rand.uniform() < 0.72, do: 0.75, else: 0.25
                else
                  p0 = AxonBot.score_noul(runtime, proj, viewer_id, kind, q_text)

                  if cfg.explore_temp > 0.0 and turn <= cfg.explore_max_turn do
                    eps = (:rand.uniform() - 0.5) * 0.45 * cfg.explore_temp
                    (p0 + eps) |> max(0.05) |> min(0.95)
                  else
                    p0
                  end
                end

              if cfg.recorder_ets do
                :ets.insert(
                  cfg.recorder_ets,
                  {cfg.game_id, {:noul, viewer_id, kind, n_vec, base_p >= 0.5}}
                )
              end

              {qk, %{"noul" => base_p}}

            "score" ->
              q_text = Map.get(q, "instructions", "")

              p =
                if cfg.random? or is_nil(runtime) do
                  :rand.uniform()
                else
                  AxonBot.score_noul(runtime, proj, viewer_id, kind, q_text)
                end

              {qk, %{"score" => 1.0 + 4.0 * p}}
          end
        end)

      {:ok, answers}
    end
  end

  @doc """
  Generates `pairs_per_matchup * 2 * length(loaded_ms)` pure self-play games completely
  in memory (ETS trajectories — zero `.json.gz` disk overhead), returning extracted
  `{value_examples, policy_examples, noul_examples, stats}` tagged strictly by exact
  game outcomes `z in {0.0, 1.0}`.
  """
  def generate_self_play(loaded_ms, setup, runtime, opts \\ []) do
    pairs = Keyword.get(opts, :pairs_per_matchup, 16)
    seed_base = Keyword.get(opts, :seed_base, 11_000_000)
    max_conc = Keyword.get(opts, :max_concurrency, 10)
    max_turns = Keyword.get(opts, :max_turns, 45)
    random? = Keyword.get(opts, :random?, false)
    search? = Keyword.get(opts, :search?, false)
    explore_temp = Keyword.get(opts, :explore_temp, if(random?, do: 1.0, else: 0.45))
    league_rts = Keyword.get(opts, :league_rts, [])

    ets = :ets.new(:pure_rl_traj, [:bag, :public])
    t0 = System.monotonic_time(:millisecond)

    jobs =
      loaded_ms
      |> Enum.with_index()
      |> Enum.flat_map(fn {{m_id, d1, d2}, m_idx} ->
        for p_idx <- 1..pairs, swap <- [false, true] do
          seed = seed_base + m_idx * 1000 + p_idx
          gid = "#{m_id}-p#{p_idx}-#{if swap, do: "b", else: "a"}"
          # Self-play league: 60% current vs current, 40% current vs historical past checkpoint
          opp_rt =
            if league_rts != [] and rem(p_idx + m_idx, 5) in [3, 4] do
              Enum.at(league_rts, rem(seed, length(league_rts)))
            else
              runtime
            end

          {gid, m_id, d1, d2, seed, swap, opp_rt}
        end
      end)

    outcomes =
      jobs
      |> Task.async_stream(
        fn {gid, m_id, d1, d2, seed, swap, opp_rt} ->
          make_sc = fn rt, is_rand? ->
            scorer(rt,
              random?: is_rand?,
              search?: search? and not is_rand?,
              num_worlds: Keyword.get(opts, :num_worlds, 3),
              max_candidates: Keyword.get(opts, :max_candidates, 5),
              rollout_steps: Keyword.get(opts, :rollout_steps, 6),
              prior_weight: Keyword.get(opts, :prior_weight, 0.85),
              value_weight: Keyword.get(opts, :value_weight, 1.05),
              explore_temp: explore_temp,
              explore_max_turn: Keyword.get(opts, :explore_max_turn, 18),
              recorder_ets: ets,
              game_id: gid
            )
          end

          sc_cur = make_sc.(runtime, random?)
          sc_opp = make_sc.(opp_rt, is_nil(opp_rt))
          {sc1, sc2} = if swap, do: {sc_opp, sc_cur}, else: {sc_cur, sc_opp}

          try do
            {:ok, replay, diag} =
              PremeAgents.record_with_diagnostics(
                d1,
                d2,
                [
                  id: gid,
                  matchup_id: m_id,
                  seed: seed,
                  max_turns: max_turns,
                  max_steps: 1_200,
                  seat1_backend: :local,
                  seat1_name: "PureRL-A",
                  seat1_model: "preme-ml/pure-rl",
                  seat1_client_opts: [local_scorer: sc1],
                  seat2_backend: :local,
                  seat2_name: "PureRL-B",
                  seat2_model: "preme-ml/pure-rl",
                  seat2_client_opts: [local_scorer: sc2]
                ] ++ setup
              )

            # ETS rows precede execution and lack per-attempt references. Reject the
            # entire trajectory if any proposal could have been replaced or undone.
            gate =
              cond do
                diag.substitutions > 0 or
                    Enum.any?(diag.attempts, &match?(%{outcome: {:cancelled, _}}, &1)) ->
                  {:error, :recovery}

                Enum.any?(replay.beats, &(&1.decision && &1.decision[:fallback?])) ->
                  {:error, :fallback}

                true ->
                  PremeMl.Native.Verification.check(
                    setup[:card_store],
                    diag.decks,
                    diag,
                    diag.card_store_digest
                  )
              end

            res = replay.result
            {:ok, gid, res.winner_player_id, res.turn_count, res.ended_reason, gate}
          rescue
            e -> {:error, gid, Exception.message(e)}
          end
        end,
        max_concurrency: max_conc,
        ordered: true,
        timeout: 120_000,
        on_timeout: :kill_task
      )
      |> Stream.zip(jobs)
      |> Enum.map(fn
        {{:ok, {:ok, gid, w, turns, reason, gate}}, _} -> {gid, w, turns, reason, gate}
        {{:ok, {:error, gid, why}}, _} -> {gid, nil, 0, nil, {:error, why}}
        {{:exit, why}, job} -> {elem(job, 0), nil, 0, nil, {:error, why}}
      end)

    decisive = for {gid, w, t, r, :ok} <- outcomes, w in ["seat1", "seat2"], do: {gid, w, t, r}

    # Strict game-level 90/10 split so Value/Policy validation NEVER leaks across the same game!
    init_acc = %{v_tr: [], v_va: [], p_tr: [], p_va: [], n_tr: [], n_va: []}

    data =
      Enum.reduce(decisive, init_acc, fn {gid, winner, _t, _r}, acc ->
        is_val? = :erlang.phash2(gid, 10) == 0
        steps = :ets.lookup(ets, gid) |> Enum.map(&elem(&1, 1))

        {gv, gp, gn} =
          Enum.reduce(steps, {[], [], []}, fn
            {:choice, pid, turn, kind, s_vec, rows, target_probs, chosen_idx, searched?},
            {v, p, n} ->
              won? = pid == winner
              y = if won?, do: 1.0, else: 0.0
              v2 = if turn >= 1, do: [{s_vec, y} | v], else: v

              pol_ex = %{
                kind: kind,
                s_vec: s_vec,
                rows: rows,
                target_probs: target_probs,
                chosen_idx: chosen_idx,
                searched?: searched?,
                won?: won?,
                y: y
              }

              {v2, [pol_ex | p], n}

            {:noul, pid, _kind, n_vec, yes?}, {v, p, n} ->
              won? = pid == winner

              target =
                case {yes?, won?} do
                  {true, true} -> 0.85
                  {false, false} -> 0.70
                  {true, false} -> 0.30
                  {false, true} -> 0.15
                end

              {v, p, [%{vec: n_vec, prob: target, won?: won?} | n]}
          end)

        if is_val? do
          %{acc | v_va: gv ++ acc.v_va, p_va: gp ++ acc.p_va, n_va: gn ++ acc.n_va}
        else
          %{acc | v_tr: gv ++ acc.v_tr, p_tr: gp ++ acc.p_tr, n_tr: gn ++ acc.n_tr}
        end
      end)

    :ets.delete(ets)
    dt_s = Float.round((System.monotonic_time(:millisecond) - t0) / 1000.0, 1)

    avg_turns =
      if outcomes == [],
        do: 0.0,
        else: Float.round(Enum.sum(Enum.map(outcomes, &elem(&1, 2))) / length(outcomes), 1)

    stats = %{
      total_games: length(outcomes),
      rejected: for({gid, _, _, _, {:error, why}} <- outcomes, do: {gid, why}),
      decisive_games: length(decisive),
      avg_turns: avg_turns,
      elapsed_s: dt_s,
      value_states: length(data.v_tr) + length(data.v_va),
      policy_decs: length(data.p_tr) + length(data.p_va),
      noul_decs: length(data.n_tr) + length(data.n_va)
    }

    Map.put(data, :stats, stats)
  end

  @doc """
  Trains a new pure-RL generation (`V`, `pi`, `noul`) strictly from game-split
  self-play buffer data using exact outcome BCE for `V`, Counterfactual AWR +
  optional tactical search Expert Iteration for `pi`, and outcome-weighted BCE for `noul`.
  """
  def train_generation(buf_data, opts \\ []) when is_map(buf_data) do
    gen = Keyword.get(opts, :generation, 1)
    init_bundle = Keyword.get(opts, :init_bundle)
    use_search_targets? = Keyword.get(opts, :use_search_targets?, false)
    val_epochs = Keyword.get(opts, :value_epochs, 8)
    pol_epochs = Keyword.get(opts, :policy_epochs, 10)
    noul_epochs = Keyword.get(opts, :noul_epochs, 10)
    batch_size = Keyword.get(opts, :batch_size, 256)
    awr_beta = Keyword.get(opts, :awr_beta, 2.2)

    {val_tr, val_va} = ensure_nonempty_split(buf_data.v_tr, buf_data.v_va)
    {pol_tr, pol_va} = ensure_nonempty_split(buf_data.p_tr, buf_data.p_va)
    noul_tr = buf_data.n_tr
    noul_va = buf_data.n_va

    # 1. Train Value Network V_g(s) strictly on exact binary win/loss outcomes z (strict game split!)
    {v_params, v_scaler, v_metrics} =
      train_rl_value(
        val_tr,
        val_va,
        val_epochs,
        batch_size,
        if(gen >= 2 && init_bundle, do: init_bundle.value, else: nil),
        if(gen >= 2, do: 4.5e-4, else: 1.0e-3)
      )

    # Score every policy state with the freshly-trained V_g(s) to compute empirical advantage A = z - V(s)!
    {_vi, val_pred} = Axon.build(AxonBot.build_value_model(), compiler: EXLA)
    v_rt = %{bundle: %{value: %{params: v_params, scaler: v_scaler}}, val_pred: val_pred}

    pol_tr_weighted = attach_awr_targets(pol_tr, v_rt, use_search_targets?, awr_beta)
    pol_va_weighted = attach_awr_targets(pol_va, v_rt, use_search_targets?, awr_beta)

    # 2. Train Policy Network pi_g(a|s) via Counterfactual AWR + optional Search ExIt
    {p_params, p_scaler, p_metrics} =
      train_rl_policy(
        pol_tr_weighted,
        pol_va_weighted,
        pol_epochs,
        batch_size,
        if(gen >= 2 && init_bundle, do: init_bundle.policy, else: nil),
        if(gen >= 2, do: 5.5e-4, else: 1.0e-3)
      )

    # 3. Train Noul Network n_g(s) purely from game outcomes
    {n_params, n_scaler, n_metrics} =
      train_rl_noul(
        noul_tr,
        noul_va,
        noul_epochs,
        128,
        if(gen >= 2 && init_bundle, do: init_bundle.noul, else: nil)
      )

    IO.puts(
      "  [PureRL Gen #{gen}] V_sp(game-split): acc=#{Float.round(v_metrics.acc * 100, 1)}% ll=#{Float.round(v_metrics.logloss, 4)} (N=#{length(val_tr)}/#{length(val_va)}) | " <>
        "Pi_sp: top1=#{Float.round(p_metrics.top1 * 100, 1)}% kl=#{Float.round(p_metrics.kl, 4)} (N=#{length(pol_tr)}) | " <>
        "Noul: N=#{length(noul_tr)}"
    )

    %{
      kind: :axon_v1,
      pure_rl?: true,
      generation: gen,
      max_k: @max_k,
      value: %{params: v_params, scaler: v_scaler},
      policy: %{params: p_params, scaler: p_scaler},
      noul: %{params: n_params, scaler: n_scaler},
      metrics: %{generation: gen, value: v_metrics, policy: p_metrics, noul: n_metrics}
    }
  end

  defp ensure_nonempty_split(tr, va) do
    cond do
      tr != [] and va != [] -> {tr, va}
      tr != [] -> {tr, Enum.take(tr, max(div(length(tr), 10), 1))}
      va != [] -> {va, va}
      true -> {[], []}
    end
  end

  # --- Pure-Neural Tactical Lookahead (ZERO Heuristic, NEVER empty-stack main phase!) ---

  defp should_pure_search?(req, keys, _cfg) do
    proj = req.proj || %{}

    tactical? =
      cond do
        req.kind in [:attackers, :blockers, :targets] ->
          true

        req.kind == :priority ->
          (Map.get(proj, :stack, []) || []) != [] or Map.get(proj, :phase) == :combat

        true ->
          false
      end

    tactical? and is_function(req.determinize_fn, 1) and is_list(req.items) and length(keys) >= 2
  end

  defp run_pure_neural_lookahead(req, prior_probs, runtime, cfg) do
    viewer_id = req.proj.viewer_id
    card_store = req.ctx.card_store
    items_by_key = Map.new(req.items, fn {k, val, _api, _pretty} -> {k, val} end)

    sorted_keys =
      prior_probs
      |> Enum.sort_by(fn {_k, p} -> -p end)
      |> Enum.map(&elem(&1, 0))

    top_keys = Enum.take(sorted_keys, cfg.max_candidates)

    passive_key =
      Enum.find(sorted_keys, fn k ->
        val = Map.get(items_by_key, k)
        val == :pass_priority or val == %{}
      end)

    cand_keys =
      if passive_key && passive_key not in top_keys do
        Enum.take(top_keys, max(cfg.max_candidates - 1, 1)) ++ [passive_key]
      else
        top_keys
      end

    base_seed =
      :erlang.phash2(
        {req.proj.turn_number, req.proj.phase, req.proj.step, viewer_id, map_size(prior_probs)}
      )

    worlds =
      Enum.map(1..cfg.num_worlds, fn w ->
        req.determinize_fn.(base_seed + w * 7919) |> normalize_determinized_zones()
      end)

    stop_rule =
      cond do
        req.kind in [:attackers, :blockers] -> :post_combat
        req.kind == :targets or (Map.get(req.proj, :stack, []) || []) != [] -> :stack_clear
        true -> :next_settled
      end

    sim_leaves =
      for k <- cand_keys,
          val = Map.get(items_by_key, k),
          gs <- worlds do
        {k,
         simulate_pure_neural(gs, viewer_id, req.kind, val, card_store, runtime, stop_rule, cfg)}
      end

    {term_vals, non_term} =
      Enum.reduce(sim_leaves, {[], []}, fn
        {_k, nil}, acc ->
          acc

        {k, %{status: :finished, outcome: {:win, w}}}, {tv, nt} ->
          {[{k, if(w == viewer_id, do: 1.0, else: 0.0)} | tv], nt}

        {k, %{status: :finished}}, {tv, nt} ->
          {[{k, 0.5} | tv], nt}

        {k, leaf_gs}, {tv, nt} ->
          {tv, [{k, Projection.for_player(leaf_gs, viewer_id)} | nt]}
      end)

    non_term_vals =
      case non_term do
        [] ->
          []

        pairs ->
          vecs = Enum.map(pairs, fn {_k, p} -> Features.state_features(p, viewer_id) end)
          scores = AxonBot.predict_value_batch(runtime, vecs)
          Enum.zip(Enum.map(pairs, &elem(&1, 0)), scores)
      end

    q_by_key =
      (term_vals ++ non_term_vals)
      |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
      |> Map.new(fn {k, vs} -> {k, Enum.sum(vs) / length(vs)} end)

    valid_qs = Map.values(q_by_key)

    if length(valid_qs) < 2 do
      :skip
    else
      min_q = Enum.min(valid_qs)

      logits =
        Map.new(prior_probs, fn {k, p} ->
          q = Map.get(q_by_key, k, min_q)
          q_clamped = q |> max(0.01) |> min(0.99)
          v_logit = :math.log(q_clamped / (1.0 - q_clamped))

          term_bonus =
            cond do
              Map.has_key?(q_by_key, k) and q >= 0.99 -> 6.0
              Map.has_key?(q_by_key, k) and q <= 0.01 -> -6.0
              true -> 0.0
            end

          p_logit = :math.log(max(p, 1.0e-4))
          {k, cfg.prior_weight * p_logit + cfg.value_weight * v_logit + term_bonus}
        end)

      {:ok, softmax_map(logits)}
    end
  rescue
    _ -> :skip
  end

  defp simulate_pure_neural(gs, viewer_id, kind, item_val, card_store, runtime, stop_rule, cfg) do
    action = build_engine_action(gs, kind, item_val)

    if is_nil(action) do
      nil
    else
      case step_engine(gs, viewer_id, action, card_store) do
        {:ok, gs1} ->
          pure_neural_settle(
            gs1,
            card_store,
            runtime,
            cfg.rollout_steps,
            gs.turn_number,
            stop_rule
          )

        :error ->
          nil
      end
    end
  rescue
    _ -> nil
  end

  # Strictly ZERO-HEURISTIC settlement: settles combat/stack using ONLY the agent's own pi_g!
  defp pure_neural_settle(%{status: :finished} = gs, _store, _rt, _rem, _st, _rule), do: gs
  defp pure_neural_settle(gs, _store, _rt, 0, _st, _rule), do: gs

  defp pure_neural_settle(gs, store, rt, rem, start_turn, stop_rule) do
    settled? =
      stack_empty?(gs) and gs.pending_prompt == nil and
        case stop_rule do
          :stack_clear -> true
          :post_combat -> gs.phase != :combat or gs.turn_number > start_turn
          :next_settled -> true
        end

    if settled? do
      gs
    else
      case gs.pending_prompt do
        nil ->
          pid = gs.priority_player_id

          # Fast-pass if stack is empty and not in combat; otherwise let agent's own pi_g decide!
          if stack_empty?(gs) and gs.phase != :combat do
            case step_engine(gs, pid, :pass_priority, store) do
              {:ok, ns} -> pure_neural_settle(ns, store, rt, rem - 1, start_turn, stop_rule)
              :error -> gs
            end
          else
            act = choose_pure_neural_priority(gs, pid, store, rt)

            case step_engine(gs, pid, act, store) do
              {:ok, ns} -> pure_neural_settle(ns, store, rt, rem - 1, start_turn, stop_rule)
              :error -> gs
            end
          end

        %{kind: :pay_mana} ->
          case drain_pay_mana(gs, store, 10) do
            {:ok, ns} -> pure_neural_settle(ns, store, rt, rem - 1, start_turn, stop_rule)
            _ -> gs
          end

        %{id: prompt_id, player_id: pid} = prompt ->
          ans = answer_pure_neural_prompt(gs, pid, prompt, rt)

          case step_engine(gs, pid, {:respond, prompt_id, ans}, store) do
            {:ok, ns} -> pure_neural_settle(ns, store, rt, rem - 1, start_turn, stop_rule)
            :error -> gs
          end
      end
    end
  end

  defp choose_pure_neural_priority(gs, pid, _store, rt) do
    acts = Engine.legal_actions(gs, pid)

    if length(acts) <= 1 do
      List.first(acts) || :pass_priority
    else
      proj = Projection.for_player(gs, pid)
      deduped = ActionDedup.dedup_legal_actions(acts, proj, &pretty_short/2) |> Enum.take(@max_k)
      texts = Enum.map(deduped, &elem(&1, 1))
      probs = AxonBot.score_choice(rt, proj, pid, :priority, texts)
      {best_entry, _} = Enum.zip(deduped, probs) |> Enum.max_by(&elem(&1, 1))
      elem(best_entry, 0)
    end
  rescue
    _ -> :pass_priority
  end

  defp answer_pure_neural_prompt(gs, pid, %{kind: :declare_blockers, options: opts}, rt) do
    proj = Projection.for_player(gs, pid)
    blockers = Map.get(opts, :blockers, [])
    attackers = Map.get(opts, :attackers, [])

    if blockers == [] or attackers == [] do
      %{}
    else
      plans =
        CoordinatedDecision.plan_blockers(proj, blockers, attackers)
        |> Enum.take(@max_k)

      case plans do
        [] ->
          %{}

        [{single, _, _}] ->
          single

        many ->
          texts = Enum.map(many, &elem(&1, 1))
          probs = AxonBot.score_choice(rt, proj, pid, :blockers, texts)
          {best, _} = Enum.zip(many, probs) |> Enum.max_by(&elem(&1, 1))
          elem(best, 0)
      end
    end
  rescue
    _ -> %{}
  end

  defp answer_pure_neural_prompt(gs, pid, %{kind: :choose_targets, options: opts}, rt) do
    tgts = Map.get(opts, :legal_targets, []) |> Enum.take(@max_k)
    min_t = Map.get(opts, :min_targets, 1)

    cond do
      tgts == [] ->
        []

      length(tgts) == 1 or min_t != 1 ->
        Enum.take(tgts, max(min_t, 1))

      true ->
        proj = Projection.for_player(gs, pid)
        texts = Enum.map(tgts, &inspect/1)
        probs = AxonBot.score_choice(rt, proj, pid, :targets, texts)
        {best, _} = Enum.zip(tgts, probs) |> Enum.max_by(&elem(&1, 1))
        [best]
    end
  rescue
    _ -> []
  end

  defp answer_pure_neural_prompt(_gs, _pid, %{kind: :declare_attackers}, _rt), do: %{}

  defp answer_pure_neural_prompt(_gs, _pid, %{kind: :assign_combat_damage, options: opts}, _rt) do
    Map.get(opts, :default_assignment) || %{}
  end

  defp answer_pure_neural_prompt(_gs, _pid, %{kind: :may}, _rt), do: true
  defp answer_pure_neural_prompt(_gs, _pid, %{kind: :pay_optional_cost}, _rt), do: false

  defp answer_pure_neural_prompt(_gs, _pid, %{options: %{candidates: cands, count: cnt}}, _rt)
       when is_list(cands),
       do: Enum.take(cands, cnt)

  defp answer_pure_neural_prompt(_gs, _pid, %{options: %{hand: hand, count: cnt}}, _rt)
       when is_list(hand),
       do: Enum.take(hand, cnt)

  defp answer_pure_neural_prompt(_gs, _pid, _, _rt), do: nil

  defp pretty_short(:pass_priority, _p), do: "Pass priority"
  defp pretty_short({:play_land, oid}, _p), do: "Play land ##{oid}"
  defp pretty_short({:cast_spell, oid}, _p), do: "Cast ##{oid}"
  defp pretty_short({:cast_spell, oid, _}, _p), do: "Cast ##{oid}"
  defp pretty_short({:activate_ability, oid, _}, _p), do: "Activate ##{oid}"
  defp pretty_short(other, _p), do: inspect(other)

  # --- Engine Action Helpers ---

  defp build_engine_action(_gs, :priority, act)
       when act == :pass_priority or is_tuple(act),
       do: act

  defp build_engine_action(%{pending_prompt: %{id: pid}}, :attackers, atk_map)
       when is_map(atk_map),
       do: {:respond, pid, atk_map}

  defp build_engine_action(%{pending_prompt: %{id: pid}}, :blockers, blk_map)
       when is_map(blk_map),
       do: {:respond, pid, blk_map}

  defp build_engine_action(
         %{pending_prompt: %{id: pid, options: %{min_targets: 1, max_targets: 1}}},
         :targets,
         tgt
       ),
       do: {:respond, pid, [tgt]}

  defp build_engine_action(_, _, _), do: nil

  defp step_engine(gs, pid, action, card_store) do
    case Engine.handle_action(gs, pid, action, card_store: card_store) do
      {:ok, next_gs, _evs} -> drain_pay_mana(next_gs, card_store, 12)
      {:awaiting_input, _np, _npr, next_gs, _evs} -> drain_pay_mana(next_gs, card_store, 12)
      {:error, _} -> :error
    end
  end

  defp drain_pay_mana(%Preme.GameState{status: :finished} = gs, _store, _n), do: {:ok, gs}
  defp drain_pay_mana(%Preme.GameState{} = gs, _store, 0), do: {:ok, gs}

  defp drain_pay_mana(
         %Preme.GameState{pending_prompt: %{kind: :pay_mana, player_id: pid}} = gs,
         store,
         n
       ) do
    case PaymentPlanner.auto_pay(gs, pid, sources: :auto) do
      {:ok, ns, _} ->
        drain_pay_mana(ns, store, n - 1)

      {:awaiting_input, _, _, ns, _} ->
        drain_pay_mana(ns, store, n - 1)

      {:error, _} ->
        case PaymentPlanner.auto_pay(gs, pid, sources: :all_sources) do
          {:ok, ns, _} -> drain_pay_mana(ns, store, n - 1)
          {:awaiting_input, _, _, ns, _} -> drain_pay_mana(ns, store, n - 1)
          _ -> {:ok, gs}
        end
    end
  end

  defp drain_pay_mana(%Preme.GameState{} = gs, _store, _n), do: {:ok, gs}

  defp stack_empty?(%Preme.GameState{zones: zones}), do: Map.get(zones, :stack, []) == []

  defp normalize_determinized_zones(%Preme.GameState{zones: zones, objects: objects} = gs) do
    fixed_objects =
      Enum.reduce(zones, objects, fn
        {zone_key, oids}, acc when is_tuple(zone_key) and is_list(oids) ->
          Enum.reduce(oids, acc, fn oid, oacc ->
            case Map.fetch(oacc, oid) do
              {:ok, %{zone: z} = obj} when z != zone_key ->
                Map.put(oacc, oid, %{obj | zone: zone_key})

              _ ->
                oacc
            end
          end)

        _, acc ->
          acc
      end)

    %{gs | objects: fixed_objects}
  end

  # --- AWR + Expert Iteration Target Construction ---

  defp attach_awr_targets(pol_list, v_rt, use_search_targets?, beta) do
    s_vecs = Enum.map(pol_list, & &1.s_vec)
    v_preds = if s_vecs == [], do: [], else: AxonBot.predict_value_batch(v_rt, s_vecs)

    Enum.zip(pol_list, v_preds)
    |> Enum.map(fn {ex, v_hat} ->
      k = length(ex.rows)
      adv = ex.y - v_hat

      # Counterfactual AWR:
      # - Positive advantage (won / beat expectation): reinforce taken move with exp(beta * adv)
      # - Negative advantage (lost / underperformed): shift mass AWAY from losing move onto other legal moves
      #   (bounded convex counterfactual gradient — prevents reinforcing bad actions without REINFORCE explosion!)
      one_hot =
        for i <- 0..(k - 1) do
          if i == ex.chosen_idx, do: 0.94 + 0.06 / k, else: 0.06 / k
        end

      anti_chosen =
        if k > 1 do
          other_p = 0.94 / (k - 1) + 0.06 / k

          for i <- 0..(k - 1) do
            if i == ex.chosen_idx, do: 0.06 / k, else: other_p
          end
        else
          one_hot
        end

      {awr_probs, awr_w} =
        if adv >= 0.0 do
          {one_hot, :math.exp(beta * adv) |> max(0.75) |> min(4.0)}
        else
          {anti_chosen, (0.45 * abs(adv)) |> max(0.08) |> min(0.65)}
        end

      {probs, weight} =
        if use_search_targets? and ex.searched? do
          blended =
            Enum.zip_with(ex.target_probs, awr_probs, fn sp, ap -> 0.70 * sp + 0.30 * ap end)

          w = :math.exp(1.2 * adv) |> max(0.45) |> min(2.5)
          {blended, w}
        else
          {awr_probs, awr_w}
        end

      %{rows: ex.rows, probs: probs, weight: weight}
    end)
  end

  # --- GPU Training Loops (Nx.BinaryBackend packed -> zero VRAM OOM) ---

  defp train_rl_value(train_vs, val_vs, epochs, batch_size, init_vm, lr) do
    n = length(train_vs)
    nv = length(val_vs)
    dim = Features.state_dim()

    x_tr_raw = pack_2d_f32_host(Enum.map(train_vs, &elem(&1, 0)), n, dim)
    y_tr = pack_2d_f32_host(Enum.map(train_vs, &[elem(&1, 1)]), n, 1)
    x_va_raw = pack_2d_f32_host(Enum.map(val_vs, &elem(&1, 0)), nv, dim)
    y_va = Enum.map(val_vs, &elem(&1, 1))

    scaler = if init_vm, do: init_vm.scaler, else: fit_scaler_host(x_tr_raw)
    x_tr = apply_scaler_host(x_tr_raw, scaler)
    x_va = apply_scaler_host(x_va_raw, scaler)

    model = AxonBot.build_value_model(dim)
    {init_fn, pred_fn} = Axon.build(model, compiler: EXLA)

    bs = min(batch_size, n)
    num_batches = max(div(n, bs), 1)
    lr_sched = Polaris.Schedules.cosine_decay(lr, decay_steps: epochs * num_batches, alpha: 0.1)
    {opt_init, opt_update} = Polaris.Optimizers.adamw(learning_rate: lr_sched, decay: 1.5e-2)

    init_params =
      if init_vm,
        do: init_vm.params,
        else: init_fn.(Nx.slice_along_axis(x_tr, 0, bs, axis: 0), Axon.ModelState.empty())

    opt_state = opt_init.(init_params)

    step_fn =
      EXLA.jit(fn params, ost, xb, yb ->
        yb_s = Nx.add(Nx.multiply(yb, 0.94), 0.03)

        {loss, grads} =
          Nx.Defn.value_and_grad(params, fn p ->
            logits = pred_fn.(p, xb)
            bce_with_logits(logits, yb_s)
          end)

        {updates, new_ost} = opt_update.(grads, ost, params)
        {Polaris.Updates.apply_updates(updates, params), new_ost, loss}
      end)

    eval_fn = EXLA.jit(fn params, xb -> pred_fn.(params, xb) |> Nx.squeeze(axes: [-1]) end)

    {best_params, best_metrics} =
      Enum.reduce(
        1..epochs,
        {init_params, opt_state, init_params, %{logloss: 99.0, acc: 0.0, brier: 1.0, n: nv}},
        fn _ep, {params, ost, bp, bm} ->
          batches = Enum.shuffle(0..(n - 1)) |> Enum.chunk_every(bs, bs, :discard)

          {params, ost} =
            batches
            |> Enum.with_index()
            |> Enum.reduce({params, ost}, fn {b_idxs, b}, {p, o} ->
              {p2, o2, _} =
                step_fn.(p, o, gather_host_rows(x_tr, b_idxs), gather_host_rows(y_tr, b_idxs))

              if rem(b, 25) == 24, do: :erlang.garbage_collect()
              {p2, o2}
            end)

          :erlang.garbage_collect()

          val_logits =
            0..(nv - 1)
            |> Enum.chunk_every(256)
            |> Enum.flat_map(fn idxs ->
              eval_fn.(params, gather_host_rows(x_va, idxs)) |> Nx.to_flat_list()
            end)

          m = binary_metrics(Enum.zip(Enum.map(val_logits, &sigmoid/1), y_va))
          if m.logloss < bm.logloss, do: {params, ost, params, m}, else: {params, ost, bp, bm}
        end
      )
      |> then(fn {_p, _o, bp, bm} -> {bp, bm} end)

    {best_params, scaler, best_metrics}
  end

  defp train_rl_policy(train_ps, val_ps, epochs, batch_size, init_pm, lr) do
    dim = Features.combined_dim()
    n = length(train_ps)
    nv = length(val_ps)

    scaler =
      if init_pm do
        init_pm.scaler
      else
        sample = train_ps |> Enum.take(6_000) |> Enum.flat_map(& &1.rows)
        pack_2d_f32_host(sample, length(sample), dim) |> fit_scaler_host()
      end

    {x_tr, m_tr, p_tr, w_tr} = pack_policy_host(train_ps, scaler, @max_k, dim)
    {x_va, m_va, p_va, _w_va} = pack_policy_host(val_ps, scaler, @max_k, dim)

    model = AxonBot.build_policy_model(dim, @max_k)
    {init_fn, pred_fn} = Axon.build(model, compiler: EXLA)

    bs = min(batch_size, n)
    num_batches = max(div(n, bs), 1)
    lr_sched = Polaris.Schedules.cosine_decay(lr, decay_steps: epochs * num_batches, alpha: 0.1)
    {opt_init, opt_update} = Polaris.Optimizers.adamw(learning_rate: lr_sched, decay: 1.0e-2)

    init_params =
      if init_pm do
        init_pm.params
      else
        init_fn.(
          %{
            "x" => Nx.slice_along_axis(x_tr, 0, bs, axis: 0),
            "mask" => Nx.slice_along_axis(m_tr, 0, bs, axis: 0)
          },
          Axon.ModelState.empty()
        )
      end

    opt_state = opt_init.(init_params)

    step_fn =
      EXLA.jit(fn params, ost, xb, mb, pb, wb ->
        {loss, grads} =
          Nx.Defn.value_and_grad(params, fn p ->
            logits = pred_fn.(p, %{"x" => xb, "mask" => mb})
            masked_soft_ce(logits, mb, pb, wb)
          end)

        {updates, new_ost} = opt_update.(grads, ost, params)
        {Polaris.Updates.apply_updates(updates, params), new_ost, loss}
      end)

    eval_fn =
      EXLA.jit(fn params, xb, mb, pb ->
        logits = pred_fn.(params, %{"x" => xb, "mask" => mb})
        eval_policy_sums(logits, mb, pb)
      end)

    {best_params, best_metrics} =
      Enum.reduce(
        1..epochs,
        {init_params, opt_state, init_params, %{kl: 99.0, top1: 0.0, n: nv}},
        fn _ep, {params, ost, bp, bm} ->
          batches = Enum.shuffle(0..(n - 1)) |> Enum.chunk_every(bs, bs, :discard)

          {params, ost} =
            batches
            |> Enum.with_index()
            |> Enum.reduce({params, ost}, fn {b_idxs, b}, {p, o} ->
              {p2, o2, _} =
                step_fn.(
                  p,
                  o,
                  gather_host_rows(x_tr, b_idxs),
                  gather_host_rows(m_tr, b_idxs),
                  gather_host_rows(p_tr, b_idxs),
                  gather_host_rows(w_tr, b_idxs)
                )

              if rem(b, 25) == 24, do: :erlang.garbage_collect()
              {p2, o2}
            end)

          :erlang.garbage_collect()

          {kl_s, t1_s} =
            0..(nv - 1)
            |> Enum.chunk_every(256)
            |> Enum.reduce({0.0, 0.0}, fn idxs, {ka, ta} ->
              {klt, t1t} =
                eval_fn.(
                  params,
                  gather_host_rows(x_va, idxs),
                  gather_host_rows(m_va, idxs),
                  gather_host_rows(p_va, idxs)
                )

              {ka + Nx.to_number(klt), ta + Nx.to_number(t1t)}
            end)

          m = %{kl: kl_s / max(nv, 1), top1: t1_s / max(nv, 1), n: nv}
          if m.kl < bm.kl, do: {params, ost, params, m}, else: {params, ost, bp, bm}
        end
      )
      |> then(fn {_p, _o, bp, bm} -> {bp, bm} end)

    {best_params, scaler, best_metrics}
  end

  defp train_rl_noul(train_ns, val_ns, epochs, batch_size, init_nm) do
    if train_ns == [] or val_ns == [] do
      {init_nm && init_nm.params, init_nm && init_nm.scaler, %{acc: 0.5, brier: 0.25, n: 0}}
    else
      in_dim = length(hd(train_ns).vec)
      n = length(train_ns)
      nv = length(val_ns)

      x_tr_raw = pack_2d_f32_host(Enum.map(train_ns, & &1.vec), n, in_dim)
      y_tr = pack_2d_f32_host(Enum.map(train_ns, &[&1.prob]), n, 1)
      x_va_raw = pack_2d_f32_host(Enum.map(val_ns, & &1.vec), nv, in_dim)
      y_va = Enum.map(val_ns, &if(&1.prob >= 0.5, do: 1.0, else: 0.0))

      scaler = if init_nm, do: init_nm.scaler, else: fit_scaler_host(x_tr_raw)
      x_tr = apply_scaler_host(x_tr_raw, scaler)
      x_va = apply_scaler_host(x_va_raw, scaler)

      model = AxonBot.build_noul_model(in_dim)
      {init_fn, pred_fn} = Axon.build(model, compiler: EXLA)
      {opt_init, opt_update} = Polaris.Optimizers.adamw(learning_rate: 1.5e-3, decay: 5.0e-3)
      bs = min(batch_size, n)

      init_params =
        if init_nm,
          do: init_nm.params,
          else: init_fn.(Nx.slice_along_axis(x_tr, 0, bs, axis: 0), Axon.ModelState.empty())

      opt_state = opt_init.(init_params)

      step_fn =
        EXLA.jit(fn params, ost, xb, yb ->
          {loss, grads} =
            Nx.Defn.value_and_grad(params, fn p ->
              bce_with_logits(pred_fn.(p, xb), yb)
            end)

          {updates, new_ost} = opt_update.(grads, ost, params)
          {Polaris.Updates.apply_updates(updates, params), new_ost, loss}
        end)

      {best_params, best_metrics} =
        Enum.reduce(1..epochs, {init_params, opt_state, init_params, %{logloss: 99.0}}, fn _ep,
                                                                                           {p, o,
                                                                                            bp,
                                                                                            bm} ->
          batches = Enum.shuffle(0..(n - 1)) |> Enum.chunk_every(bs, bs, :discard)

          {p, o} =
            Enum.reduce(batches, {p, o}, fn b_idxs, {pp, oo} ->
              {p2, o2, _} =
                step_fn.(pp, oo, gather_host_rows(x_tr, b_idxs), gather_host_rows(y_tr, b_idxs))

              {p2, o2}
            end)

          vl = pred_fn.(p, x_va) |> Nx.squeeze(axes: [-1]) |> Nx.to_flat_list()
          m = binary_metrics(Enum.zip(Enum.map(vl, &sigmoid/1), y_va))
          if m.logloss < bm.logloss, do: {p, o, p, m}, else: {p, o, bp, bm}
        end)
        |> then(fn {_p, _o, bp, bm} -> {bp, bm} end)

      {best_params, scaler, best_metrics}
    end
  end

  # --- Defn Kernels & Binary Helpers ---

  defnp bce_with_logits(logits, targets) do
    pos = Nx.max(logits, 0.0)
    Nx.mean(pos - logits * targets + Nx.log1p(Nx.exp(-Nx.abs(logits))))
  end

  defnp masked_soft_ce(logits, mask, target_probs, weights) do
    masked_logits = Nx.select(mask > 0.5, logits, -1.0e9)
    max_l = Nx.reduce_max(masked_logits, axes: [-1], keep_axes: true)
    shifted = masked_logits - max_l

    log_z =
      Nx.log(Nx.sum(Nx.select(mask > 0.5, Nx.exp(shifted), 0.0), axes: [-1], keep_axes: true))

    log_probs = shifted - log_z
    ce_per_dec = -Nx.sum(Nx.select(mask > 0.5, target_probs * log_probs, 0.0), axes: [-1])
    Nx.sum(ce_per_dec * weights) / Nx.max(Nx.sum(weights), 1.0)
  end

  defnp eval_policy_sums(logits, mask, target_probs) do
    masked_logits = Nx.select(mask > 0.5, logits, -1.0e9)
    max_l = Nx.reduce_max(masked_logits, axes: [-1], keep_axes: true)
    shifted = masked_logits - max_l

    log_z =
      Nx.log(Nx.sum(Nx.select(mask > 0.5, Nx.exp(shifted), 0.0), axes: [-1], keep_axes: true))

    log_probs = shifted - log_z
    safe_tp = Nx.max(target_probs, 1.0e-7)

    kl_terms =
      Nx.select(
        mask > 0.5 and target_probs > 1.0e-7,
        target_probs * (Nx.log(safe_tp) - log_probs),
        0.0
      )

    pred_top = Nx.argmax(masked_logits, axis: -1)
    true_top = Nx.argmax(Nx.select(mask > 0.5, target_probs, -1.0), axis: -1)
    {Nx.sum(kl_terms), Nx.sum(Nx.as_type(Nx.equal(pred_top, true_top), :f32))}
  end

  defp pack_policy_host(decs, scaler, max_k, dim) do
    n = length(decs)
    zero_row = :binary.copy(<<0.0::float-native-32>>, dim)
    means = scaler.mean
    stds = scaler.std

    {xa, ma, pa, wa} =
      Enum.reduce(decs, {[], [], [], []}, fn dec, {xa, ma, pa, wa} ->
        k = length(dec.rows)
        pad_n = max_k - k

        r_bins = Enum.map(dec.rows, &std_row_to_bin(&1, means, stds))
        pad_r = if pad_n > 0, do: :binary.copy(zero_row, pad_n), else: <<>>

        m_bin =
          :binary.copy(<<1.0::float-native-32>>, k) <>
            :binary.copy(<<0.0::float-native-32>>, pad_n)

        p_bin =
          for(pr <- dec.probs, into: <<>>, do: <<pr::float-native-32>>) <>
            :binary.copy(<<0.0::float-native-32>>, pad_n)

        w = dec.weight * 1.0
        {[[r_bins, pad_r] | xa], [m_bin | ma], [p_bin | pa], [<<w::float-native-32>> | wa]}
      end)

    {
      xa
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, max_k, dim}),
      ma
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, max_k}),
      pa
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, max_k}),
      wa
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
    }
  end

  defp pack_2d_f32_host(rows, n, cols) do
    bin = for row <- rows, v <- row, into: <<>>, do: <<v::float-native-32>>
    Nx.from_binary(bin, :f32, backend: Nx.BinaryBackend) |> Nx.reshape({n, cols})
  end

  defp fit_scaler_host(x_t) do
    # Compute mean/std cleanly on BinaryBackend (or small transfer)
    x_exla = Nx.backend_transfer(x_t)
    mean = Nx.mean(x_exla, axes: [0])
    var = Nx.variance(x_exla, axes: [0])
    std = Nx.sqrt(Nx.add(var, 1.0e-6))
    std_safe = Nx.select(Nx.less(std, 1.0e-3), 1.0, std)
    %{mean: Nx.to_flat_list(mean), std: Nx.to_flat_list(std_safe)}
  end

  defp apply_scaler_host(x_t, %{mean: m, std: s}) do
    {n, cols} = Nx.shape(x_t)
    mt = Nx.tensor(m, type: :f32, backend: Nx.BinaryBackend) |> Nx.reshape({1, cols})
    st = Nx.tensor(s, type: :f32, backend: Nx.BinaryBackend) |> Nx.reshape({1, cols})
    Nx.divide(Nx.subtract(x_t, mt), st) |> Nx.reshape({n, cols})
  end

  defp identity_scaler(dim) do
    %{mean: List.duplicate(0.0, dim), std: List.duplicate(1.0, dim)}
  end

  defp std_row_to_bin(row, means, stds) do
    std_row_bin_loop(row, means, stds, <<>>)
  end

  defp std_row_bin_loop([], [], [], acc), do: acc

  defp std_row_bin_loop([v | vr], [m | mr], [s | sr], acc) do
    sv = (v - m) / s
    std_row_bin_loop(vr, mr, sr, <<acc::binary, sv::float-native-32>>)
  end

  defp gather_host_rows(tensor, idx_list) do
    bin = Nx.to_binary(tensor)
    type = Nx.type(tensor)
    elem_bytes = div(elem(type, 1), 8)
    tail_dims = tensor |> Nx.shape() |> Tuple.to_list() |> tl()
    row_elems = Enum.reduce(tail_dims, 1, &(&1 * &2))
    row_bytes = row_elems * elem_bytes

    out_bin =
      for i <- idx_list, into: <<>> do
        :binary.part(bin, i * row_bytes, row_bytes)
      end

    Nx.from_binary(out_bin, type, backend: Nx.BinaryBackend)
    |> Nx.reshape(List.to_tuple([length(idx_list) | tail_dims]))
  end

  defp add_gumbel_noise(prob_map, temp) do
    logits =
      Map.new(prob_map, fn {k, p} ->
        u = max(:rand.uniform(), 1.0e-7) |> min(1.0 - 1.0e-7)
        g = -:math.log(-:math.log(u))
        {k, :math.log(max(p, 1.0e-5)) + temp * g}
      end)

    softmax_map(logits)
  end

  defp softmax_map(logits) do
    max_l = logits |> Map.values() |> Enum.max()
    exps = Map.new(logits, fn {k, l} -> {k, :math.exp(max(l - max_l, -30.0))} end)
    sum_e = exps |> Map.values() |> Enum.sum()
    Map.new(exps, fn {k, e} -> {k, e / max(sum_e, 1.0e-12)} end)
  end

  defp binary_metrics(pairs) do
    n = max(length(pairs), 1)

    {c, bs, ll} =
      Enum.reduce(pairs, {0, 0.0, 0.0}, fn {p, y}, {ca, ba, la} ->
        pc = p |> max(1.0e-6) |> min(1.0 - 1.0e-6)
        pred = if pc >= 0.5, do: 1.0, else: 0.0
        ca2 = if pred == y, do: ca + 1, else: ca
        ba2 = ba + (pc - y) * (pc - y)
        la2 = la - (y * :math.log(pc) + (1.0 - y) * :math.log(1.0 - pc))
        {ca2, ba2, la2}
      end)

    %{acc: c / n, brier: bs / n, logloss: ll / n, n: n}
  end

  defp sigmoid(x) when x >= 0, do: 1.0 / (1.0 + :math.exp(-x))

  defp sigmoid(x) do
    ex = :math.exp(x)
    ex / (1.0 + ex)
  end
end

defmodule PremeMl.NativeNN.ExpertIteration do
  @moduledoc """
  League Self-Play + Value-Bootstrapped Expert Iteration trainer for
  `PremeMl.NativeNN`.

  Each generation:
    1. Plays mirror-paired self-play games across the deck suite against a
       **League Pool** (`current_gen`, `past_checkpoints`, and optional `heuristic`)
       with `Native.Record(..., on_cancel: :drop_cancelled)` so complex mana/ability
       games are preserved cleanly.
    2. Masks `value_weight: 0.0` on `Heuristic`-opponent games so `V_θ(s)` is
       never biased by playing weak opponents.
    3. Runs `PremeMl.NativeNN.Search.label_recording/5` on contested positions
       from self-play games to produce low-variance Value-Bootstrapped targets
       `(π_search, V_search)` plus opponent-perspective extra Value rows.
    4. Applies Advantage-Weighted Regression (`w = clip(exp(β * (z - V_g(s))), 0.25, 4.0)`)
       strictly to non-searched self-play Policy loss (never to Value loss!).
    5. Updates `(π_{g+1}, V_{g+1})` jointly on a rolling replay buffer (with
       optional clean teacher anchor rows to prevent drift) and evaluates against
       the previous generation and `Heuristic` on disjoint mirror-paired seeds.
  """

  alias PremeMl.Native
  alias PremeMl.NativeNN.{Match, Runtime, Search, Trainer}

  @doc """
  Runs `generations` rounds of League Self-Play + Value-Bootstrapped Expert Iteration.

  Options:
    * `:init_bundle` — starting `NativeNN` bundle (required, or initializes fresh if omitted)
    * `:generations` — number of ExIt generations (default `2`)
    * `:games_per_matchup` — self-play games per matchup per generation (default `2`)
    * `:search_positions` — max contested positions relabeled per game via `Search` (default `8`)
    * `:search_worlds` — determinized worlds per search decision (default `4`)
    * `:search_horizon` — rollout horizon steps (default `6`)
    * `:awr_beta` — advantage temperature for non-searched self-play Policy weights (default `1.5`)
    * `:explore_eps` — early-turn Gumbel exploration noise during self-play (default `0.25`)
    * `:anchor_rows` — optional clean teacher rows mixed into each generation's training set
    * `:val_rows` — optional held-out validation rows for epoch selection & logging
    * `:eval_pairs` — mirror-paired eval deals per matchup vs prev gen & Heuristic (default `1`, `0` to skip)
    * `:train_base_seed` — disjoint seed base for self-play (default `82_000_000`)
    * `:eval_base_seed` — disjoint seed base for evaluation gates (default `88_000_000`)
    * `:max_buffer_gens` — rolling buffer window in generations (default `3`)
    * `:epochs` / `:batch_size` / `:lr` / `:entropy_coef` — passed to `Trainer.train/3`
    * `:max_concurrency` — parallel game workers (default `6`)
    * `:log_fn` — callback receiving per-generation report map
  """
  def run(store, matchups, opts \\ []) when is_list(matchups) and matchups != [] do
    bundle0 = Keyword.get_lazy(opts, :init_bundle, fn -> Trainer.init_bundle(opts) end)
    generations = Keyword.get(opts, :generations, 2)
    games_per_m = Keyword.get(opts, :games_per_matchup, 2)
    search_pos = Keyword.get(opts, :search_positions, 8)
    search_worlds = Keyword.get(opts, :search_worlds, 4)
    search_horizon = Keyword.get(opts, :search_horizon, 6)
    awr_beta = Keyword.get(opts, :awr_beta, 1.5)
    explore_eps = Keyword.get(opts, :explore_eps, 0.25)
    anchor_rows = Keyword.get(opts, :anchor_rows, [])
    val_rows = Keyword.get(opts, :val_rows, [])
    eval_pairs = Keyword.get(opts, :eval_pairs, 1)
    train_seed_base = Keyword.get(opts, :train_base_seed, 82_000_000)
    eval_seed_base = Keyword.get(opts, :eval_base_seed, 88_000_000)
    max_buf = Keyword.get(opts, :max_buffer_gens, 3)
    concurrency = Keyword.get(opts, :max_concurrency, 6)
    log_fn = Keyword.get(opts, :log_fn, fn _ -> :ok end)

    compiler = Keyword.get(opts, :compiler, EXLA)
    epochs = Keyword.get(opts, :epochs, 4)
    batch_size = Keyword.get(opts, :batch_size, 64)
    lr = Keyword.get(opts, :lr, 3.0e-4)
    weight_decay = Keyword.get(opts, :weight_decay, 5.0e-4)
    value_loss_coef = Keyword.get(opts, :value_loss_coef, 0.25)
    entropy_coef = Keyword.get(opts, :entropy_coef, 0.01)

    init_state = %{
      current: bundle0,
      league: [bundle0],
      buffer_rows: [],
      buffer_extra_v: [],
      reports: []
    }

    final =
      Enum.reduce(1..generations, init_state, fn gen, st ->
        rt_cur = Runtime.compile(st.current, compiler: compiler)
        # Reuse rt_cur as hd(league_rts) instead of compiling st.current twice!
        past_rts = Enum.map(tl(st.league), &Runtime.compile(&1, compiler: compiler))
        league_rts = [rt_cur | past_rts]

        # 1. Generate league self-play recordings + value-bootstrapped search labels
        {gen_rows, gen_extra_v, sp_stats} =
          generate_generation_data(
            store,
            matchups,
            rt_cur,
            league_rts,
            gen: gen,
            games_per_matchup: games_per_m,
            base_seed: train_seed_base + gen * 100_000,
            search_positions: search_pos,
            search_worlds: search_worlds,
            search_horizon: search_horizon,
            awr_beta: awr_beta,
            explore_eps: explore_eps,
            max_concurrency: concurrency
          )

        # 2. Update rolling replay buffer
        next_buf_rows = Enum.take([gen_rows | st.buffer_rows], max_buf)
        next_buf_ev = Enum.take([gen_extra_v | st.buffer_extra_v], max_buf)
        train_rows = List.flatten(next_buf_rows) ++ anchor_rows
        extra_v = List.flatten(next_buf_ev)

        # 3. Joint Policy + Value update
        next_bundle =
          if train_rows != [] do
            Trainer.train(train_rows, val_rows,
              init_bundle: st.current,
              extra_value_rows: extra_v,
              epochs: epochs,
              batch_size: batch_size,
              lr: lr,
              weight_decay: weight_decay,
              value_loss_coef: value_loss_coef,
              entropy_coef: entropy_coef,
              compiler: compiler,
              seed: 1000 + gen * 37
            )
          else
            st.current
          end

        # 4. Disjoint evaluation gate vs previous gen & Heuristic
        eval_report =
          if eval_pairs > 0 do
            rt_next = Runtime.compile(next_bundle, compiler: compiler)
            seed_g = eval_seed_base + gen * 50_000

            vs_prev =
              Match.mirror_arena(
                store,
                matchups,
                Runtime.seat(rt_next),
                Runtime.seat(rt_cur),
                pairs: eval_pairs,
                base_seed: seed_g,
                max_concurrency: concurrency
              )

            vs_heur =
              Match.mirror_arena(
                store,
                matchups,
                Runtime.seat(rt_next),
                Native.seat(:teacher),
                pairs: eval_pairs,
                base_seed: seed_g + 25_000,
                max_concurrency: concurrency
              )

            %{
              vs_prev_pct: vs_prev.score_pct,
              vs_prev_wld: {vs_prev.wins, vs_prev.losses, vs_prev.draws},
              vs_prev_p: vs_prev.exact_p,
              vs_heur_pct: vs_heur.score_pct,
              vs_heur_wld: {vs_heur.wins, vs_heur.losses, vs_heur.draws}
            }
          else
            %{}
          end

        report = %{
          generation: gen,
          self_play: sp_stats,
          train_rows: length(train_rows),
          extra_value_rows: length(extra_v),
          val_metrics: Map.get(next_bundle.metrics, :final_val, %{}),
          eval: eval_report
        }

        log_fn.(report)

        %{
          current: next_bundle,
          league: Enum.take([next_bundle | st.league], 4),
          buffer_rows: next_buf_rows,
          buffer_extra_v: next_buf_ev,
          reports: st.reports ++ [report]
        }
      end)

    %{bundle: final.current, league: final.league, reports: final.reports}
  end

  defp generate_generation_data(store, matchups, rt_cur, league_rts, opts) do
    gen = Keyword.fetch!(opts, :gen)
    games_per_m = Keyword.fetch!(opts, :games_per_matchup)
    base_seed = Keyword.fetch!(opts, :base_seed)
    search_pos = Keyword.fetch!(opts, :search_positions)
    search_worlds = Keyword.fetch!(opts, :search_worlds)
    search_horizon = Keyword.fetch!(opts, :search_horizon)
    awr_beta = Keyword.fetch!(opts, :awr_beta)
    explore_eps = Keyword.fetch!(opts, :explore_eps)
    concurrency = Keyword.fetch!(opts, :max_concurrency)

    jobs =
      for {{id, ds}, m_idx} <- Enum.with_index(matchups),
          g_idx <- 1..games_per_m do
        seed = base_seed + m_idx * 1000 + g_idx
        opp_kind = choose_league_opponent(gen, m_idx, g_idx, length(league_rts))
        cur_seat = if rem(gen + m_idx + g_idx, 2) == 0, do: :a, else: :b
        {id, ds, seed, opp_kind, cur_seat}
      end

    per_game =
      jobs
      |> Task.async_stream(
        fn {_id, ds, seed, opp_kind, cur_seat} ->
          run_self_play_game(
            store,
            ds,
            seed,
            opp_kind,
            cur_seat,
            rt_cur,
            league_rts,
            search_pos,
            search_worlds,
            search_horizon,
            awr_beta,
            explore_eps
          )
        end,
        max_concurrency: concurrency,
        timeout: 240_000,
        on_timeout: :kill_task
      )
      |> Enum.reduce(
        %{
          rows: [],
          extra_v: [],
          games_ok: 0,
          games_incomplete: 0,
          games_total: length(jobs),
          relabeled: 0,
          changed_top: 0
        },
        fn
          {:ok, {:ok, rows, extra_v, stats}}, acc ->
            %{
              acc
              | rows: rows ++ acc.rows,
                extra_v: extra_v ++ acc.extra_v,
                games_ok: acc.games_ok + 1,
                relabeled: acc.relabeled + stats.relabeled,
                changed_top: acc.changed_top + stats.changed_top
            }

          _, acc ->
            %{acc | games_incomplete: acc.games_incomplete + 1}
        end
      )

    stats = %{
      games_ok: per_game.games_ok,
      games_incomplete: per_game.games_incomplete,
      games_total: per_game.games_total,
      rows_collected: length(per_game.rows),
      search_relabeled: per_game.relabeled,
      search_changed_top: per_game.changed_top
    }

    {per_game.rows, per_game.extra_v, stats}
  end

  defp run_self_play_game(
         store,
         ds,
         seed,
         opp_kind,
         cur_seat,
         rt_cur,
         league_rts,
         search_pos,
         search_worlds,
         search_horizon,
         awr_beta,
         explore_eps
       ) do
    scorer_cur =
      Runtime.scorer(rt_cur, dirichlet_eps: explore_eps, explore_max_turn: 10, rng_key: seed)

    {scorer_opp, is_heuristic_opp?, keep_both_seats?} =
      case opp_kind do
        :self ->
          {Runtime.scorer(rt_cur,
             dirichlet_eps: explore_eps,
             explore_max_turn: 10,
             rng_key: seed + 1
           ), false, true}

        {:past, idx} ->
          past_rt = Enum.at(league_rts, idx, rt_cur)

          {Runtime.scorer(past_rt,
             dirichlet_eps: explore_eps * 0.5,
             explore_max_turn: 8,
             rng_key: seed + 2
           ), false, false}

        :heuristic ->
          {:teacher, true, false}
      end

    seats =
      if cur_seat == :a,
        do: %{a: scorer_cur, b: scorer_opp},
        else: %{a: scorer_opp, b: scorer_cur}

    viewer_filter = if keep_both_seats?, do: :all, else: cur_seat

    case Native.record(store, ds, seats,
           seed: seed,
           max_turns: 60,
           max_steps: 1500,
           check_invariants?: false,
           on_cancel: :drop_cancelled
         ) do
      {:ok, rec} ->
        {labeled, extra_v, s_stats} =
          if search_pos > 0 do
            Search.label_recording(rt_cur, store, ds, rec,
              positions: search_pos,
              worlds: search_worlds,
              horizon: search_horizon,
              viewer: viewer_filter,
              seed: seed + 77_777
            )
          else
            {rec.rows, [], %{sampled: 0, relabeled: 0, changed_top: 0, worlds: 0}}
          end

        # Keep both seats only for true self-play; for :past or :heuristic games, keep
        # ONLY rt_cur's seat (so we never imitate older checkpoints or Heuristic!).
        # Zero Value weight on :heuristic games so V_θ is never biased by weak opponents.
        kept_rows =
          if keep_both_seats?,
            do: labeled,
            else: Enum.filter(labeled, &(&1.request.state.viewer == cur_seat))

        # Batch-compute V_g(s) by exact integer row index and exact prompt kind!
        indexed_rows = Enum.with_index(kept_rows)

        non_searched_indexed =
          Enum.filter(indexed_rows, fn {r, _i} -> not Map.get(r, :searched?, false) end)

        v_by_idx =
          non_searched_indexed
          |> Enum.group_by(fn {r, _i} -> r.request.kind end)
          |> Enum.reduce(%{}, fn {kind, group}, acc ->
            states = Enum.map(group, fn {r, _i} -> r.request.state end)
            preds = Runtime.predict_values_batch(rt_cur, states, kind: kind)

            Enum.zip(group, preds)
            |> Enum.reduce(acc, fn {{_r, idx}, vp}, m -> Map.put(m, idx, vp) end)
          end)

        weighted_rows =
          Enum.map(indexed_rows, fn {row, idx} ->
            vw = if is_heuristic_opp?, do: 0.0, else: 1.0

            pw =
              if Map.get(row, :searched?, false) do
                # Search-improved targets receive clean full weight
                1.5
              else
                z = Map.get(row, :value_target, 0.5)
                v_est = Map.get(v_by_idx, idx, 0.5)
                adv = z - v_est
                clamp(:math.exp(awr_beta * adv), 0.25, 4.0)
              end

            row
            |> Map.put(:policy_weight, pw)
            |> Map.put(:value_weight, vw)
          end)

        kept_extra_v = if is_heuristic_opp?, do: [], else: extra_v
        {:ok, weighted_rows, kept_extra_v, s_stats}

      {:error, _} ->
        :skip
    end
  end

  # League composition: ~50% current self-play, ~35% past checkpoints, ~15% Heuristic
  defp choose_league_opponent(gen, m_idx, g_idx, n_league) do
    bucket = rem(:erlang.phash2({gen, m_idx, g_idx}), 20)

    cond do
      bucket < 10 -> :self
      bucket < 17 and n_league > 1 -> {:past, 1 + rem(bucket, n_league - 1)}
      bucket < 17 -> :self
      true -> :heuristic
    end
  end

  defp clamp(v, lo, hi), do: v |> max(lo) |> min(hi)
end

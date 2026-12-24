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
       Promote only with zero failures, 90% complete pairs in each match and
       shared heuristic deals, a one-sided paired sign win over the incumbent
       (p ≤ 0.05), and at most a 5 percentage point loss on those shared deals.
  """

  alias Preme.{CardStore, Engine, Projection}
  alias Preme.Playtest.Reproducer
  alias PremeMl.Native
  alias PremeMl.Native.{Playout, Sickness, State}
  alias PremeMl.NativeNN.{BatchServer, Match, Runtime, Search, Trainer}
  alias PremeMl.RunLedger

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
    * `:anchor_rows` — checked batch directory for teacher rows mixed into each generation's training set
    * `:val_rows` — checked batch directory for held-out validation rows for epoch selection & logging
    * `:eval_pairs_total` — pairs per comparison (default 140, minimum 5), rounded up evenly across matchups
    * `:min_completion` — minimum fraction of complete pairs (default 0.90)
    * `:promotion_alpha` — one-sided significance level (default 0.05)
    * `:max_heuristic_drop` — allowed score loss in percentage points (default 5)
    * `:train_base_seed` — disjoint seed base for self-play (default `82_000_000`)
    * `:eval_base_seed` — disjoint seed base for evaluation gates (default `88_000_000`)
    * `:max_buffer_gens` — rolling buffer window in generations (default `3`)
    * `:epochs` / `:batch_size` / `:lr` / `:entropy_coef` — passed to `Trainer.train/3`
    * `:max_concurrency` — parallel game workers (default `6`)
    * `:log_fn` — callback receiving per-generation report map
  """
  def run(store, matchups, opts \\ []) when is_list(matchups) and matchups != [] do
    run(store, matchups, opts, &play_match/5)
  end

  @doc false
  def run(store, matchups, opts, arena) do
    limits = promotion_limits(opts, length(matchups))
    bundle0 = Keyword.get_lazy(opts, :init_bundle, fn -> Trainer.init_bundle(opts) end)
    generations = Keyword.get(opts, :generations, 2)
    games_per_m = Keyword.get(opts, :games_per_matchup, 2)
    search_pos = Keyword.get(opts, :search_positions, 8)
    search_worlds = Keyword.get(opts, :search_worlds, 4)
    search_horizon = Keyword.get(opts, :search_horizon, 6)
    awr_beta = Keyword.get(opts, :awr_beta, 1.5)
    explore_eps = Keyword.get(opts, :explore_eps, 0.25)

    anchor_rows =
      case Keyword.fetch(opts, :anchor_rows) do
        :error -> []
        {:ok, path} when is_binary(path) -> PremeMl.RowCheck.load!(path, store).train_rows
        _ -> raise ArgumentError, "expected checked batch directory for anchor_rows"
      end

    val_rows =
      case Keyword.fetch(opts, :val_rows) do
        :error -> []
        {:ok, path} when is_binary(path) -> PremeMl.RowCheck.load!(path, store).val_rows
        _ -> raise ArgumentError, "expected checked batch directory for val_rows"
      end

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
    value_bundle = Keyword.get(opts, :value_bundle)
    batch_inference? = Keyword.get(opts, :batch_inference?, concurrency > 1)
    ledger_dir = Keyword.get(opts, :ledger_dir)
    eval_max_turns = Keyword.get(opts, :eval_max_turns, 45)

    init_state = %{
      current: bundle0,
      league: [bundle0],
      buffer_rows: [],
      buffer_extra_v: [],
      reports: []
    }

    final =
      Enum.reduce(1..generations, init_state, fn gen, st ->
        raw_cur = Runtime.compile(st.current, compiler: compiler, value_bundle: value_bundle)

        raw_past =
          Enum.map(
            tl(st.league),
            &Runtime.compile(&1, compiler: compiler, value_bundle: value_bundle)
          )

        {rt_cur, past_rts} =
          if batch_inference? do
            {:ok, b_cur} = BatchServer.start_runtime(raw_cur, max_batch: 32, max_wait_ms: 2)

            b_past =
              Enum.map(raw_past, fn r ->
                {:ok, br} = BatchServer.start_runtime(r, max_batch: 32, max_wait_ms: 2)
                br
              end)

            {b_cur, b_past}
          else
            {raw_cur, raw_past}
          end

        league_rts = [rt_cur | past_rts]
        gen_ledger = if ledger_dir, do: Path.join(ledger_dir, "gen_#{gen}"), else: nil

        {gen_rows, gen_extra_v, sp_stats} =
          try do
            # 1. Generate league self-play recordings + value-bootstrapped search labels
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
              max_concurrency: concurrency,
              ledger_dir: gen_ledger
            )
          after
            if batch_inference? do
              Enum.each(past_rts, &BatchServer.stop_runtime/1)
            end
          end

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
          try do
            if train_rows != [] do
              raw_next =
                Runtime.compile(next_bundle, compiler: compiler, value_bundle: value_bundle)

              rt_next =
                if batch_inference? do
                  {:ok, br} = BatchServer.start_runtime(raw_next, max_batch: 32, max_wait_ms: 2)
                  br
                else
                  raw_next
                end

              try do
                seed_g = eval_seed_base + gen * 50_000

                common = [
                  pairs: limits.per_matchup,
                  max_turns: eval_max_turns,
                  max_concurrency: concurrency
                ]

                heuristic = [base_seed: seed_g + 25_000] ++ common

                matches = %{
                  head: arena.(store, matchups, rt_next, rt_cur, [base_seed: seed_g] ++ common),
                  candidate: arena.(store, matchups, rt_next, :teacher, heuristic),
                  incumbent: arena.(store, matchups, rt_cur, :teacher, heuristic)
                }

                decide_promotion(matches, limits)
              after
                if batch_inference?, do: BatchServer.stop_runtime(rt_next)
              end
            else
              %{promoted?: false, reason: :nothing_trained, limits: limits}
            end
          after
            if batch_inference?, do: BatchServer.stop_runtime(rt_cur)
          end

        promoted? = eval_report.promoted?
        chosen_league = if promoted?, do: Enum.take([next_bundle | st.league], 4), else: st.league

        report = %{
          generation: gen,
          promoted?: promoted?,
          promotion_reason: eval_report.reason,
          refused_bundle: if(not promoted? and train_rows != [], do: next_bundle),
          self_play: sp_stats,
          train_rows: length(train_rows),
          extra_value_rows: length(extra_v),
          val_metrics: Map.get(next_bundle.metrics, :final_val, %{}),
          eval: eval_report
        }

        log_fn.(report)

        %{
          current: hd(chosen_league),
          league: chosen_league,
          buffer_rows: next_buf_rows,
          buffer_extra_v: next_buf_ev,
          reports: st.reports ++ [report]
        }
      end)

    %{bundle: final.current, league: final.league, reports: final.reports}
  end

  @doc """
  Collects high-volume `$0` self-play Value training rows (`%{state, kind, value_target, value_weight}`)
  across `matchups` using `BatchServer` + `RunLedger` + `Native.record(..., on_cancel: :drop_cancelled)`.

  Includes BOTH acting-player states AND true replayed opponent-perspective states
  (with real public `Sickness` and filtered events—zero fabricated opponent hands!)
  so standalone Value models trained via `Trainer.train_value/3` stay calibrated on
  both acting and non-acting Search leaf perspectives.
  """
  def collect_value_games(store, matchups, %Runtime{} = rt, opts \\ [])
      when is_list(matchups) and matchups != [] do
    games_per_m = Keyword.get(opts, :games_per_matchup, 6)
    base_seed = Keyword.get(opts, :base_seed, 75_000_000)
    explore_eps = Keyword.get(opts, :explore_eps, 0.25)
    explore_max_turn = Keyword.get(opts, :explore_max_turn, 10)
    opp_samples_per_game = Keyword.get(opts, :opp_samples_per_game, 8)
    subsample_per_game = Keyword.get(opts, :subsample_per_game)
    concurrency = Keyword.get(opts, :max_concurrency, 16)
    timeout_ms = Keyword.get(opts, :game_timeout_ms, 180_000)
    ledger_dir = Keyword.get(opts, :ledger_dir)
    min_turn = Keyword.get(opts, :min_turn, 1)
    store_digest = CardStore.snapshot_digest(store)
    git_rev = RunLedger.git_revision()

    jobs =
      for {{id, ds}, m_idx} <- Enum.with_index(matchups),
          g_idx <- 1..games_per_m do
        seed = base_seed + m_idx * 1000 + g_idx

        %{
          game_id: "#{id}-val-g#{g_idx}",
          matchup_id: id,
          decks: ds,
          seed: seed,
          meta: %{matchup_id: id, g_idx: g_idx, seed: seed}
        }
      end

    ledger_out =
      RunLedger.run_pool(
        jobs,
        fn %{game_id: gid, matchup_id: mid, decks: ds, seed: seed}, _attempt_id ->
          sc_a =
            Runtime.scorer(rt,
              dirichlet_eps: explore_eps,
              explore_max_turn: explore_max_turn,
              rng_key: seed
            )

          sc_b =
            Runtime.scorer(rt,
              dirichlet_eps: explore_eps,
              explore_max_turn: explore_max_turn,
              rng_key: seed + 1
            )

          case Native.record(store, ds, %{a: sc_a, b: sc_b},
                 seed: seed,
                 max_turns: 60,
                 max_steps: 1500,
                 check_invariants?: false,
                 on_cancel: :drop_cancelled
               ) do
            {:ok, %{game: %{outcome: {:win, _}} = g} = rec} ->
              maybe_save_reproducer(ledger_dir, ds, g, gid, mid, store_digest, git_rev)

              acting_rows =
                build_acting_value_rows(rec, min_turn, subsample_per_game, seed + 11_111)

              if opp_samples_per_game > 0 do
                case sample_true_opp_value_rows(
                       store,
                       ds,
                       rec,
                       opp_samples_per_game,
                       seed + 55_555,
                       min_turn
                     ) do
                  {:ok, opp_rows} -> {:ok, acting_rows ++ opp_rows}
                  {:error, reason} -> {:error, reason}
                end
              else
                {:ok, acting_rows}
              end

            {:ok, %{game: g}} ->
              maybe_save_reproducer(ledger_dir, ds, g, gid, mid, store_digest, git_rev)
              {:ok, []}

            {:error, info} ->
              if is_map(info[:game]),
                do:
                  maybe_save_reproducer(
                    ledger_dir,
                    ds,
                    info.game,
                    gid,
                    mid,
                    store_digest,
                    git_rev
                  )

              {:error, info[:reason] || :record_failed}
          end
        end,
        ledger_dir: ledger_dir,
        max_concurrency: concurrency,
        timeout_ms: timeout_ms,
        run_meta: %{
          kind: "collect_value_games",
          games_per_matchup: games_per_m,
          base_seed: base_seed,
          explore_eps: explore_eps
        }
      )

    rows = List.flatten(ledger_out.results)
    %{rows: rows, failures: ledger_out.failures, summary: ledger_out.summary}
  end

  @doc false
  def sample_true_opp_value_rows(
        store,
        decks,
        %{game: game, rows: rows, steps: steps},
        cap,
        seed,
        min_turn
      ) do
    order = Enum.sort(Map.keys(decks))

    selected_steps =
      Enum.zip(steps, rows)
      |> Enum.filter(fn {_step, r} -> (r.request.state[:turn] || 0) >= min_turn end)
      |> Enum.uniq_by(&elem(&1, 0))
      |> Enum.sort_by(fn {step, _} -> :erlang.phash2({seed, step}) end)
      |> Enum.take(cap)
      |> Map.new(fn {step, r} -> {step, r.request.state.viewer} end)

    if map_size(selected_steps) == 0 do
      {:ok, []}
    else
      spec = %{
        turn_order: order,
        decks: decks,
        seed: game.seed,
        player_names: Map.new(order, &{&1, String.upcase(Atom.to_string(&1))}),
        predefined_tokens: CardStore.predefined_tokens(store)
      }

      case Engine.new_game(spec) do
        {:error, reason} ->
          {:error, {:new_game_error, reason}}

        init_res ->
          initial =
            case init_res do
              {:awaiting_input, _, _, state, _} -> state
              {:ok, state, _} -> state
            end

          init_sick = Map.new(order, &{&1, Sickness.new()})
          init_evs = Map.new(order, &{&1, []})

          replay_res =
            game.action_log
            |> Enum.with_index()
            |> Enum.reduce_while({:ok, initial, init_sick, init_evs, []}, fn
              {{pid, action}, i}, {:ok, gs, sm, em, acc} ->
                acc2 =
                  case selected_steps[i] do
                    nil ->
                      acc

                    acting_p ->
                      [opp] = order -- [acting_p]
                      raw_v = Projection.for_player(gs, opp)
                      recent = em[opp] || []

                      enriched =
                        if Enum.all?(raw_v.battlefield, &is_boolean(&1[:summoning_sick?])) do
                          raw_v
                        else
                          elem(Sickness.update(sm[opp], raw_v, recent), 0)
                        end

                      st = State.build(enriched, recent, store)

                      vt =
                        case game.outcome do
                          {:win, ^opp} -> 1.0
                          {:win, _} -> 0.0
                        end

                      [
                        %{
                          state: st,
                          kind: :priority,
                          value_target: vt,
                          value_weight: 1.0,
                          step_subcount: 1
                        }
                        | acc
                      ]
                  end

                case Playout.replay_step(gs, pid, action, store) do
                  {:ok, next, evs} ->
                    {sm2, em2} = advance_opp_tracking(gs, next, evs, order, sm, em)
                    {:cont, {:ok, next, sm2, em2, acc2}}

                  {:error, reason} ->
                    {:halt, {:error, {:opp_replay_diverged, i, pid, action, reason}}}
                end
            end)

          case replay_res do
            {:error, reason} ->
              {:error, reason}

            {:ok, final_gs, _sm, _em, acc_rev} ->
              cond do
                final_gs.status != :finished or final_gs.outcome != game.outcome ->
                  {:error,
                   {:opp_replay_final_mismatch, {final_gs.status, final_gs.outcome},
                    {game.status, game.outcome}}}

                length(acc_rev) != map_size(selected_steps) ->
                  {:error,
                   {:opp_replay_unvisited_steps, map_size(selected_steps) - length(acc_rev)}}

                true ->
                  {:ok, Enum.reverse(acc_rev)}
              end
          end
      end
    end
  end

  defp build_acting_value_rows(rec, min_turn, nil, _seed) do
    for r <- rec.rows, (r.request.state[:turn] || 0) >= min_turn do
      %{
        state: r.request.state,
        kind: r.request.kind,
        value_target: r.value_target,
        value_weight: 1.0 / max(1, r[:step_subcount] || 1),
        step_subcount: 1
      }
    end
  end

  defp build_acting_value_rows(rec, min_turn, cap, seed) when is_integer(cap) and cap > 0 do
    # De-correlate value training: pick at most `cap` distinct steps per game,
    # preferring distinct turns first so one long game never dominates a batch.
    unique_steps =
      Enum.zip(rec.steps, rec.rows)
      |> Enum.filter(fn {_step, r} -> (r.request.state[:turn] || 0) >= min_turn end)
      |> Enum.uniq_by(&elem(&1, 0))

    selected =
      unique_steps
      |> Enum.group_by(fn {_step, r} -> r.request.state[:turn] || 0 end)
      |> Enum.flat_map(fn {_turn, pairs} ->
        pairs
        |> Enum.sort_by(fn {step, _} -> :erlang.phash2({seed, step}) end)
        |> Enum.with_index()
      end)
      |> Enum.sort_by(fn {{step, _r}, rank_in_turn} ->
        {rank_in_turn, :erlang.phash2({seed, step})}
      end)
      |> Enum.take(cap)
      |> Enum.map(fn {{_step, r}, _} ->
        %{
          state: r.request.state,
          kind: r.request.kind,
          value_target: r.value_target,
          value_weight: 1.0,
          step_subcount: 1
        }
      end)

    selected
  end

  defp advance_opp_tracking(_gs, _next, [], _order, sm, em), do: {sm, em}

  defp advance_opp_tracking(gs, next, evs, order, sm, em) do
    filter = Projection.event_filter(evs, gs, next)

    em2 =
      Enum.reduce(order, em, fn p, m ->
        Map.put(m, p, Enum.take((m[p] || []) ++ filter.(p), -12))
      end)

    {sm, em2}
  end

  defp maybe_save_reproducer(nil, _decks, _g, _gid, _mid, _digest, _rev), do: :ok

  defp maybe_save_reproducer(ledger_dir, decks, g, gid, mid, digest, rev) do
    findings = Map.get(g, :findings, [])

    if findings != [] or g.status in [:crashed, :stalled] do
      repro_dir = Path.join(ledger_dir, "repro")

      result_map =
        g
        |> Map.put_new(:findings, findings)
        |> Map.put_new(:audit_flags, [])
        |> Map.put_new(:transcript, [])
        |> Map.put_new(:action_log, [])

      Reproducer.save_bundle(repro_dir, decks, result_map, %{
        game_id: gid,
        matchup_id: mid,
        discovery_source: :game_first,
        caller_rev: rev,
        card_store_digest: digest
      })
    end

    :ok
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
    ledger_dir = Keyword.get(opts, :ledger_dir)
    store_digest = CardStore.snapshot_digest(store)
    git_rev = RunLedger.git_revision()

    jobs =
      for {{id, ds}, m_idx} <- Enum.with_index(matchups),
          g_idx <- 1..games_per_m do
        seed = base_seed + m_idx * 1000 + g_idx
        opp_kind = choose_league_opponent(gen, m_idx, g_idx, length(league_rts))
        cur_seat = if rem(gen + m_idx + g_idx, 2) == 0, do: :a, else: :b

        %{
          game_id: "gen#{gen}-#{id}-g#{g_idx}",
          matchup_id: id,
          decks: ds,
          seed: seed,
          opp_kind: opp_kind,
          cur_seat: cur_seat,
          meta: %{
            gen: gen,
            matchup_id: id,
            g_idx: g_idx,
            seed: seed,
            opp_kind: inspect(opp_kind),
            cur_seat: cur_seat
          }
        }
      end

    ledger_out =
      RunLedger.run_pool(
        jobs,
        fn %{
             game_id: gid,
             matchup_id: mid,
             decks: ds,
             seed: seed,
             opp_kind: opp_kind,
             cur_seat: cur_seat
           },
           _attempt_id ->
          case run_self_play_game(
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
                 explore_eps,
                 ledger_dir,
                 gid,
                 mid,
                 store_digest,
                 git_rev
               ) do
            {:ok, rows, extra_v, stats} -> {:ok, {rows, extra_v, stats}}
            {:error, reason} -> {:error, reason}
          end
        end,
        ledger_dir: ledger_dir,
        max_concurrency: concurrency,
        timeout_ms: 240_000,
        run_meta: %{gen: gen, games_per_matchup: games_per_m, base_seed: base_seed}
      )

    per_game =
      Enum.reduce(
        ledger_out.results,
        %{
          rows: [],
          extra_v: [],
          relabeled: 0,
          single_survivor: 0,
          changed_top: 0,
          worlds_failed: 0,
          unsearched: 0,
          rollout_errors: 0
        },
        fn {rows, extra_v, stats}, acc ->
          %{
            acc
            | rows: rows ++ acc.rows,
              extra_v: extra_v ++ acc.extra_v,
              relabeled: acc.relabeled + stats.relabeled,
              single_survivor: acc.single_survivor + Map.get(stats, :single_survivor, 0),
              changed_top: acc.changed_top + stats.changed_top,
              worlds_failed: acc.worlds_failed + Map.get(stats, :worlds_failed, 0),
              unsearched: acc.unsearched + Map.get(stats, :unsearched, 0),
              rollout_errors: acc.rollout_errors + Map.get(stats, :rollout_errors, 0)
          }
        end
      )

    stats = %{
      games_ok: length(ledger_out.results),
      games_incomplete: length(ledger_out.failures),
      games_total: length(jobs),
      rows_collected: length(per_game.rows),
      search_relabeled: per_game.relabeled,
      search_single_survivor: per_game.single_survivor,
      search_changed_top: per_game.changed_top,
      worlds_failed: per_game.worlds_failed,
      unsearched: per_game.unsearched,
      rollout_errors: per_game.rollout_errors,
      failures: ledger_out.failures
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
         explore_eps,
         ledger_dir,
         gid,
         mid,
         store_digest,
         git_rev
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
        maybe_save_reproducer(ledger_dir, ds, rec.game, gid, mid, store_digest, git_rev)

        label_res =
          if search_pos > 0 do
            Search.label_recording(rt_cur, store, ds, rec,
              positions: search_pos,
              worlds: search_worlds,
              horizon: search_horizon,
              viewer: viewer_filter,
              seed: seed + 77_777
            )
          else
            {:ok, rec.rows, [],
             %{
               sampled: 0,
               relabeled: 0,
               single_survivor: 0,
               changed_top: 0,
               worlds: 0,
               worlds_failed: 0,
               unsearched: 0,
               rollout_errors: 0
             }}
          end

        case label_res do
          {:error, reason} ->
            {:error, {:label_recording_failed, reason}}

          {:ok, labeled, extra_v, s_stats} ->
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
                    z = Map.fetch!(row, :value_target)
                    v_est = Map.fetch!(v_by_idx, idx)
                    adv = z - v_est
                    clamp(:math.exp(awr_beta * adv), 0.25, 4.0)
                  end

                row
                |> Map.put(:policy_weight, pw)
                |> Map.put(:value_weight, vw)
              end)

            kept_extra_v = if is_heuristic_opp?, do: [], else: extra_v
            {:ok, weighted_rows, kept_extra_v, s_stats}
        end

      {:error, info} ->
        if is_map(info[:game]),
          do: maybe_save_reproducer(ledger_dir, ds, info.game, gid, mid, store_digest, git_rev)

        {:error, info[:reason] || :record_failed}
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

  @doc false
  def play_match(store, matchups, left, right, opts) do
    opponent = if right == :teacher, do: Native.seat(:teacher), else: Runtime.seat(right)
    Match.mirror_arena(store, matchups, Runtime.seat(left), opponent, opts)
  end

  defp promotion_limits(opts, count) do
    if Keyword.has_key?(opts, :eval_pairs), do: raise(ArgumentError, "use eval_pairs_total")
    total = Keyword.get(opts, :eval_pairs_total, 140)
    completion = Keyword.get(opts, :min_completion, 0.90)
    alpha = Keyword.get(opts, :promotion_alpha, 0.05)
    drop = Keyword.get(opts, :max_heuristic_drop, 5)

    unless is_integer(total) and total >= 5,
      do: raise(ArgumentError, "eval_pairs_total must be an integer >= 5")

    unless is_number(completion) and completion > 0 and completion <= 1,
      do: raise(ArgumentError, "min_completion must be in (0,1]")

    unless is_number(alpha) and alpha > 0 and alpha < 1,
      do: raise(ArgumentError, "promotion_alpha must be in (0,1)")

    unless is_number(drop) and drop >= 0 and drop <= 100,
      do: raise(ArgumentError, "max_heuristic_drop must be in [0,100]")

    per = div(total + count - 1, count)

    if :math.pow(0.5, per * count) > alpha,
      do: raise(ArgumentError, "too few pairs for promotion_alpha")

    %{
      eval_pairs_total: total,
      per_matchup: per,
      scheduled: per * count,
      min_completion: completion,
      promotion_alpha: alpha,
      max_heuristic_drop: drop
    }
  end

  @doc false
  def decide_promotion(
        %{head: head, candidate: candidate, incumbent: incumbent} = matches,
        limits
      ) do
    baseline = Map.new(incumbent.pair_scores, &{{&1.id, &1.seed}, &1.points})

    shared =
      for row <- candidate.pair_scores,
          {:ok, points} <- [Map.fetch(baseline, {row.id, row.seed})],
          do: {row.points, points}

    n = length(shared)
    candidate_points = Enum.sum_by(shared, &elem(&1, 0))
    incumbent_points = Enum.sum_by(shared, &elem(&1, 1))
    pct = fn points -> if n > 0, do: points * 50 / n end
    drop = pct.(incumbent_points - candidate_points)
    p = Match.one_sided_sign_p(head.pairs_ahead, head.pairs_behind)
    completed = Map.new(matches, fn {key, match} -> {key, length(match.pair_scores)} end)

    reason =
      cond do
        Enum.any?(matches, fn {_, m} -> m.games_failed > 0 end) ->
          :failed_games

        Enum.any?(completed, fn {_, count} -> count / limits.scheduled < limits.min_completion end) ->
          :incomplete_pairs

        n / limits.scheduled < limits.min_completion ->
          :insufficient_shared_pairs

        head.pairs_ahead <= head.pairs_behind or p > limits.promotion_alpha ->
          :no_significant_win

        drop > limits.max_heuristic_drop ->
          :heuristic_regression

        true ->
          :promoted
      end

    %{
      promoted?: reason == :promoted,
      reason: reason,
      limits: limits,
      matches: Map.new(matches, fn {k, m} -> {k, Map.delete(m, :pair_scores)} end),
      completed: completed,
      shared_pairs: n,
      candidate_pct: pct.(candidate_points),
      incumbent_pct: pct.(incumbent_points),
      drop: drop,
      one_sided_p: p
    }
  end

  defp clamp(v, lo, hi), do: v |> max(lo) |> min(hi)
end

defmodule PremeMl.NativeNN.Search do
  @moduledoc """
  Value-Bootstrapped Tactical Lookahead directly on `Preme.Engine` using
  `PremeMl.Native.World` (common random numbers), `PremeMl.Native.Playout.step_horizon/5`
  with the neural policy `π_θ` on BOTH seats, and single-call batched Value
  Network leaf evaluation `V_θ(s')`.

  Supports both:
    * **Online search** (`search_decision/6` and combat-level joint
      `search_combat_plan/8`, preventing partial-plan combat errors).
    * **Offline Expert Iteration relabeling** (`label_recording/5`), replacing
      noisy 800-step `Heuristic` rollouts with low-variance value-bootstrapped
      targets `(π_search, V_search)` and emitting opponent-perspective extra
      Value rows so `V_θ` stays calibrated on non-acting leaves.
  """

  alias Preme.{CardStore, Combat, Engine, Projection}
  alias Preme.Playtest.Policy
  alias Preme.Playtest.Policy.Heuristic
  alias PremeMl.Native
  alias PremeMl.Native.{Playout, Ranker, Sickness, State, World}
  alias PremeMl.NativeNN.Runtime

  @doc """
  Returns true when a single-choice request is contested enough to benefit
  from Value-Bootstrapped lookahead.
  """
  def contested?(req, prior_probs, opts \\ []) do
    mode = Keyword.get(opts, :mode, :tactical)
    conf_skip = Keyword.get(opts, :confidence_skip, 0.92)
    kind = req.kind
    s = req.state
    n_acts = length(req.actions)

    eligible_kind? =
      case mode do
        :full ->
          kind in [
            :priority,
            :choose_targets,
            :choose_modes,
            :declare_attackers,
            :declare_blockers
          ]

        :tactical ->
          case kind do
            k when k in [:choose_targets, :choose_modes, :declare_attackers, :declare_blockers] ->
              true

            :priority ->
              stack_nonempty? = Enum.any?(s.nodes, fn {_, c} -> c[:zone] == :stack end)
              in_combat? = s[:phase] == :combat
              low_life? = Enum.any?(Map.values(s.players), &((&1[:life] || 20) <= 7))
              stack_nonempty? or in_combat? or low_life?

            _ ->
              false
          end
      end

    if eligible_kind? and n_acts >= 2 do
      max_p = Enum.max(prior_probs)
      critical? = kind in [:declare_attackers, :declare_blockers] or s[:phase] == :combat
      max_p < conf_skip or (critical? and max_p < 0.98)
    else
      false
    end
  end

  @doc """
  Runs Value-Bootstrapped lookahead over a single `Native` request (priority,
  targets, modes, or single sequential step with completion `action_builder`).

  `world_fn.(w_idx)` must return a hidden-info-safe determinized `%Preme.GameState{}`.
  `action_builder.(candidate_action)` returns the complete engine action to step.
  """
  def search_decision(rt, world_fn, req, action_builder, store, opts \\ []) do
    worlds = Keyword.get(opts, :worlds, 4)
    max_cands = Keyword.get(opts, :max_candidates, 4)
    horizon = Keyword.get(opts, :horizon, 6)
    prior_w = Keyword.get(opts, :prior_weight, 1.0)
    value_w = Keyword.get(opts, :value_weight, 0.85)
    quiescent? = Keyword.get(opts, :quiescent?, true)

    prior_logits =
      Keyword.get_lazy(opts, :prior_logits, fn -> Runtime.predict_logits(rt, req) end)

    prior_probs = Ranker.softmax(prior_logits)

    if length(req.actions) < 2 do
      unsearched_decision(rt, req, prior_probs, :single_action)
    else
      cand_indices = select_top_indices(req.actions, prior_probs, max_cands)
      viewer = req.state.viewer
      policy_seat = Runtime.seat(rt)

      # Pre-sample M worlds once (common random numbers across all candidates!).
      # Handles `{:ok, gs} | {:error, reason}` from World.sample_safe/4 cleanly;
      # counts every world failure and marks the decision unsearched if none succeed.
      {sampled_worlds, world_failures} = sample_worlds(world_fn, worlds)
      world_failure_reasons = Enum.frequencies_by(world_failures, &elem(&1, 1))

      world_meta = %{
        worlds_requested: worlds,
        worlds_sampled: length(sampled_worlds),
        worlds_failed: length(world_failures),
        world_failure_reasons: world_failure_reasons
      }

      if sampled_worlds == [] do
        unsearched_decision(
          rt,
          req,
          prior_probs,
          {:all_worlds_failed, world_failure_reasons},
          world_meta
        )
      else
        # Roll out every (world, candidate) pair to terminal or quiescent leaf
        outcomes =
          for c_idx <- cand_indices, {world, w_i} <- Enum.with_index(sampled_worlds) do
            raw_a = Enum.fetch!(req.actions, c_idx)
            eng_a = action_builder.(raw_a, world)

            res =
              Playout.step_horizon(world, viewer, eng_a, store,
                horizon: horizon,
                min_steps: 1,
                quiescent?: quiescent?,
                policies: policy_seat
              )

            {c_idx, w_i, res}
          end

        # Batch-evaluate ALL non-terminal leaves grouped by prompt kind,
        # from each leaf's acting player perspective to avoid OOD shift!
        leaf_jobs =
          outcomes
          |> Enum.with_index()
          |> Enum.flat_map(fn {{_c_idx, _w_i, res}, out_idx} ->
            case res do
              {:leaf, leaf_gs} ->
                {leaf_state, flip?, leaf_kind} = leaf_perspective_state(leaf_gs, viewer, store)
                [{out_idx, leaf_state, flip?, leaf_kind}]

              _ ->
                []
            end
          end)

        leaf_vals = eval_leaf_jobs(rt, leaf_jobs)

        # Aggregate smoothed Q_V(c) per candidate and track per-candidate rollout errors
        {by_cand, err_by_cand, rollout_err_reasons} =
          outcomes
          |> Enum.with_index()
          |> Enum.reduce({%{}, %{}, %{}}, fn {{c_idx, _w_i, res}, out_idx},
                                             {acc, c_errs, err_acc} ->
            case res do
              {:terminal, pts} ->
                {Map.update(acc, c_idx, [pts], &[pts | &1]), c_errs, err_acc}

              {:leaf, _} ->
                val = Map.fetch!(leaf_vals, out_idx)
                {Map.update(acc, c_idx, [val], &[val | &1]), c_errs, err_acc}

              {:error, reason} ->
                {acc, Map.update(c_errs, c_idx, [reason], &[reason | &1]),
                 Map.update(err_acc, reason, 1, &(&1 + 1))}
            end
          end)

        rollout_meta =
          Map.merge(world_meta, %{
            rollout_errors: Enum.sum(Map.values(rollout_err_reasons)),
            rollout_error_reasons: rollout_err_reasons
          })

        {unplayable_cands, error_cands} =
          classify_failed_candidates(cand_indices, by_cand, err_by_cand)

        cond do
          map_size(by_cand) == 0 ->
            unsearched_decision(
              rt,
              req,
              prior_probs,
              {:all_rollouts_failed, rollout_err_reasons},
              rollout_meta
            )

          error_cands != [] ->
            err_reasons = non_unplayable_reasons(error_cands, err_by_cand)

            unsearched_decision(
              rt,
              req,
              prior_probs,
              {:candidate_rollout_error, err_reasons},
              rollout_meta
            )

          map_size(by_cand) == 1 ->
            # One surviving valid candidate (all other searched candidates were unplayable:
            # :cancelled or :rejected). Zero only those unplayable candidates.
            [{only_idx, vals}] = Map.to_list(by_cand)
            q = (Enum.sum(vals) + 0.5) / (length(vals) + 1.0)
            unplayable_set = MapSet.new(unplayable_cands)

            cleaned =
              prior_probs
              |> Enum.with_index()
              |> Enum.map(fn {p0, idx} ->
                cond do
                  MapSet.member?(unplayable_set, idx) -> 0.0
                  idx == only_idx -> max(p0, 1.0e-3)
                  true -> p0
                end
              end)

            z = Enum.sum(cleaned)
            final_probs = Enum.map(cleaned, &(&1 / max(z, 1.0e-12)))

            Map.merge(
              %{
                probabilities: final_probs,
                selected: only_idx,
                value: q,
                q_values: %{only_idx => q},
                searched?: true,
                unsearched_reason: nil,
                searched_count: 1
              },
              rollout_meta
            )

          true ->
            combine_posterior(
              prior_probs,
              cand_indices,
              by_cand,
              MapSet.new(unplayable_cands),
              prior_w,
              value_w
            )
            |> Map.merge(%{searched?: true, unsearched_reason: nil})
            |> Map.merge(rollout_meta)
        end
      end
    end
  end

  @doc """
  Combat-level joint Value-Bootstrapped search for `:declare_attackers` and
  `:declare_blockers`.

  Generates `B` distinct legal complete combat plans using `rt` (greedy `π_θ`,
  hold-all, all-attack/heuristic-block, plus top-2 high-uncertainty creature
  perturbations, menace-sanitized), evaluates all `B` complete plans across `M`
  common determinized worlds in one batched `V_θ` call, and returns the winning
  complete plan map.
  """
  def search_combat_plan(rt, world_fn, view, prompt, state, mode, store, opts \\ []) do
    search_combat_plan_with_stats(rt, world_fn, view, prompt, state, mode, store, opts).plan
  end

  @doc """
  Like `search_combat_plan/8`, returning a map containing `:plan`, `:searched?`,
  `:unsearched_reason`, world sampling counts, and rollout error counts.
  """
  def search_combat_plan_with_stats(rt, world_fn, view, prompt, state, mode, store, opts \\ []) do
    worlds = Keyword.get(opts, :worlds, 4)
    max_plans = Keyword.get(opts, :max_candidates, 5)
    horizon = Keyword.get(opts, :horizon, 8)
    prior_w = Keyword.get(opts, :prior_weight, 1.0)
    value_w = Keyword.get(opts, :value_weight, 1.0)

    candidates = generate_combat_plans(rt, view, prompt, state, mode, store, max_plans)

    case candidates do
      [{only_plan, _log_p}] ->
        unsearched_combat(only_plan, :single_plan)

      plans ->
        viewer = state.viewer
        policy_seat = Runtime.seat(rt)
        {sampled_worlds, world_failures} = sample_worlds(world_fn, worlds)
        world_failure_reasons = Enum.frequencies_by(world_failures, &elem(&1, 1))

        world_meta = %{
          worlds_requested: worlds,
          worlds_sampled: length(sampled_worlds),
          worlds_failed: length(world_failures),
          world_failure_reasons: world_failure_reasons
        }

        if sampled_worlds == [] do
          unsearched_combat(
            elem(hd(plans), 0),
            {:all_worlds_failed, world_failure_reasons},
            world_meta
          )
        else
          outcomes =
            for {{plan, _lp}, p_idx} <- Enum.with_index(plans),
                {world, w_i} <- Enum.with_index(sampled_worlds) do
              res =
                Playout.step_horizon(world, viewer, {:respond, prompt.id, plan}, store,
                  horizon: horizon,
                  min_steps: 1,
                  quiescent?: true,
                  policies: policy_seat
                )

              {p_idx, w_i, res}
            end

          leaf_jobs =
            outcomes
            |> Enum.with_index()
            |> Enum.flat_map(fn {{_p_idx, _w_i, res}, out_idx} ->
              case res do
                {:leaf, leaf_gs} ->
                  {leaf_state, flip?, leaf_kind} = leaf_perspective_state(leaf_gs, viewer, store)
                  [{out_idx, leaf_state, flip?, leaf_kind}]

                _ ->
                  []
              end
            end)

          leaf_vals = eval_leaf_jobs(rt, leaf_jobs)

          {by_plan, err_by_plan, rollout_err_reasons} =
            outcomes
            |> Enum.with_index()
            |> Enum.reduce({%{}, %{}, %{}}, fn {{p_idx, _w_i, res}, out_idx},
                                               {acc, p_errs, err_acc} ->
              case res do
                {:terminal, pts} ->
                  {Map.update(acc, p_idx, [pts], &[pts | &1]), p_errs, err_acc}

                {:leaf, _} ->
                  val = Map.fetch!(leaf_vals, out_idx)
                  {Map.update(acc, p_idx, [val], &[val | &1]), p_errs, err_acc}

                {:error, reason} ->
                  {acc, Map.update(p_errs, p_idx, [reason], &[reason | &1]),
                   Map.update(err_acc, reason, 1, &(&1 + 1))}
              end
            end)

          rollout_meta =
            Map.merge(world_meta, %{
              rollout_errors: Enum.sum(Map.values(rollout_err_reasons)),
              rollout_error_reasons: rollout_err_reasons
            })

          plan_indices = Enum.to_list(0..(length(plans) - 1))

          {_unplayable_plans, error_plans} =
            classify_failed_candidates(plan_indices, by_plan, err_by_plan)

          cond do
            map_size(by_plan) == 0 ->
              unsearched_combat(
                elem(hd(plans), 0),
                {:all_rollouts_failed, rollout_err_reasons},
                rollout_meta
              )

            error_plans != [] ->
              err_reasons = non_unplayable_reasons(error_plans, err_by_plan)

              unsearched_combat(
                elem(hd(plans), 0),
                {:candidate_rollout_error, err_reasons},
                rollout_meta
              )

            map_size(by_plan) == 1 ->
              [{only_idx, _}] = Map.to_list(by_plan)

              Map.merge(
                %{
                  plan: elem(Enum.fetch!(plans, only_idx), 0),
                  searched?: true,
                  unsearched_reason: nil
                },
                rollout_meta
              )

            true ->
              q_map =
                Map.new(by_plan, fn {idx, vals} ->
                  {idx, (Enum.sum(vals) + 0.5) / (length(vals) + 1.0)}
                end)

              logits_q = Map.new(q_map, fn {idx, q} -> {idx, safe_logit(q)} end)
              mean_lq = Enum.sum(Map.values(logits_q)) / map_size(logits_q)

              {{best_plan, _lp}, _best_idx} =
                plans
                |> Enum.with_index()
                |> Enum.filter(fn {_, idx} -> Map.has_key?(q_map, idx) end)
                |> Enum.max_by(fn {{_plan, log_p}, idx} ->
                  adv = clamp(logits_q[idx] - mean_lq, -2.5, 2.5)
                  prior_w * log_p + value_w * adv
                end)

              Map.merge(
                %{
                  plan: best_plan,
                  searched?: true,
                  unsearched_reason: nil
                },
                rollout_meta
              )
          end
        end
    end
  end

  @doc """
  Offline Expert Iteration relabeling of a verified `Native.record/4` recording.

  Replays `recording` via `Playout.replay_step/4`, runs Value-Bootstrapped Search
  on sampled contested positions (completing sequential combat/target prompts with
  `rt` rather than submitting partial plans), and returns
  `{:ok, updated_rows, extra_value_rows, stats}` on clean replay or
  `{:error, reason}` if the replay diverges (rejecting the whole game with zero
  partial rows).
  """
  def label_recording(rt, store, decks, %{game: game, rows: rows, steps: steps}, opts \\ []) do
    worlds = Keyword.get(opts, :worlds, 4)
    positions = Keyword.get(opts, :positions, 10)
    seed = Keyword.get(opts, :seed, 913)
    value_blend = Keyword.get(opts, :value_blend, 0.3)
    viewer_filter = Keyword.get(opts, :viewer, :all)
    order = Keyword.get_lazy(opts, :turn_order, fn -> Enum.sort(Map.keys(decks)) end)

    if game.status != :finished do
      {:error, {:non_finished_game, game.status, game.outcome}}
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

          selected = select_contested(rows, steps, positions, seed, viewer_filter)
          init_sick = Map.new(order, &{&1, Sickness.new()})
          init_evs = Map.new(order, &{&1, []})

          replay_res =
            game.action_log
            |> Enum.with_index()
            |> Enum.reduce_while({:ok, initial, init_sick, init_evs, %{}, []}, fn
              {{pid, action}, i}, {:ok, gs, sick_map, ev_map, res_acc, ev_acc} ->
                step_check =
                  case selected[i] do
                    nil ->
                      {:ok, res_acc, ev_acc}

                    {row, row_idx} ->
                      req = row.request
                      expected = State.strip_derived_sickness(%{req.state | events: []})
                      views = Projection.for_players(gs, order)

                      actual =
                        State.build(views[pid], [], store) |> State.strip_derived_sickness()

                      if pid == req.state.viewer and actual == expected do
                        world_fn = fn w -> World.sample_safe(gs, pid, {seed, i, w}) end
                        builder = build_offline_action_builder(rt, action, req, store)
                        search_res = search_decision(rt, world_fn, req, builder, store, opts)

                        [opp] = order -- [pid]
                        opp_raw_view = views[opp]
                        opp_recent = ev_map[opp] || []

                        opp_enriched =
                          if Enum.all?(
                               opp_raw_view.battlefield,
                               &is_boolean(&1[:summoning_sick?])
                             ) do
                            opp_raw_view
                          else
                            elem(Sickness.update(sick_map[opp], opp_raw_view, opp_recent), 0)
                          end

                        opp_state = State.build(opp_enriched, opp_recent, store)
                        opp_vt = outcome_points(game.outcome, opp)

                        extra = %{state: opp_state, value_target: opp_vt, value_weight: 1.0}
                        {:ok, Map.put(res_acc, row_idx, search_res), [extra | ev_acc]}
                      else
                        {:error, {:state_mismatch, i, pid}}
                      end
                  end

                case step_check do
                  {:error, reason} ->
                    {:halt, {:error, reason}}

                  {:ok, res_acc2, ev_acc2} ->
                    case Playout.replay_step(gs, pid, action, store) do
                      {:ok, next, evs} ->
                        {next_sick, next_evs} =
                          advance_replay_tracking(gs, next, evs, order, sick_map, ev_map)

                        {:cont, {:ok, next, next_sick, next_evs, res_acc2, ev_acc2}}

                      {:error, reason} ->
                        {:halt, {:error, {:replay_step_error, i, pid, action, reason}}}
                    end
                end
            end)

          case replay_res do
            {:error, reason} ->
              {:error, reason}

            {:ok, final_gs, _sick, _evs, results, extra_val_rows} ->
              cond do
                final_gs.status != :finished or final_gs.outcome != game.outcome ->
                  {:error,
                   {:final_state_mismatch, {final_gs.status, final_gs.outcome},
                    {game.status, game.outcome}}}

                map_size(results) != map_size(selected) ->
                  {:error, {:unvisited_selected_steps, map_size(selected) - map_size(results)}}

                true ->
                  updated_rows =
                    Enum.with_index(rows, fn row, idx ->
                      case results[idx] do
                        %{
                          searched_count: sc,
                          probabilities: probs,
                          selected: sel,
                          value: v_search
                        }
                        when sc >= 2 ->
                          base_vt = Map.fetch!(row, :value_target)
                          blended_vt = (1.0 - value_blend) * base_vt + value_blend * v_search

                          row
                          |> Map.put(:probabilities, probs)
                          |> Map.put(:selected, sel)
                          |> Map.put(:answer, Enum.fetch!(row.request.actions, sel))
                          |> Map.put(:value_target, blended_vt)
                          |> Map.put(:searched?, true)

                        %{searched?: false, unsearched_reason: reason} ->
                          row
                          |> Map.put(:searched?, false)
                          |> Map.put(:unsearched_reason, reason)

                        _ ->
                          row
                      end
                    end)

                  res_vals = Map.values(results)

                  world_failure_reasons =
                    Enum.reduce(res_vals, %{}, fn r, acc ->
                      Map.merge(acc, Map.get(r, :world_failure_reasons, %{}), fn _, a, b ->
                        a + b
                      end)
                    end)

                  unsearched_reasons =
                    Enum.reduce(res_vals, %{}, fn r, acc ->
                      case Map.get(r, :unsearched_reason) do
                        nil -> acc
                        reason -> Map.update(acc, reason, 1, &(&1 + 1))
                      end
                    end)

                  rollout_error_reasons =
                    Enum.reduce(res_vals, %{}, fn r, acc ->
                      Map.merge(acc, Map.get(r, :rollout_error_reasons, %{}), fn _, a, b ->
                        a + b
                      end)
                    end)

                  stats = %{
                    sampled: map_size(selected),
                    relabeled: Enum.count(res_vals, &(&1.searched_count >= 2)),
                    single_survivor:
                      Enum.count(
                        res_vals,
                        &(Map.get(&1, :searched?, false) and &1.searched_count == 1)
                      ),
                    changed_top:
                      Enum.count(results, fn {idx, r} ->
                        r.searched_count >= 2 and r.selected != Enum.at(rows, idx).selected
                      end),
                    worlds: worlds,
                    worlds_failed: Enum.sum_by(res_vals, &Map.get(&1, :worlds_failed, 0)),
                    world_failure_reasons: world_failure_reasons,
                    unsearched: Enum.count(res_vals, &(not Map.get(&1, :searched?, false))),
                    unsearched_reasons: unsearched_reasons,
                    rollout_errors: Enum.sum_by(res_vals, &Map.get(&1, :rollout_errors, 0)),
                    rollout_error_reasons: rollout_error_reasons
                  }

                  {:ok, updated_rows, Enum.reverse(extra_val_rows), stats}
              end
          end
      end
    end
  end

  # --- Private Helpers ---

  defp advance_replay_tracking(_gs, _next, [], _order, sick_map, ev_map), do: {sick_map, ev_map}

  defp advance_replay_tracking(gs, next, evs, order, sick_map, ev_map) do
    filter = Projection.event_filter(evs, gs, next)

    next_evs =
      Enum.reduce(order, ev_map, fn p, em ->
        Map.put(em, p, Enum.take((em[p] || []) ++ filter.(p), -12))
      end)

    # PREME Projection.Facts populates live `:summoning_sick?` directly in
    # `Projection.for_players/2`, so no per-transition Sickness tracking is needed.
    {sick_map, next_evs}
  end

  defp select_contested(rows, steps, max_pos, seed, viewer_filter) do
    Enum.zip(steps, rows)
    |> Enum.with_index()
    |> Enum.filter(fn {{_step, row}, _i} ->
      kind = row.request.kind
      prompt = row.request.state[:prompt] || %{}

      viewer_ok? =
        viewer_filter == :all or row.request.state.viewer == viewer_filter

      single_step_ok? =
        case kind do
          :choose_targets ->
            (prompt[:min_targets] || 1) <= 1 and (prompt[:max_targets] || 1) <= 1 and
              not is_list(row.request.assigned)

          :choose_modes ->
            (prompt[:min] || 1) <= 1 and (prompt[:max] || 1) <= 1 and
              not is_list(row.request.assigned)

          _ ->
            true
        end

      viewer_ok? and single_step_ok? and length(row.request.actions) >= 2 and
        kind in [:priority, :choose_targets, :choose_modes, :declare_attackers, :declare_blockers] and
        (row.request.state[:turn] || 1) >= 2
    end)
    |> Enum.sort_by(fn {_, i} -> :erlang.phash2({seed, i}) end)
    |> Enum.uniq_by(fn {{step, _}, _} -> step end)
    |> Enum.take(max_pos)
    |> Map.new(fn {{step, row}, i} -> {step, {row, i}} end)
  end

  defp build_offline_action_builder(_rt, _orig, %{kind: :priority}, _store), do: fn a, _w -> a end

  defp build_offline_action_builder(_rt, {:respond, id, _}, %{kind: :choose_modes}, _store) do
    fn a, _w -> {:respond, id, List.wrap(a)} end
  end

  defp build_offline_action_builder(
         _rt,
         {:respond, id, _},
         %{kind: :choose_targets, assigned: assigned},
         _store
       ) do
    fn a, _w ->
      ans =
        cond do
          is_list(a) -> a
          is_nil(a) -> List.wrap(assigned)
          true -> List.wrap(assigned) ++ [a]
        end

      {:respond, id, ans}
    end
  end

  # Sequential combat completion: fix assigned_{<i}, apply candidate `a` for `src`,
  # and complete remaining creatures via fast single-pass `rt` (menace-sanitized!).
  defp build_offline_action_builder(
         rt,
         {:respond, id, _orig_plan},
         %{kind: kind, source: src, assigned: assigned, state: state},
         store
       )
       when kind in [:declare_attackers, :declare_blockers] do
    mode = if kind == :declare_attackers, do: :attack, else: :block

    fn a, world ->
      base_plan = if is_nil(a), do: Map.delete(assigned, src), else: Map.put(assigned, src, a)
      spec = Projection.describe_prompt(world, state.viewer)

      plan =
        if is_map(spec) and spec.kind == kind do
          complete_combat_from(rt, spec, state, mode, src, base_plan, store)
        else
          base_plan
        end

      final_plan =
        case extract_combat_offer(spec) do
          %{} = offer -> Combat.repair_partial_plan(offer, plan) || plan
          nil -> if mode == :block, do: Native.sanitize_menace(plan, state), else: plan
        end

      {:respond, id, final_plan}
    end
  end

  defp build_offline_action_builder(_rt, {:respond, id, _}, _req, _store),
    do: fn a, _w -> {:respond, id, a} end

  defp complete_combat_from(rt, prompt, state, mode, after_src, init_plan, _store) do
    offer = extract_combat_offer(prompt)
    opts = prompt.options
    cands = if offer, do: offer.candidates, else: opts.candidates || []
    {before_and_src, remaining} = split_after_source(cands, after_src)
    defender_lands = defender_lands(state)

    init_offer_partial =
      if offer do
        Map.new(before_and_src, fn cid -> {cid, Map.get(init_plan, cid, :skip)} end)
      else
        %{}
      end

    {final_plan, _} =
      remaining
      |> Enum.with_index()
      |> Enum.reduce({init_plan, init_offer_partial}, fn {cid, idx}, {plan, offer_partial} ->
        rem_blockers =
          if is_nil(offer) and mode == :block,
            do: Enum.drop(remaining, idx + 1) |> Enum.map(&Map.fetch!(state.nodes, &1)),
            else: []

        choices =
          combat_choices(
            offer,
            offer_partial,
            mode,
            opts,
            state,
            cid,
            plan,
            rem_blockers,
            defender_lands
          )

        pick =
          case choices do
            [only] ->
              only

            _ ->
              req = %{
                state: state,
                kind: prompt.kind,
                source: cid,
                assigned: plan,
                actions: choices
              }

              logits = Runtime.predict_logits(rt, req)
              top = Enum.max(logits)
              Enum.fetch!(choices, Enum.find_index(logits, &(&1 == top)))
          end

        next_plan = if is_nil(pick), do: plan, else: Map.put(plan, cid, pick)
        next_op = Map.put(offer_partial, cid, if(is_nil(pick), do: :skip, else: pick))
        {next_plan, next_op}
      end)

    final_plan
  end

  defp generate_combat_plans(rt, view, prompt, state, mode, store, max_plans) do
    offer = extract_combat_offer(prompt)
    opts = prompt.options
    cands = if offer, do: offer.candidates, else: opts.candidates || []
    defender_lands = defender_lands(state)

    # 1. Greedy sequential π_θ plan + per-creature entropy for targeted perturbations
    {greedy_plan, _op, greedy_lp, step_info} =
      cands
      |> Enum.with_index()
      |> Enum.reduce({%{}, %{}, 0.0, []}, fn {cid, idx}, {plan, offer_partial, lp, info} ->
        rem_blockers =
          if is_nil(offer) and mode == :block,
            do: Enum.drop(cands, idx + 1) |> Enum.map(&Map.fetch!(state.nodes, &1)),
            else: []

        choices =
          combat_choices(
            offer,
            offer_partial,
            mode,
            opts,
            state,
            cid,
            plan,
            rem_blockers,
            defender_lands
          )

        if length(choices) <= 1 do
          only = hd(choices)
          next_p = if is_nil(only), do: plan, else: Map.put(plan, cid, only)
          next_op = Map.put(offer_partial, cid, if(is_nil(only), do: :skip, else: only))
          {next_p, next_op, lp, info}
        else
          req = %{state: state, kind: prompt.kind, source: cid, assigned: plan, actions: choices}
          probs = Runtime.predict_logits(rt, req) |> Ranker.softmax()
          indexed = probs |> Enum.with_index() |> Enum.sort_by(&(-elem(&1, 0)))
          [{p1, i1}, {p2, i2} | _] = indexed
          a1 = Enum.fetch!(choices, i1)
          a2 = Enum.fetch!(choices, i2)
          next_p = if is_nil(a1), do: plan, else: Map.put(plan, cid, a1)
          next_op = Map.put(offer_partial, cid, if(is_nil(a1), do: :skip, else: a1))
          gap = p1 - p2
          {next_p, next_op, lp + :math.log(max(1.0e-6, p1)), [{gap, cid, plan, a2} | info]}
        end
      end)

    greedy_clean = repair_or_sanitize_combat(offer, greedy_plan, state, mode)

    # 2. Empty / hold-all (respecting required_attackers / offer constraints)
    hold_plan =
      case mode do
        :attack -> repair_or_sanitize_combat(offer, Policy.default_attacks([], opts), state, mode)
        :block -> repair_or_sanitize_combat(offer, %{}, state, mode)
      end

    # 3. Aggressive / heuristic alternative
    alt_plan =
      case mode do
        :attack ->
          repair_or_sanitize_combat(offer, Policy.default_attacks(cands, opts), state, mode)

        :block ->
          {h_plan, _} = Heuristic.answer_prompt(view, prompt, [], %{card_store: store})

          if offer,
            do: Combat.repair_partial_plan(offer, h_plan) || %{},
            else: sanitize_block_plan(h_plan, state, defender_lands)
      end

    # 4. Top-2 most uncertain single-creature perturbations completed with π_θ
    perturbations =
      step_info
      |> Enum.sort_by(&elem(&1, 0))
      |> Enum.take(2)
      |> Enum.map(fn {_gap, cid, prefix_plan, alt_a} ->
        seeded =
          if is_nil(alt_a),
            do: Map.delete(prefix_plan, cid),
            else: Map.put(prefix_plan, cid, alt_a)

        completed = complete_combat_from(rt, prompt, state, mode, cid, seeded, store)
        repair_or_sanitize_combat(offer, completed, state, mode)
      end)

    raw_plans =
      [greedy_clean, hold_plan, alt_plan | perturbations] |> Enum.uniq() |> Enum.take(max_plans)

    # Score every distinct candidate plan with its true sequential log-prior under π_θ
    # (caching per {cid, prefix_plan} so shared prefixes are never scored twice).
    {scored_rev, _cache} =
      Enum.reduce(raw_plans, {[], %{}}, fn plan, {acc, cache} ->
        if plan == greedy_clean do
          {[{plan, greedy_lp} | acc], cache}
        else
          {lp, cache2} =
            score_combat_plan_prior(
              rt,
              offer,
              prompt,
              state,
              mode,
              cands,
              plan,
              defender_lands,
              cache
            )

          {[{plan, lp} | acc], cache2}
        end
      end)

    Enum.reverse(scored_rev)
  end

  defp score_combat_plan_prior(rt, offer, prompt, state, mode, cands, plan, defender_lands, cache) do
    opts = prompt.options

    {_prefix, _op, lp, next_cache} =
      cands
      |> Enum.with_index()
      |> Enum.reduce({%{}, %{}, 0.0, cache}, fn {cid, idx}, {prefix, op, lp_acc, c_map} ->
        rem_blockers =
          if is_nil(offer) and mode == :block,
            do: Enum.drop(cands, idx + 1) |> Enum.map(&Map.fetch!(state.nodes, &1)),
            else: []

        choices =
          combat_choices(
            offer,
            op,
            mode,
            opts,
            state,
            cid,
            prefix,
            rem_blockers,
            defender_lands
          )

        picked = Map.get(plan, cid)
        next_prefix = if is_nil(picked), do: prefix, else: Map.put(prefix, cid, picked)
        next_op = Map.put(op, cid, if(is_nil(picked), do: :skip, else: picked))

        if length(choices) <= 1 do
          {next_prefix, next_op, lp_acc, c_map}
        else
          cache_key = {cid, prefix, choices}

          {probs, c_map2} =
            case Map.fetch(c_map, cache_key) do
              {:ok, ps} ->
                {ps, c_map}

              :error ->
                req = %{
                  state: state,
                  kind: prompt.kind,
                  source: cid,
                  assigned: prefix,
                  actions: choices
                }

                ps = Runtime.predict_logits(rt, req) |> Ranker.softmax()
                {ps, Map.put(c_map, cache_key, ps)}
            end

          p_step =
            case Enum.find_index(choices, &(&1 == picked)) do
              nil -> 1.0e-4
              pos -> max(1.0e-4, Enum.fetch!(probs, pos))
            end

          {next_prefix, next_op, lp_acc + :math.log(p_step), c_map2}
        end
      end)

    # Clamp extreme total log-prior magnitudes so value advantage can still overturn
    # multi-creature heuristic/hold plans when leaf Value clearly favors them.
    {max(lp, -6.0), next_cache}
  end

  defp extract_combat_offer(%{choice_spec: {:combat_assign, %{} = offer}}), do: offer
  defp extract_combat_offer(%{combat_offer: %{} = offer}), do: offer
  defp extract_combat_offer(_), do: nil

  defp repair_or_sanitize_combat(%{} = offer, plan, _state, _mode) do
    Combat.repair_partial_plan(offer, plan) || plan
  end

  defp repair_or_sanitize_combat(nil, plan, state, :block),
    do: Native.sanitize_menace(plan, state)

  defp repair_or_sanitize_combat(nil, plan, _state, _mode), do: plan

  defp split_after_source(cands, after_src) do
    case Enum.split_while(cands, &(&1 != after_src)) do
      {before, [^after_src | remaining]} -> {before ++ [after_src], remaining}
      {all, []} -> {all, []}
    end
  end

  defp sample_worlds(world_fn, worlds) do
    {ok_rev, err_rev} =
      for w <- 1..worlds, reduce: {[], []} do
        {ok_acc, err_acc} ->
          case world_fn.(w) do
            {:ok, %Preme.GameState{} = gs} -> {[gs | ok_acc], err_acc}
            %Preme.GameState{} = gs -> {[gs | ok_acc], err_acc}
            {:error, reason} -> {ok_acc, [{w, reason} | err_acc]}
          end
      end

    {Enum.reverse(ok_rev), Enum.reverse(err_rev)}
  end

  defp sanitize_block_plan(plan, state, defender_lands) when is_map(plan) do
    filtered =
      Enum.reduce(plan, %{}, fn {bid, aids}, acc ->
        case Map.get(state.nodes, bid) do
          nil ->
            acc

          blocker ->
            legal_aids =
              Enum.filter(List.wrap(aids), fn aid ->
                case Map.get(state.nodes, aid) do
                  nil -> false
                  atk -> Native.possible_block?(blocker, atk, defender_lands)
                end
              end)

            if legal_aids == [], do: acc, else: Map.put(acc, bid, legal_aids)
        end
      end)

    Native.sanitize_menace(filtered, state)
  end

  defp combat_choices(%{} = offer, offer_partial, _mode, _opts, _state, id, _plan, _rem, _lands) do
    case Combat.legal_next_assignments(offer, offer_partial, id) do
      [] ->
        [nil]

      xs ->
        Enum.map(xs, fn
          :skip -> nil
          other -> other
        end)
    end
  end

  defp combat_choices(nil, _op, :attack, opts, _state, id, _plan, _rem, _lands) do
    targets = Policy.attack_targets(opts, id)
    if id in Map.get(opts, :required_attackers, []), do: targets, else: [nil | targets]
  end

  defp combat_choices(nil, _op, :block, opts, state, id, plan, rem_blockers, defender_lands) do
    blocker = Map.fetch!(state.nodes, id)

    targets =
      for aid <- opts.attackers,
          attacker = Map.fetch!(state.nodes, aid),
          Native.possible_block?(blocker, attacker, defender_lands),
          menace_ok?(attacker, aid, plan, rem_blockers, defender_lands),
          do: [aid]

    [nil | targets]
  end

  defp menace_ok?(attacker, aid, plan, rem_blockers, defender_lands) do
    if :menace not in (attacker[:keywords] || []) do
      true
    else
      already = Enum.count(plan, fn {_b, aids} -> aid in List.wrap(aids) end)

      already >= 1 or
        Enum.any?(rem_blockers, &Native.possible_block?(&1, attacker, defender_lands))
    end
  end

  defp defender_lands(state) do
    me = state.viewer

    for {_id, c} <- state.nodes,
        c[:zone] == :battlefield and c[:controller_id] == me and :land in (c[:types] || []),
        do: c
  end

  defp select_top_indices(actions, prior_probs, max_cands) do
    sorted =
      prior_probs
      |> Enum.with_index()
      |> Enum.sort_by(&(-elem(&1, 0)))
      |> Enum.map(&elem(&1, 1))

    top = Enum.take(sorted, max_cands)

    passive_idx =
      Enum.find(sorted, fn idx ->
        Enum.fetch!(actions, idx) in [:pass_priority, nil, [], :done, false]
      end)

    if passive_idx != nil and passive_idx not in top do
      Enum.take(top, max(1, max_cands - 1)) ++ [passive_idx]
    else
      top
    end
  end

  # Evaluate leaf from the leaf's acting player perspective & exact prompt kind
  # so V_θ is strictly in-distribution.
  defp leaf_perspective_state(leaf_gs, root_viewer, store) do
    {actor, leaf_kind} =
      cond do
        is_map(leaf_gs.pending_prompt) ->
          {leaf_gs.pending_prompt.player_id, leaf_gs.pending_prompt.kind}

        not is_nil(leaf_gs.priority_player_id) ->
          {leaf_gs.priority_player_id, :priority}

        true ->
          {leaf_gs.active_player_id || root_viewer, :priority}
      end

    view = Projection.for_player(leaf_gs, actor)
    {State.build(view, [], store), actor != root_viewer, leaf_kind}
  end

  defp eval_leaf_jobs(_rt, []), do: %{}

  defp eval_leaf_jobs(rt, leaf_jobs) do
    leaf_jobs
    |> Enum.group_by(&elem(&1, 3))
    |> Enum.reduce(%{}, fn {leaf_kind, group}, acc ->
      states = Enum.map(group, &elem(&1, 1))
      preds = Runtime.predict_values_batch(rt, states, kind: leaf_kind)

      Enum.zip(group, preds)
      |> Enum.reduce(acc, fn {{out_idx, _st, flip?, _lk}, p}, m ->
        Map.put(m, out_idx, if(flip?, do: 1.0 - p, else: p))
      end)
    end)
  end

  defp unsearched_decision(rt, req, prior_probs, reason, meta \\ %{}) do
    top_p = Enum.max(prior_probs)
    sel = Enum.find_index(prior_probs, &(&1 == top_p))

    Map.merge(
      %{
        probabilities: prior_probs,
        selected: sel,
        value: Runtime.predict_value(rt, req.state, kind: req.kind),
        q_values: %{},
        searched?: false,
        unsearched_reason: reason,
        searched_count: 0,
        worlds_requested: 0,
        worlds_sampled: 0,
        worlds_failed: 0,
        world_failure_reasons: %{},
        rollout_errors: 0,
        rollout_error_reasons: %{}
      },
      meta
    )
  end

  defp unsearched_combat(plan, reason, meta \\ %{}) do
    Map.merge(
      %{
        plan: plan,
        searched?: false,
        unsearched_reason: reason,
        worlds_requested: 0,
        worlds_sampled: 0,
        worlds_failed: 0,
        world_failure_reasons: %{},
        rollout_errors: 0,
        rollout_error_reasons: %{}
      },
      meta
    )
  end

  defp classify_failed_candidates(indices, by_cand, err_by_cand) do
    indices
    |> Enum.reject(&Map.has_key?(by_cand, &1))
    |> Enum.split_with(fn idx ->
      reasons = Map.get(err_by_cand, idx, [])
      reasons != [] and Enum.all?(reasons, &(&1 in [:cancelled, :rejected]))
    end)
  end

  defp non_unplayable_reasons(error_indices, err_by_cand) do
    error_indices
    |> Enum.flat_map(&Map.get(err_by_cand, &1, []))
    |> Enum.reject(&(&1 in [:cancelled, :rejected]))
    |> Enum.frequencies()
  end

  defp combine_posterior(prior_probs, cand_indices, by_cand, unplayable_set, prior_w, value_w) do
    evaluated = Enum.filter(cand_indices, &Map.has_key?(by_cand, &1))

    q_map =
      Map.new(evaluated, fn idx ->
        vals = by_cand[idx]
        {idx, (Enum.sum(vals) + 0.5) / (length(vals) + 1.0)}
      end)

    logits_q = Map.new(q_map, fn {idx, q} -> {idx, safe_logit(q)} end)
    mean_lq = Enum.sum(Map.values(logits_q)) / map_size(logits_q)

    # Preserve tail prior probability mass on unsearched candidates while explicitly
    # zeroing only searched candidates that were unplayable (:cancelled / :rejected).
    top_mass = Enum.sum_by(evaluated, &Enum.fetch!(prior_probs, &1))

    scores =
      Enum.map(evaluated, fn idx ->
        p0 = max(1.0e-6, Enum.fetch!(prior_probs, idx))
        adv = clamp(logits_q[idx] - mean_lq, -2.5, 2.5)
        prior_w * :math.log(p0) + value_w * adv
      end)

    top_norm = Ranker.softmax(scores)
    top_prob_map = Enum.zip(evaluated, top_norm) |> Map.new()

    final_probs =
      prior_probs
      |> Enum.with_index()
      |> Enum.map(fn {p0, idx} ->
        cond do
          MapSet.member?(unplayable_set, idx) -> 0.0
          Map.has_key?(top_prob_map, idx) -> top_prob_map[idx] * max(top_mass, 1.0e-3)
          true -> p0
        end
      end)

    # Renormalize cleanly to exact 1.0
    z = Enum.sum(final_probs)
    final_probs = Enum.map(final_probs, &(&1 / max(z, 1.0e-12)))

    top_p = Enum.max(final_probs)
    sel = Enum.find_index(final_probs, &(&1 == top_p))
    v_search = Enum.sum_by(evaluated, fn idx -> top_prob_map[idx] * q_map[idx] end)

    %{
      probabilities: final_probs,
      selected: sel,
      value: v_search,
      q_values: q_map,
      searched_count: length(evaluated)
    }
  end

  defp safe_logit(q) do
    cq = clamp(q, 0.02, 0.98)
    :math.log(cq / (1.0 - cq))
  end

  defp outcome_points({:win, pid}, pid), do: 1.0
  defp outcome_points({:win, _}, _pid), do: 0.0
  defp outcome_points(:draw, _pid), do: 0.5

  defp clamp(v, lo, hi), do: v |> max(lo) |> min(hi)
end

defmodule PremeMl.Native.Playout do
  @moduledoc """
  Engine stepping, full-game playouts, and value-bootstrapped horizon rollouts
  backed by `Preme.Playtest.Auto`, `Preme.Playtest.Session`, and
  `Preme.Engine.quiescent?/1`.

  All automatic passes, trivial prompts, mana payment (`:auto` -> `:all_sources`
  -> `:cancel`), and root cancellation/rollback tracking delegate directly to
  PREME's engine contracts.
  """
  alias Preme.{Engine, Events, PaymentPlanner, Projection, Prompt}
  alias Preme.Playtest.{Attempt, Auto, Policy, Runner, Session}
  alias Preme.Playtest.Policy.Heuristic
  alias Preme.Prompt.StackContext

  @doc """
  Executes a single engine action, rejecting if the engine returns an error or
  cancels the action.
  """
  def step(g, pid, action, store), do: do_step(g, pid, action, store, false)

  @doc """
  Executes a single logged engine action during replay, allowing committed
  `:cancel` events (e.g. from `on_cancel: :drop_cancelled` recordings) to
  advance cleanly.
  """
  def replay_step(g, pid, action, store), do: do_step(g, pid, action, store, true)

  defp do_step(g, pid, action, store, allow_cancel?) do
    result =
      case action do
        :auto_pay_mana ->
          PaymentPlanner.auto_pay(g, pid, sources: :auto)

        a when a in [:auto_pay_all_sources, :auto_pay_optional] ->
          PaymentPlanner.auto_pay(g, pid, sources: :all_sources)

        _ ->
          Engine.handle_action(g, pid, action, card_store: store)
      end

    target = if allow_cancel?, do: :replay, else: cancel_target(g, action)

    case result do
      {:ok, next, events} -> check(next, events, target)
      {:awaiting_input, _, _, next, events} -> check(next, events, target)
      {:error, _} -> {:error, :rejected}
    end
  end

  # A nested cast can emit CastSpell before the outer cancellation reverses it.
  defp cancel_target(_, {:activate_mana_ability, oid, aid}), do: {:mana_ability, oid, aid}
  defp cancel_target(g, _), do: StackContext.action_id(g.pending_prompt)

  defp check(next, events, :replay), do: {:ok, next, events}

  defp check(next, events, target) do
    if Events.cancelled?(events, target), do: {:error, :cancelled}, else: {:ok, next}
  end

  @doc """
  Simulates taking `action` as `viewer` in `world` and playing to completion
  with `opts[:policies]` (default `:heuristic` for both seats).
  Returns `{:ok, points}` (`1.0` win, `0.5` draw, `0.0` loss) or `{:error, reason}`.
  """
  def points(world, viewer, action, store, budget, opts \\ []) do
    policies = normalize_policies(world.turn_order, opts[:policies], store)

    case start_root(world, viewer, action, store, policies, budget - 1) do
      {:ok, gs, session, acc} ->
        continue_terminal(gs, viewer, session, acc)

      {:error, reason} ->
        {:error, reason}
    end
  end

  @doc """
  Value-bootstrapped short-horizon rollout from `world` after applying `action`.
  Advances via `Preme.Playtest.Auto.advance/3` + `Preme.Playtest.Session` with
  pluggable per-seat policies until one of:
    * Root action cancels (immediately or during sub-prompts/payment) -> `{:error, :cancelled}`
    * Game finishes -> `{:terminal, points}` (`1.0` / `0.5` / `0.0` for `viewer`)
    * Tactical quiescence reached (`quiescent?: true`, default) after root commit
      and at least `min_steps` transitions (`Preme.Engine.quiescent?/1`) -> `{:leaf, game_state}`
    * `horizon` engine steps elapsed (after root commit) -> `{:leaf, game_state}`
    * Unrecoverable stall -> `{:error, reason}`
  """
  def step_horizon(world, viewer, action, store, opts \\ []) do
    horizon = Keyword.get(opts, :horizon, 8)
    min_steps = Keyword.get(opts, :min_steps, 1)
    quiescent? = Keyword.get(opts, :quiescent?, true)
    policies = normalize_policies(world.turn_order, opts[:policies], store)

    case start_root(world, viewer, action, store, policies, horizon) do
      {:ok, gs, session, acc} ->
        continue_horizon(gs, viewer, session, acc, 1, min_steps, quiescent?)

      {:error, reason} ->
        {:error, reason}
    end
  end

  defp start_root(world, viewer, action, store, policies, budget) do
    {result, rec, session} =
      Session.run(Session.new(), world, viewer, action,
        card_store: store,
        source: :policy,
        decision_ref: :root
      )

    with {:ok, gs, evs} <- result,
         {:ok, _} <- check(gs, evs, cancel_target(world, action)) do
      acc =
        %{
          policies: policies,
          store: store,
          left: budget,
          steps_this_turn: 0,
          last_turn: gs.turn_number,
          root_attempt: rec.attempt_index,
          recent_events: Map.new(gs.turn_order, &{&1, []})
        }
        |> record_filtered_events(world, gs, evs)

      {:ok, gs, session, acc}
    else
      {:error, :cancelled} ->
        {:error, :cancelled}

      {:crash, ex, _} ->
        {:error, {:crashed, {:crash, inspect(ex.__struct__), Exception.message(ex)}}}

      _ ->
        {:error, :rejected}
    end
  end

  defp root_open?(%Session{frames: frames}, root_idx) do
    Enum.any?(frames, &(&1.root == root_idx))
  end

  defp root_cancelled?(attempts, root_idx) when is_list(attempts) do
    Enum.any?(attempts, fn
      %{outcome: {:cancelled, %{root_attempt: ^root_idx}}} -> true
      %{outcome: {:cancelled, %{rolled_back_attempts: rb}}} -> root_idx in rb
      _ -> false
    end)
  end

  defp continue_terminal(%{status: :finished, outcome: outcome}, viewer, _session, _acc),
    do: outcome_points(outcome, viewer)

  defp continue_terminal(_g, _viewer, _session, %{left: left}) when left <= 0,
    do: {:error, :limit}

  defp continue_terminal(g, viewer, session, acc) do
    {stop, session2} =
      Auto.advance(g, session,
        card_store: acc.store,
        max_steps: acc.left,
        smart_pass?: false
      )

    case stop do
      {:finished, next_g, _attempts, _evs} ->
        outcome_points(next_g.outcome, viewer)

      {:decision_needed, d, next_g, _attempts, evs} ->
        step_delta = max(0, session2.step - session.step)
        acc2 = advance_bookkeeping(acc, g, next_g, evs, step_delta)

        if acc2.left <= 0 do
          {:error, :limit}
        else
          case apply_policy_decision(next_g, d, session2, acc2) do
            {:ok, next2, session3, acc3, _recs} ->
              continue_terminal(next2, viewer, session3, acc3)

            {:error, reason} ->
              {:error, reason}
          end
        end

      {:stalled, :step_limit, _next_g, _attempts, _evs} ->
        {:error, :limit}

      {:stalled, reason, _next_g, _attempts, _evs} ->
        {:error, reason}

      {:crashed, reason, _next_g, _attempts, _evs} ->
        {:error, reason}
    end
  end

  defp continue_horizon(%{status: :finished, outcome: outcome}, viewer, _session, _acc, _, _, _) do
    case outcome_points(outcome, viewer) do
      {:ok, pts} -> {:terminal, pts}
      err -> err
    end
  end

  defp continue_horizon(g, _viewer, session, %{left: left} = acc, _taken, _min, _q)
       when left <= 0 do
    if root_open?(session, acc.root_attempt), do: {:error, :cancelled}, else: {:leaf, g}
  end

  defp continue_horizon(g, viewer, session, acc, taken, min_steps, quiescent?) do
    open? = root_open?(session, acc.root_attempt)

    if not open? and quiescent? and taken >= min_steps and Engine.quiescent?(g) do
      {:leaf, g}
    else
      # Advance 1 automatic step at a time while waiting for quiescence so we never
      # overshoot the exact Engine.quiescent?/1 boundary; otherwise batch up to `left`.
      auto_budget = if quiescent? and not open?, do: 1, else: acc.left

      {stop, session2} =
        Auto.advance(g, session,
          card_store: acc.store,
          max_steps: auto_budget,
          smart_pass?: false
        )

      case stop do
        {:finished, next_g, attempts, _evs} ->
          if root_cancelled?(attempts, acc.root_attempt) do
            {:error, :cancelled}
          else
            case outcome_points(next_g.outcome, viewer) do
              {:ok, pts} -> {:terminal, pts}
              err -> err
            end
          end

        {:decision_needed, d, next_g, attempts, evs} ->
          if root_cancelled?(attempts, acc.root_attempt) do
            {:error, :cancelled}
          else
            step_delta = max(0, session2.step - session.step)
            acc2 = advance_bookkeeping(acc, g, next_g, evs, step_delta)
            taken2 = taken + step_delta
            open2? = root_open?(session2, acc2.root_attempt)

            cond do
              not open2? and quiescent? and taken2 >= min_steps and Engine.quiescent?(next_g) ->
                {:leaf, next_g}

              acc2.left <= 0 ->
                if open2?, do: {:error, :cancelled}, else: {:leaf, next_g}

              true ->
                case apply_policy_decision(next_g, d, session2, acc2) do
                  {:ok, next2, session3, acc3, recs} ->
                    if root_cancelled?(recs, acc3.root_attempt) do
                      {:error, :cancelled}
                    else
                      continue_horizon(
                        next2,
                        viewer,
                        session3,
                        acc3,
                        taken2 + 1,
                        min_steps,
                        quiescent?
                      )
                    end

                  {:error, reason} ->
                    {:error, reason}
                end
            end
          end

        {:stalled, :step_limit, next_g, attempts, evs} ->
          if root_cancelled?(attempts, acc.root_attempt) do
            {:error, :cancelled}
          else
            step_delta = max(0, session2.step - session.step)
            acc2 = advance_bookkeeping(acc, g, next_g, evs, step_delta)
            taken2 = taken + step_delta
            continue_horizon(next_g, viewer, session2, acc2, taken2, min_steps, quiescent?)
          end

        {:crashed, reason, _next_g, attempts, _evs} ->
          if root_cancelled?(attempts, acc.root_attempt),
            do: {:error, :cancelled},
            else: {:error, {:crashed, reason}}

        {:stalled, reason, _next_g, attempts, _evs} ->
          if root_cancelled?(attempts, acc.root_attempt),
            do: {:error, :cancelled},
            else: {:error, {:stalled, reason}}
      end
    end
  end

  defp apply_policy_decision(g, %{kind: :priority, player_id: p} = d, session, acc) do
    view = Projection.for_player(g, p)
    recent = Map.get(acc.recent_events, p, [])
    {pmod, pctx0} = Map.fetch!(acc.policies, p)
    pctx = Map.put(pctx0, :steps_this_turn, acc.steps_this_turn)
    {action, next_pctx} = pmod.choose_action(view, d.legal_actions, recent, pctx)
    acc = put_in(acc, [:policies, p], {pmod, next_pctx})
    confirmed? = Attempt.confirmed?(action, d.legal_actions, d)

    {result, rec, session2} =
      Session.run(session, g, p, action,
        card_store: acc.store,
        source: :policy,
        confirmed_legal?: confirmed?
      )

    case result do
      {:ok, next, evs} ->
        {:ok, next, session2, advance_bookkeeping(acc, g, next, evs, 1), [rec]}

      {:error, _} ->
        if action != :pass_priority and :pass_priority in d.legal_actions do
          {fb_res, fb_rec, session3} =
            Session.run(session2, g, p, :pass_priority,
              card_store: acc.store,
              source: :fallback,
              confirmed_legal?: true
            )

          case fb_res do
            {:ok, next, evs} ->
              {:ok, next, session3, advance_bookkeeping(acc, g, next, evs, 1), [rec, fb_rec]}

            _ ->
              {:error, :rejected}
          end
        else
          {:error, :rejected}
        end

      {:crash, _, _} ->
        {:error, :crashed}
    end
  end

  defp apply_policy_decision(g, %{kind: :prompt, player_id: p} = d, session, acc) do
    prompt = g.pending_prompt
    view = Projection.for_player(g, p)
    recent = Map.get(acc.recent_events, p, [])
    {pmod, pctx0} = Map.fetch!(acc.policies, p)
    pctx = Map.put(pctx0, :steps_this_turn, acc.steps_this_turn)
    proj_prompt = Map.put(d.prompt, :choice_spec, d.prompt_spec[:choice_spec])
    {answer, next_pctx} = pmod.answer_prompt(view, proj_prompt, recent, pctx)

    answer =
      if pmod == Heuristic, do: Runner.affordable_entry_answer(g, prompt, answer), else: answer

    acc = put_in(acc, [:policies, p], {pmod, next_pctx})

    if prompt.kind == :pay_optional_cost and answer == true do
      {result, rec, session2} =
        Session.run(session, g, p, :auto_pay_optional,
          card_store: acc.store,
          source: :auto_pay
        )

      case result do
        {:ok, next, evs} ->
          {:ok, next, session2, advance_bookkeeping(acc, g, next, evs, 1), [rec]}

        {:error, _} ->
          try_prompt_answers(g, p, prompt.id, [true, false], session2, acc, [rec], :fallback)

        {:crash, _, _} ->
          {:error, :crashed}
      end
    else
      fallbacks = fallback_answers(view, d.prompt, pctx, prompt)

      candidates =
        [answer | fallbacks]
        |> Enum.uniq()
        |> Enum.reject(&MapSet.member?(session.cancelled, {:respond, prompt.id, &1}))

      try_prompt_answers(g, p, prompt.id, candidates, session, acc, [], :policy)
    end
  end

  defp try_prompt_answers(_g, _p, _id, [], _session, _acc, _recs, _src), do: {:error, :rejected}

  defp try_prompt_answers(g, p, id, [ans | rest], session, acc, recs, src) do
    {result, rec, session2} =
      Session.run(session, g, p, {:respond, id, ans},
        card_store: acc.store,
        source: src
      )

    case result do
      {:ok, next, evs} ->
        {:ok, next, session2, advance_bookkeeping(acc, g, next, evs, 1),
         Enum.reverse([rec | recs])}

      {:error, _} ->
        try_prompt_answers(g, p, id, rest, session2, acc, [rec | recs], :fallback)

      {:crash, _, _} ->
        {:error, :crashed}
    end
  end

  defp advance_bookkeeping(acc, before_g, after_g, evs, step_delta) do
    steps_this_turn =
      if after_g.turn_number == before_g.turn_number,
        do: acc.steps_this_turn + step_delta,
        else: 0

    %{
      acc
      | left: acc.left - step_delta,
        steps_this_turn: steps_this_turn,
        last_turn: after_g.turn_number
    }
    |> record_filtered_events(before_g, after_g, evs)
  end

  defp record_filtered_events(acc, before_g, after_g, evs) when is_list(evs) and evs != [] do
    filter = Projection.event_filter(evs, before_g, after_g)

    next_ev =
      Map.new(acc.recent_events, fn {pid, prev} ->
        {pid, Enum.take(prev ++ filter.(pid), -12)}
      end)

    %{acc | recent_events: next_ev}
  end

  defp record_filtered_events(acc, _, _, _), do: acc

  defp normalize_policies(turn_order, nil, store) do
    Map.new(turn_order, fn pid -> {pid, {Heuristic, %{card_store: store}}} end)
  end

  defp normalize_policies(turn_order, :heuristic, store),
    do: normalize_policies(turn_order, nil, store)

  defp normalize_policies(turn_order, {mod, pctx}, store) when is_atom(mod) and is_map(pctx) do
    Map.new(turn_order, fn pid -> {pid, {mod, Map.put_new(pctx, :card_store, store)}} end)
  end

  defp normalize_policies(turn_order, policies, store) when is_map(policies) do
    Map.new(turn_order, fn pid ->
      case Map.get(policies, pid, :heuristic) do
        :heuristic -> {pid, {Heuristic, %{card_store: store}}}
        {mod, pctx} -> {pid, {mod, Map.put_new(pctx, :card_store, store)}}
      end
    end)
  end

  defp outcome_points({:win, viewer}, viewer), do: {:ok, 1.0}
  defp outcome_points({:win, _}, _viewer), do: {:ok, 0.0}
  defp outcome_points(:draw, _viewer), do: {:ok, 0.5}
  defp outcome_points(_, _viewer), do: {:error, :outcome}

  defp fallback_answers(view, proj_prompt, pctx, prompt) do
    {heur_ans, _} = Heuristic.default_prompt_answer(view, proj_prompt, pctx)

    extras =
      case proj_prompt.kind do
        :declare_attackers ->
          cands = Map.get(proj_prompt.options, :candidates, [])

          [
            Policy.default_attacks([], proj_prompt.options),
            Policy.default_attacks(cands, proj_prompt.options)
          ]

        :declare_blockers ->
          [%{}]

        :choose_targets ->
          legal = Map.get(proj_prompt.options, :legal_targets, [])
          min_t = Map.get(proj_prompt.options, :min_targets) || 0
          if(min_t == 0, do: [[]], else: []) ++ Enum.map(Enum.take(legal, 3), &[&1])

        :choose_squad ->
          [0]

        _ ->
          []
      end

    cancel_opt = if Prompt.cancellable?(prompt), do: [:cancel], else: []
    [heur_ans | extras] ++ cancel_opt
  end
end

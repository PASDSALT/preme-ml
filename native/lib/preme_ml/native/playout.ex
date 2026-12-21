defmodule PremeMl.Native.Playout do
  @moduledoc """
  Engine stepping, full-game playouts, and value-bootstrapped horizon rollouts
  with Runner-faithful mana payment, cancellation rollback, per-viewer filtered
  events, trivial prompt handling, and pluggable per-seat policies.
  """
  alias Preme.{Engine, Events, PaymentPlanner, Projection, Prompt, Zones}
  alias Preme.Playtest.{Policy, Runner}
  alias Preme.Playtest.Policy.Heuristic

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

    case result do
      {:ok, next, events} -> check(next, events, allow_cancel?)
      {:awaiting_input, _, _, next, events} -> check(next, events, allow_cancel?)
      {:error, _} -> {:error, :rejected}
    end
  end

  defp check(next, events, true), do: {:ok, next, events}

  defp check(next, events, false) do
    if Events.cancelled?(events), do: {:error, :cancelled}, else: {:ok, next}
  end

  @doc """
  Simulates taking `action` as `viewer` in `world` and playing to completion
  with `opts[:policies]` (default `:heuristic` for both seats).
  Returns `{:ok, points}` (`1.0` win, `0.5` draw, `0.0` loss) or `{:error, reason}`.
  """
  def points(world, viewer, action, store, budget, opts \\ []) do
    policies = normalize_policies(world.turn_order, opts[:policies], store)

    with {:ok, gs, events} <- do_step_reject_cancel(world, viewer, action, store) do
      acc = init_acc(policies, store, budget - 1, world, gs, events, action)
      continue_terminal(gs, viewer, acc)
    end
  end

  @doc """
  Value-bootstrapped short-horizon rollout from `world` after applying `action`.
  Advances with pluggable per-seat policies until one of:
    * Root action cancels during payment/sub-prompts -> `{:error, :cancelled}`
      (prevents unaffordable spells from masquerading as valid quiescent leaves!)
    * Game finishes -> `{:terminal, points}` (`1.0` / `0.5` / `0.0` for `viewer`)
    * Tactical quiescence reached (`quiescent?: true`, default) after root commit
      and at least `min_steps` transitions: `pending_prompt == nil`, empty stack,
      and `phase != :combat` -> `{:leaf, game_state}`
    * `horizon` engine steps elapsed (after root commit) -> `{:leaf, game_state}`
    * Unrecoverable stall -> `{:error, reason}`
  """
  def step_horizon(world, viewer, action, store, opts \\ []) do
    horizon = Keyword.get(opts, :horizon, 8)
    min_steps = Keyword.get(opts, :min_steps, 1)
    quiescent? = Keyword.get(opts, :quiescent?, true)
    policies = normalize_policies(world.turn_order, opts[:policies], store)

    case do_step(world, viewer, action, store, true) do
      {:error, reason} ->
        {:error, reason}

      {:ok, gs, events} ->
        if Events.cancelled?(events) do
          {:error, :cancelled}
        else
          root_committed? = root_committed_now?(gs, viewer)

          acc =
            init_acc(policies, store, horizon, world, gs, events, action)
            |> Map.put(:root_committed?, root_committed?)
            |> Map.put(:root_viewer, viewer)

          continue_horizon(gs, viewer, acc, 1, min_steps, quiescent?)
        end
    end
  end

  defp root_committed_now?(gs, viewer) do
    case gs.pending_prompt do
      nil -> true
      %Prompt{player_id: ^viewer} = p -> not Prompt.cancellable?(p)
      %Prompt{} -> true
    end
  end

  defp do_step_reject_cancel(g, pid, action, store) do
    case do_step(g, pid, action, store, true) do
      {:ok, next, events} ->
        if Events.cancelled?(events), do: {:error, :cancelled}, else: {:ok, next, events}

      err ->
        err
    end
  end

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

  defp init_acc(policies, store, budget, before_g, after_g, events, action) do
    init_events = Map.new(after_g.turn_order, &{&1, []})

    %{
      policies: policies,
      store: store,
      left: budget,
      steps_this_turn: 0,
      last_turn: after_g.turn_number,
      cancelled_actions: MapSet.new(),
      last_chosen_action: if(action == :pass_priority, do: nil, else: action),
      recent_events: init_events,
      root_committed?: true,
      root_viewer: nil
    }
    |> record_filtered_events(before_g, after_g, events)
  end

  defp continue_terminal(%{status: :finished, outcome: outcome}, viewer, _acc),
    do: outcome_points(outcome, viewer)

  defp continue_terminal(_g, _viewer, %{left: left}) when left <= 0,
    do: {:error, :limit}

  defp continue_terminal(g, viewer, acc) do
    case advance(g, acc) do
      {:ok, next, next_acc} -> continue_terminal(next, viewer, next_acc)
      {:error, reason} -> {:error, reason}
    end
  end

  defp continue_horizon(%{status: :finished, outcome: outcome}, viewer, _acc, _taken, _min, _q) do
    case outcome_points(outcome, viewer) do
      {:ok, pts} -> {:terminal, pts}
      err -> err
    end
  end

  defp continue_horizon(_g, _viewer, %{root_cancelled?: true}, _taken, _min, _q),
    do: {:error, :cancelled}

  defp continue_horizon(g, _viewer, %{left: left, root_committed?: committed?}, _taken, _min, _q)
       when left <= 0 do
    if committed?, do: {:leaf, g}, else: {:error, :cancelled}
  end

  defp continue_horizon(g, viewer, acc, taken, min_steps, quiescent?) do
    if acc.root_committed? and quiescent? and taken >= min_steps and quiescent_state?(g) do
      {:leaf, g}
    else
      case advance(g, acc) do
        {:ok, next, next_acc} ->
          if Map.get(next_acc, :root_cancelled?, false) do
            {:error, :cancelled}
          else
            continue_horizon(next, viewer, next_acc, taken + 1, min_steps, quiescent?)
          end

        {:error, _reason} ->
          if acc.root_committed? and taken >= min_steps, do: {:leaf, g}, else: {:error, :stalled}
      end
    end
  end

  defp quiescent_state?(%Preme.GameState{pending_prompt: nil, phase: phase} = g)
       when phase != :combat do
    Zones.ids(g, :stack) == []
  end

  defp quiescent_state?(_), do: false

  defp outcome_points({:win, viewer}, viewer), do: {:ok, 1.0}
  defp outcome_points({:win, _}, _viewer), do: {:ok, 0.0}
  defp outcome_points(:draw, _viewer), do: {:ok, 0.5}
  defp outcome_points(_, _viewer), do: {:error, :outcome}

  # --- Runner-faithful single-step advancement ---

  defp advance(
         %{pending_prompt: %Prompt{kind: :pay_mana, id: id, player_id: p} = prompt} = g,
         acc
       ) do
    case do_step(g, p, :auto_pay_mana, acc.store, true) do
      {:ok, next, evs} ->
        {:ok, next, update_acc(acc, g, next, evs, nil)}

      {:error, _} ->
        case do_step(g, p, :auto_pay_all_sources, acc.store, true) do
          {:ok, next, evs} ->
            {:ok, next, update_acc(acc, g, next, evs, nil)}

          {:error, _} ->
            if Prompt.cancellable?(prompt) do
              cancelled =
                if acc.last_chosen_action && acc.last_chosen_action != :pass_priority,
                  do: MapSet.put(acc.cancelled_actions, acc.last_chosen_action),
                  else: acc.cancelled_actions

              case do_step(g, p, {:respond, id, :cancel}, acc.store, true) do
                {:ok, next, evs} ->
                  acc2 = %{acc | cancelled_actions: cancelled}
                  {:ok, next, update_acc(acc2, g, next, evs, nil)}

                err ->
                  err
              end
            else
              {:error, :rejected}
            end
        end
    end
  end

  defp advance(%{pending_prompt: %Prompt{player_id: p, id: id} = prompt} = g, acc) do
    cond do
      auto_empty_combat?(prompt) ->
        submit_prompt(g, p, id, %{}, acc)

      match?(%Prompt{kind: :opening_hand, options: %{candidates: []}}, prompt) ->
        submit_prompt(g, p, id, [], acc)

      match?({:ok, _}, trivial_prompt_answer(prompt)) ->
        {:ok, ans} = trivial_prompt_answer(prompt)
        submit_prompt(g, p, id, ans, acc)

      true ->
        advance_policy_prompt(g, prompt, acc)
    end
  end

  defp advance(%{priority_player_id: p} = g, acc) when not is_nil(p) do
    actions =
      Engine.legal_actions(g, p)
      |> Enum.reject(&(&1 != :pass_priority and MapSet.member?(acc.cancelled_actions, &1)))

    if :pass_priority in actions and
         Enum.all?(
           actions,
           &(&1 in [:pass_priority, :concede] or match?({:activate_mana_ability, _, _}, &1))
         ) do
      case do_step(g, p, :pass_priority, acc.store, true) do
        {:ok, next, evs} -> {:ok, next, update_acc(acc, g, next, evs, :pass_priority)}
        err -> err
      end
    else
      view = Projection.for_player(g, p)
      recent = Map.get(acc.recent_events, p, [])
      {pmod, pctx0} = Map.fetch!(acc.policies, p)
      pctx = Map.put(pctx0, :steps_this_turn, acc.steps_this_turn)
      {action, next_pctx} = pmod.choose_action(view, actions, recent, pctx)
      acc = put_in(acc, [:policies, p], {pmod, next_pctx})

      case do_step(g, p, action, acc.store, true) do
        {:ok, next, evs} ->
          {:ok, next, update_acc(acc, g, next, evs, action)}

        {:error, _} ->
          if action != :pass_priority and :pass_priority in actions do
            case do_step(g, p, :pass_priority, acc.store, true) do
              {:ok, next, evs} -> {:ok, next, update_acc(acc, g, next, evs, :pass_priority)}
              err -> err
            end
          else
            {:error, :rejected}
          end
      end
    end
  end

  defp advance(_, _), do: {:error, :stalled}

  defp advance_policy_prompt(g, %Prompt{id: id, player_id: p} = prompt, acc) do
    view = Projection.for_player(g, p)
    recent = Map.get(acc.recent_events, p, [])
    {pmod, pctx0} = Map.fetch!(acc.policies, p)
    pctx = Map.put(pctx0, :steps_this_turn, acc.steps_this_turn)
    {answer, next_pctx} = pmod.answer_prompt(view, view.pending_prompt, recent, pctx)

    answer =
      if pmod == Heuristic, do: Runner.affordable_entry_answer(g, prompt, answer), else: answer

    acc = put_in(acc, [:policies, p], {pmod, next_pctx})

    if prompt.kind == :pay_optional_cost and answer == true do
      case do_step(g, p, :auto_pay_optional, acc.store, true) do
        {:ok, next, evs} ->
          {:ok, next, update_acc(acc, g, next, evs, nil)}

        {:error, _} ->
          try_answers(g, p, id, prompt, [true, false], acc)
      end
    else
      fallbacks = fallback_answers(view, view.pending_prompt, pctx, prompt)

      candidates =
        [answer | fallbacks]
        |> Enum.uniq()
        |> Enum.reject(&MapSet.member?(acc.cancelled_actions, {:prompt_answer, id, &1}))

      last_action =
        if prompt.kind == :choose_cast_from_exile and answer != :done,
          do: {:prompt_answer, id, answer},
          else: acc.last_chosen_action

      try_answers(g, p, id, prompt, candidates, %{acc | last_chosen_action: last_action})
    end
  end

  defp try_answers(_g, _p, _id, _prompt, [], _acc), do: {:error, :rejected}

  defp try_answers(g, p, id, prompt, [ans | rest], acc) do
    case do_step(g, p, {:respond, id, ans}, acc.store, true) do
      {:ok, next, evs} ->
        {:ok, next, update_acc(acc, g, next, evs, nil)}

      {:error, _} ->
        try_answers(g, p, id, prompt, rest, acc)
    end
  end

  defp submit_prompt(g, p, id, ans, acc) do
    case do_step(g, p, {:respond, id, ans}, acc.store, true) do
      {:ok, next, evs} -> {:ok, next, update_acc(acc, g, next, evs, nil)}
      err -> err
    end
  end

  defp update_acc(acc, before_g, after_g, evs, chosen_action) do
    steps_this_turn =
      if after_g.turn_number == before_g.turn_number, do: acc.steps_this_turn + 1, else: 0

    cancelled_now? = Events.cancelled?(evs)
    root_cancelled? = not acc.root_committed? and cancelled_now?

    root_committed? =
      cond do
        acc.root_committed? -> true
        cancelled_now? -> false
        true -> root_committed_now?(after_g, acc.root_viewer)
      end

    {cancelled_next, next_last} =
      cond do
        cancelled_now? ->
          cand = chosen_action || acc.last_chosen_action

          c2 =
            if cand != nil and cand != :pass_priority,
              do: MapSet.put(acc.cancelled_actions, cand),
              else: acc.cancelled_actions

          {c2, nil}

        after_g.pending_prompt == nil ->
          {MapSet.new(), nil}

        true ->
          last =
            if chosen_action != nil and chosen_action != :pass_priority,
              do: chosen_action,
              else: acc.last_chosen_action

          {acc.cancelled_actions, last}
      end

    %{
      acc
      | left: acc.left - 1,
        steps_this_turn: steps_this_turn,
        last_turn: after_g.turn_number,
        cancelled_actions: cancelled_next,
        last_chosen_action: next_last,
        root_committed?: root_committed?
    }
    |> Map.put(:root_cancelled?, root_cancelled?)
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

  defp auto_empty_combat?(%Prompt{kind: kind, options: %{candidates: []}})
       when kind in [:declare_attackers, :declare_blockers],
       do: true

  defp auto_empty_combat?(_), do: false

  defp trivial_prompt_answer(%Prompt{
         kind: :choose_targets,
         options: %{legal_targets: [only], min_targets: 1, max_targets: 1}
       }),
       do: {:ok, [only]}

  defp trivial_prompt_answer(%Prompt{
         kind: :choose_mana,
         options: %{allowed: [only], any_combination?: true, amount: n}
       }),
       do: {:ok, List.duplicate(only, n)}

  defp trivial_prompt_answer(%Prompt{kind: :choose_mana, options: %{allowed: [only]}}),
    do: {:ok, only}

  defp trivial_prompt_answer(%Prompt{
         kind: :choose_modes,
         options: %{legal_modes: legal, min: m, max: m}
       })
       when is_list(legal) and length(legal) == m,
       do: {:ok, legal}

  defp trivial_prompt_answer(%Prompt{kind: :choose_starting_player, options: %{players: [only]}}),
    do: {:ok, only}

  defp trivial_prompt_answer(%Prompt{kind: :order_triggers, options: %{trigger_ids: [only]}}),
    do: {:ok, [only]}

  defp trivial_prompt_answer(%Prompt{
         kind: :choose_replacement,
         options: %{candidates: [%{id: id}]}
       }),
       do: {:ok, id}

  defp trivial_prompt_answer(_), do: :none
end

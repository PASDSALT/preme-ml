defmodule PremeMl.NativeNN.Match do
  @moduledoc """
  Hidden-information-safe match driver and mirror-paired ALL14 arena supporting
  both single-pass `Native.seat/2` policies AND online Value-Bootstrapped Search
  seats (`search_seat/2`).

  Never passes `%Preme.GameState{}` to any scorer: search seats receive only a
  closed `determinize_fn = fn seed -> Native.World.sample(state, pid, seed) end`.
  """

  alias Preme.{CardStore, Engine, Events, PaymentPlanner, Projection, Prompt}
  alias Preme.Playtest.{Policy, Runner}
  alias Preme.Playtest.Policy.Heuristic
  alias PremeMl.Native
  alias PremeMl.Native.{Ranker, Sickness, State, World}
  alias PremeMl.NativeNN.{Runtime, Search}
  alias PremeMl.RunLedger

  @doc """
  Builds a Value-Bootstrapped Search seat descriptor backed by compiled `rt`.
  """
  def search_seat(%Runtime{} = rt, opts \\ []) do
    {:search_seat, rt, opts}
  end

  @doc """
  Plays one 2-player game between `seats` (`%{a: seat_a, b: seat_b}`), where
  each seat is either `{PremeMl.Native, ctx}`, `{Preme.Playtest.Policy.Heuristic, ctx}`,
  or `Match.search_seat(rt, search_opts)`.
  """
  def play(store, decks, seats, opts \\ []) do
    has_search? = Enum.any?(Map.values(seats), &match?({:search_seat, _, _}, &1))

    if not has_search? do
      Native.play(store, decks, seats, opts)
    else
      play_with_search(store, decks, seats, opts)
    end
  end

  @doc """
  Runs mirror-paired games across `matchups` (`[{id, %{a: deck_a, b: deck_b}}, ...]`)
  comparing `seat_a` vs `seat_b` on identical seeds with seats swapped.

  Returns aggregate score, W-L-D, pair directions (ahead/behind/tied),
  exact two-sided paired sign test p-value, and per-matchup breakdown.
  """
  def mirror_arena(store, matchups, seat_a, seat_b, opts \\ []) do
    pairs_per_matchup = Keyword.get(opts, :pairs, 2)
    base_seed = Keyword.get(opts, :base_seed, 88_000_000)
    concurrency = Keyword.get(opts, :max_concurrency, 6)
    max_turns = Keyword.get(opts, :max_turns, 60)
    max_steps = Keyword.get(opts, :max_steps, 2000)
    game_timeout = Keyword.get(opts, :game_timeout_ms, 600_000)
    ledger_dir = Keyword.get(opts, :ledger_dir)
    resume? = Keyword.get(opts, :resume?, false)

    jobs =
      for {{id, ds}, m_idx} <- Enum.with_index(matchups),
          p_idx <- 1..pairs_per_matchup,
          side <- [:a, :b] do
        seed = base_seed + m_idx * 1000 + p_idx
        gid = "#{id}-p#{p_idx}-#{side}"

        %{
          game_id: gid,
          matchup_id: id,
          decks: ds,
          seed: seed,
          side: side,
          meta: %{matchup_id: id, pair_idx: p_idx, seed: seed, side: side}
        }
      end

    game_opts = [max_turns: max_turns, max_steps: max_steps, check_invariants?: false]

    ledger_out =
      RunLedger.run_pool(
        jobs,
        fn %{matchup_id: id, decks: ds, seed: seed, side: side}, _attempt_id ->
          seats =
            if side == :a,
              do: %{a: seat_a, b: seat_b},
              else: %{a: seat_b, b: seat_a}

          g = play(store, ds, seats, [seed: seed] ++ game_opts)

          pts =
            case {g.status, g.outcome} do
              {:finished, {:win, ^side}} -> 1.0
              {:finished, {:win, _}} -> 0.0
              _ -> 0.5
            end

          {:ok, %{id: id, seed: seed, side: side, pts: pts, status: g.status, turns: g.turns}}
        end,
        ledger_dir: ledger_dir,
        resume?: resume?,
        serialize_result: & &1,
        deserialize_result: fn m ->
          %{
            id: m["id"],
            seed: m["seed"],
            side: String.to_atom(m["side"]),
            pts: m["pts"] * 1.0,
            status: String.to_atom(m["status"]),
            turns: m["turns"]
          }
        end,
        max_concurrency: concurrency,
        timeout_ms: game_timeout,
        run_meta: %{
          pairs_per_matchup: pairs_per_matchup,
          base_seed: base_seed,
          max_turns: max_turns,
          max_steps: max_steps,
          git_rev: RunLedger.git_revision()
        }
      )

    tuples =
      Enum.map(ledger_out.results, fn r ->
        {r.id, r.seed, r.side, r.pts, r.status, r.turns}
      end)

    summarize_arena(tuples)
    |> Map.put(:failures, ledger_out.failures)
    |> Map.put(:ledger, ledger_out.summary)
  end

  @doc "Exact two-sided binomial sign test p-value for `ahead` vs `behind` decisive pairs."
  def exact_sign_p(ahead, behind) do
    n = ahead + behind

    if n == 0 do
      1.0
    else
      k = min(ahead, behind)
      tail = Enum.sum(for i <- 0..k, do: comb(n, i)) / :math.pow(2, n)
      min(1.0, 2.0 * tail)
    end
  end

  # --- Search-Capable Runner Loop ---

  defp play_with_search(store, decks, seats, opts) do
    seed = Keyword.get(opts, :seed, 1)
    max_steps = Keyword.get(opts, :max_steps, 2000)
    max_turns = Keyword.get(opts, :max_turns, 60)
    order = Keyword.get_lazy(opts, :turn_order, fn -> Enum.sort(Map.keys(decks)) end)

    spec = %{
      turn_order: order,
      decks: decks,
      seed: seed,
      player_names: Map.new(order, &{&1, String.upcase(Atom.to_string(&1))}),
      predefined_tokens: CardStore.predefined_tokens(store)
    }

    init_policies =
      Map.new(seats, fn
        {pid, {:search_seat, rt, sopts}} ->
          {pid, {:search, rt, sopts, Sickness.new()}}

        {pid, {mod, pctx}} ->
          {pid, {:policy, mod, Map.put_new(pctx, :card_store, store)}}
      end)

    acc = %{
      seed: seed,
      store: store,
      policies: init_policies,
      max_steps: max_steps,
      max_turns: max_turns,
      steps: 0,
      steps_this_turn: 0,
      cancelled_actions: MapSet.new(),
      last_chosen_action: nil,
      recent_events: Map.new(order, &{&1, []}),
      prompt_retries: 0
    }

    case Engine.new_game(spec) do
      {:awaiting_input, _, _, state, evs} ->
        loop(state, record_events(acc, nil, state, evs))

      {:ok, state, evs} ->
        loop(state, record_events(acc, nil, state, evs))

      {:error, reason} ->
        %{seed: seed, status: :crashed, outcome: reason, turns: 0, steps: 0, prompt_retries: 0}
    end
  end

  defp loop(%{status: :finished, outcome: outcome, turn_number: t}, acc) do
    %{
      seed: acc.seed,
      status: :finished,
      outcome: outcome,
      turns: t,
      steps: acc.steps,
      prompt_retries: acc.prompt_retries
    }
  end

  defp loop(%{turn_number: t}, %{max_turns: mt} = acc) when t > mt do
    %{
      seed: acc.seed,
      status: :turn_limit,
      outcome: nil,
      turns: t,
      steps: acc.steps,
      prompt_retries: acc.prompt_retries
    }
  end

  defp loop(%{turn_number: t}, %{steps: s, max_steps: ms} = acc) when s >= ms do
    %{
      seed: acc.seed,
      status: :step_limit,
      outcome: nil,
      turns: t,
      steps: s,
      prompt_retries: acc.prompt_retries
    }
  end

  defp loop(%{pending_prompt: %Prompt{kind: :pay_mana, id: id, player_id: p} = prompt} = g, acc) do
    res =
      case PaymentPlanner.auto_pay(g, p, sources: :auto) do
        {:error, _} -> PaymentPlanner.auto_pay(g, p, sources: :all_sources)
        other -> other
      end

    case res do
      {:ok, next, evs} ->
        loop(next, advance_acc(acc, g, next, evs, nil))

      {:awaiting_input, _, _, next, evs} ->
        loop(next, advance_acc(acc, g, next, evs, nil))

      {:error, _} ->
        if Prompt.cancellable?(prompt) do
          cancelled =
            if acc.last_chosen_action && acc.last_chosen_action != :pass_priority,
              do: MapSet.put(acc.cancelled_actions, acc.last_chosen_action),
              else: acc.cancelled_actions

          case Engine.handle_action(g, p, {:respond, id, :cancel}, card_store: acc.store) do
            {:ok, next, evs} ->
              loop(
                next,
                advance_acc(
                  %{acc | cancelled_actions: cancelled, last_chosen_action: nil},
                  g,
                  next,
                  evs,
                  nil
                )
              )

            {:awaiting_input, _, _, next, evs} ->
              loop(
                next,
                advance_acc(
                  %{acc | cancelled_actions: cancelled, last_chosen_action: nil},
                  g,
                  next,
                  evs,
                  nil
                )
              )

            _ ->
              %{
                seed: acc.seed,
                status: :stalled,
                outcome: :cancel_failed,
                turns: g.turn_number,
                steps: acc.steps,
                prompt_retries: acc.prompt_retries
              }
          end
        else
          %{
            seed: acc.seed,
            status: :stalled,
            outcome: :unpayable,
            turns: g.turn_number,
            steps: acc.steps,
            prompt_retries: acc.prompt_retries
          }
        end
    end
  end

  defp loop(%{pending_prompt: %Prompt{player_id: p, id: id} = prompt} = g, acc) do
    cond do
      auto_empty_combat?(prompt) ->
        submit_direct(g, p, {:respond, id, %{}}, acc)

      match?(%Prompt{kind: :opening_hand, options: %{candidates: []}}, prompt) ->
        submit_direct(g, p, {:respond, id, []}, acc)

      match?({:ok, _}, trivial_prompt_answer(prompt)) ->
        {:ok, ans} = trivial_prompt_answer(prompt)
        submit_direct(g, p, {:respond, id, ans}, acc)

      true ->
        handle_prompt(g, prompt, acc)
    end
  end

  defp loop(%{status: :in_progress, priority_player_id: p} = g, acc) when not is_nil(p) do
    legal =
      Engine.legal_actions(g, p)
      |> Enum.reject(&(&1 != :pass_priority and MapSet.member?(acc.cancelled_actions, &1)))

    if :pass_priority in legal and
         Enum.all?(
           legal,
           &(&1 in [:pass_priority, :concede] or match?({:activate_mana_ability, _, _}, &1))
         ) do
      submit_direct(g, p, :pass_priority, acc)
    else
      view = Projection.for_player(g, p)
      recent = acc.recent_events[p] || []
      {action, acc} = pick_priority_action(g, p, view, legal, recent, acc)
      last = if action == :pass_priority, do: nil, else: action
      acc = %{acc | last_chosen_action: last}

      case Engine.handle_action(g, p, action, card_store: acc.store) do
        {:ok, next, evs} ->
          loop(next, advance_acc(acc, g, next, evs, action))

        {:awaiting_input, _, _, next, evs} ->
          loop(next, advance_acc(acc, g, next, evs, action))

        {:error, _} ->
          if action != :pass_priority and :pass_priority in legal do
            submit_direct(g, p, :pass_priority, acc)
          else
            %{
              seed: acc.seed,
              status: :stalled,
              outcome: :action_rejected,
              turns: g.turn_number,
              steps: acc.steps,
              prompt_retries: acc.prompt_retries
            }
          end
      end
    end
  end

  defp loop(g, acc) do
    %{
      seed: acc.seed,
      status: :stalled,
      outcome: :unexpected,
      turns: g.turn_number,
      steps: acc.steps,
      prompt_retries: acc.prompt_retries
    }
  end

  defp pick_priority_action(g, p, view, legal, recent, acc) do
    case acc.policies[p] do
      {:policy, mod, pctx} ->
        {action, next_ctx} =
          mod.choose_action(
            view,
            legal,
            recent,
            Map.put(pctx, :steps_this_turn, acc.steps_this_turn)
          )

        {action, put_in(acc, [:policies, p], {:policy, mod, next_ctx})}

      {:search, rt, sopts, sick} ->
        {enriched, next_sick} =
          Sickness.update(sick, view, recent, Sickness.proven_awake_from_legal(legal))

        actions =
          Enum.reject(legal, &(&1 == :concede or match?({:activate_mana_ability, _, _}, &1)))

        action =
          case actions do
            [only] ->
              only

            _ ->
              state = State.build(enriched, recent, acc.store)
              req = %{state: state, kind: :priority, source: nil, assigned: %{}, actions: actions}
              prior_logits = Runtime.predict_logits(rt, req)
              prior_probs = Ranker.softmax(prior_logits)

              if acc.steps_this_turn < 16 and Search.contested?(req, prior_probs, sopts) do
                world_fn = fn w -> World.sample(g, p, {acc.seed, acc.steps, w}) end

                res =
                  Search.search_decision(
                    rt,
                    world_fn,
                    req,
                    fn a, _w -> a end,
                    acc.store,
                    Keyword.put(sopts, :prior_logits, prior_logits)
                  )

                Enum.fetch!(actions, res.selected)
              else
                top = Enum.max(prior_probs)
                Enum.fetch!(actions, Enum.find_index(prior_probs, &(&1 == top)))
              end
          end

        {action, put_in(acc, [:policies, p], {:search, rt, sopts, next_sick})}
    end
  end

  defp handle_prompt(g, %Prompt{id: id, player_id: p} = prompt, acc) do
    view = Projection.for_player(g, p)
    proj_prompt = view.pending_prompt
    recent = acc.recent_events[p] || []
    {answer, acc} = pick_prompt_answer(g, p, view, proj_prompt, recent, acc)

    if prompt.kind == :pay_optional_cost and answer == true do
      case PaymentPlanner.auto_pay(g, p, sources: :all_sources) do
        {:ok, next, evs} ->
          loop(next, advance_acc(acc, g, next, evs, nil))

        {:awaiting_input, _, _, next, evs} ->
          loop(next, advance_acc(acc, g, next, evs, nil))

        {:error, _} ->
          try_prompt_answers(g, p, id, prompt, [true, false], acc, 0)
      end
    else
      fallbacks = build_fallback_answers(view, proj_prompt, prompt, acc.store)

      cands =
        [answer | fallbacks]
        |> Enum.uniq()
        |> Enum.reject(&MapSet.member?(acc.cancelled_actions, {:prompt_answer, id, &1}))

      try_prompt_answers(g, p, id, prompt, cands, acc, 0)
    end
  end

  defp pick_prompt_answer(g, p, view, proj_prompt, recent, acc) do
    case acc.policies[p] do
      {:policy, mod, pctx} ->
        {ans, next_ctx} =
          mod.answer_prompt(
            view,
            proj_prompt,
            recent,
            Map.put(pctx, :steps_this_turn, acc.steps_this_turn)
          )

        ans =
          if mod == Heuristic,
            do: Runner.affordable_entry_answer(g, g.pending_prompt, ans),
            else: ans

        {ans, put_in(acc, [:policies, p], {:policy, mod, next_ctx})}

      {:search, rt, sopts, sick} ->
        {enriched, next_sick} =
          Sickness.update(sick, view, recent, Sickness.proven_awake_from_prompt(proj_prompt))

        world_fn = fn w -> World.sample(g, p, {acc.seed, acc.steps, w}) end

        ans =
          cond do
            proj_prompt.kind in [:declare_attackers, :declare_blockers] ->
              mode = if proj_prompt.kind == :declare_attackers, do: :attack, else: :block
              st = State.build(enriched, recent, acc.store)

              Search.search_combat_plan(
                rt,
                world_fn,
                enriched,
                proj_prompt,
                st,
                mode,
                acc.store,
                sopts
              )

            proj_prompt.kind in [:choose_targets, :choose_modes] ->
              {Native, nctx} = Runtime.seat(rt, track_sickness?: false)
              nctx = Map.put(nctx, :card_store, acc.store)

              case Native.Choices.choices(proj_prompt) do
                [_ | _] = cands when length(cands) >= 2 ->
                  st = State.build(enriched, recent, acc.store)

                  req = %{
                    state: st,
                    kind: proj_prompt.kind,
                    source: get_in(proj_prompt, [:source, :object_id]),
                    assigned: %{},
                    actions: cands
                  }

                  prior_logits = Runtime.predict_logits(rt, req)
                  prior_probs = Ranker.softmax(prior_logits)

                  if acc.steps_this_turn < 16 and Search.contested?(req, prior_probs, sopts) do
                    res =
                      Search.search_decision(
                        rt,
                        world_fn,
                        req,
                        fn a, _w -> {:respond, proj_prompt.id, a} end,
                        acc.store,
                        Keyword.put(sopts, :prior_logits, prior_logits)
                      )

                    Enum.fetch!(cands, res.selected)
                  else
                    top = Enum.max(prior_probs)
                    Enum.fetch!(cands, Enum.find_index(prior_probs, &(&1 == top)))
                  end

                _ ->
                  elem(Native.answer_prompt(enriched, proj_prompt, recent, nctx), 0)
              end

            true ->
              {Native, nctx} = Runtime.seat(rt, track_sickness?: false)
              nctx = Map.put(nctx, :card_store, acc.store)
              elem(Native.answer_prompt(enriched, proj_prompt, recent, nctx), 0)
          end

        {ans, put_in(acc, [:policies, p], {:search, rt, sopts, next_sick})}
    end
  end

  defp try_prompt_answers(g, _p, _id, _prompt, [], acc, _tries) do
    %{
      seed: acc.seed,
      status: :stalled,
      outcome: :prompt_rejected,
      turns: g.turn_number,
      steps: acc.steps,
      prompt_retries: acc.prompt_retries
    }
  end

  defp try_prompt_answers(g, p, id, prompt, [ans | rest], acc, tries) do
    acc_step =
      if prompt.kind == :choose_cast_from_exile and ans != :done,
        do: %{acc | last_chosen_action: {:prompt_answer, id, ans}},
        else: acc

    case Engine.handle_action(g, p, {:respond, id, ans}, card_store: acc.store) do
      {:ok, next, evs} ->
        acc2 =
          if tries > 0,
            do: %{acc_step | prompt_retries: acc_step.prompt_retries + 1},
            else: acc_step

        loop(next, advance_acc(acc2, g, next, evs, nil))

      {:awaiting_input, _, _, next, evs} ->
        acc2 =
          if tries > 0,
            do: %{acc_step | prompt_retries: acc_step.prompt_retries + 1},
            else: acc_step

        loop(next, advance_acc(acc2, g, next, evs, nil))

      {:error, _} ->
        try_prompt_answers(g, p, id, prompt, rest, acc, tries + 1)
    end
  end

  defp build_fallback_answers(_view, %{kind: :choose_squad}, _prompt, _store), do: [0]

  defp build_fallback_answers(view, proj_prompt, prompt, store) do
    {heur_ans, _} = Heuristic.default_prompt_answer(view, proj_prompt, %{card_store: store})

    extras =
      case proj_prompt.kind do
        :declare_attackers ->
          cands = Map.get(proj_prompt.options, :candidates, [])

          [
            Policy.default_attacks([], proj_prompt.options),
            Policy.default_attacks(cands, proj_prompt.options)
          ]

        :declare_blockers ->
          [
            %{},
            single_blocker_fallback(proj_prompt.options),
            all_block_first_fallback(proj_prompt.options)
          ]

        :choose_targets ->
          legal = Map.get(proj_prompt.options, :legal_targets, [])
          min_t = Map.get(proj_prompt.options, :min_targets) || 0
          [Enum.take(legal, min_t), []]

        :pay_optional_cost ->
          [false]

        :choose_cast_from_exile ->
          [:done]

        :confirm_may ->
          [false]

        :choose_new_targets ->
          [:keep]

        :choose_kicker ->
          [false, []]

        _ ->
          []
      end

    cancel = if Prompt.cancellable?(prompt), do: [:cancel], else: []
    [heur_ans] ++ extras ++ cancel
  end

  defp single_blocker_fallback(%{candidates: [b | _], attackers: [a | _]}), do: %{b => [a]}
  defp single_blocker_fallback(_), do: %{}

  defp all_block_first_fallback(%{candidates: [_ | _] = cands, attackers: [a | _]}),
    do: Map.new(cands, &{&1, [a]})

  defp all_block_first_fallback(_), do: %{}

  defp submit_direct(g, p, action, acc) do
    case Engine.handle_action(g, p, action, card_store: acc.store) do
      {:ok, next, evs} ->
        loop(next, advance_acc(acc, g, next, evs, action))

      {:awaiting_input, _, _, next, evs} ->
        loop(next, advance_acc(acc, g, next, evs, action))

      {:error, reason} ->
        %{
          seed: acc.seed,
          status: :stalled,
          outcome: reason,
          turns: g.turn_number,
          steps: acc.steps,
          prompt_retries: acc.prompt_retries
        }
    end
  end

  defp advance_acc(acc, before_g, after_g, evs, action) do
    steps_this_turn =
      if after_g.turn_number == before_g.turn_number, do: acc.steps_this_turn + 1, else: 0

    {cancelled_next, next_last} =
      cond do
        Events.cancelled?(evs) ->
          cand = action || acc.last_chosen_action

          c2 =
            if cand != nil and cand != :pass_priority,
              do: MapSet.put(acc.cancelled_actions, cand),
              else: acc.cancelled_actions

          {c2, nil}

        after_g.pending_prompt == nil ->
          {MapSet.new(), nil}

        true ->
          last =
            if action != nil and action != :pass_priority,
              do: action,
              else: acc.last_chosen_action

          {acc.cancelled_actions, last}
      end

    acc = %{
      acc
      | steps: acc.steps + 1,
        steps_this_turn: steps_this_turn,
        cancelled_actions: cancelled_next,
        last_chosen_action: next_last
    }

    record_events(acc, before_g, after_g, evs)
  end

  defp record_events(acc, before_g, after_g, evs) when is_list(evs) and evs != [] do
    ref_before = before_g || after_g
    filter = Projection.event_filter(evs, ref_before, after_g)

    recent =
      Map.new(acc.recent_events, fn {pid, prev} ->
        {pid, Enum.take(prev ++ filter.(pid), -12)}
      end)

    %{acc | recent_events: recent}
  end

  defp record_events(acc, _, _, _), do: acc

  defp auto_empty_combat?(%Prompt{kind: k, options: %{candidates: []}})
       when k in [:declare_attackers, :declare_blockers],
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

  defp summarize_arena(results) do
    wins = Enum.count(results, &(elem(&1, 3) == 1.0))
    losses = Enum.count(results, &(elem(&1, 3) == 0.0))
    draws = Enum.count(results, &(elem(&1, 3) == 0.5))
    total = length(results)
    pts = wins + 0.5 * draws

    pairs =
      results
      |> Enum.group_by(fn {id, seed, _, _, _, _} -> {id, seed} end)
      |> Map.values()

    {ahead, behind, tied} =
      Enum.reduce(pairs, {0, 0, 0}, fn pair, {a, b, t} ->
        s = Enum.sum_by(pair, &elem(&1, 3))

        cond do
          s > 1.0 -> {a + 1, b, t}
          s < 1.0 -> {a, b + 1, t}
          true -> {a, b, t + 1}
        end
      end)

    by_matchup =
      results
      |> Enum.group_by(&elem(&1, 0))
      |> Map.new(fn {id, rs} ->
        w = Enum.count(rs, &(elem(&1, 3) == 1.0))
        l = Enum.count(rs, &(elem(&1, 3) == 0.0))
        d = Enum.count(rs, &(elem(&1, 3) == 0.5))

        {id,
         %{
           wins: w,
           losses: l,
           draws: d,
           score_pct: Float.round((w + 0.5 * d) * 100 / length(rs), 1)
         }}
      end)

    %{
      games: total,
      wins: wins,
      losses: losses,
      draws: draws,
      score_pct: Float.round(pts * 100 / max(1, total), 2),
      pairs_ahead: ahead,
      pairs_behind: behind,
      pairs_tied: tied,
      exact_p: Float.round(exact_sign_p(ahead, behind), 5),
      by_matchup: by_matchup
    }
  end

  defp comb(_n, 0), do: 1
  defp comb(n, k) when k > n, do: 0
  defp comb(n, k), do: div(Enum.reduce((n - k + 1)..n, 1, &*/2), Enum.reduce(1..k, 1, &*/2))
end

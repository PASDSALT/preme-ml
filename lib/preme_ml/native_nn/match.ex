defmodule PremeMl.NativeNN.Match do
  @moduledoc """
  Hidden-information-safe match driver and mirror-paired ALL14 arena supporting
  both single-pass `Native.seat/2` policies AND online Value-Bootstrapped Search
  seats (`search_seat/2`), backed by `Preme.Playtest.Auto`, `Preme.Playtest.Session`,
  and `Preme.Playtest.Reproducer` v4 bundles.

  Never passes `%Preme.GameState{}` to any scorer: search seats receive only a
  closed `determinize_fn = fn seed -> Native.World.sample_safe(state, pid, seed) end`.
  """

  alias Preme.{CardStore, Engine, Projection, Prompt}
  alias Preme.Playtest.{Attempt, Auto, Policy, Reproducer, Runner, Session}
  alias Preme.Playtest.Policy.Heuristic
  alias PremeMl.Native
  alias PremeMl.Native.{Ranker, State, World}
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
  Automatically persists private `Preme.Playtest.Reproducer` v4 bundles under
  `<ledger_dir>/repro/` whenever any game reports engine findings, crashes, or stalls.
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
    store_digest = CardStore.snapshot_digest(store)
    git_rev = RunLedger.git_revision()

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
    jobs_by_id = Map.new(jobs, &{&1.game_id, &1})

    ledger_out =
      RunLedger.run_pool(
        jobs,
        fn %{game_id: gid, matchup_id: id, decks: ds, seed: seed, side: side}, _attempt_id ->
          seats =
            if side == :a,
              do: %{a: seat_a, b: seat_b},
              else: %{a: seat_b, b: seat_a}

          g = play(store, ds, seats, [seed: seed] ++ game_opts)
          maybe_save_reproducer(ledger_dir, ds, g, gid, id, store_digest, git_rev)
          findings_count = length(Map.get(g, :findings, []))
          ss = Map.get(g, :search_stats) || %{}

          base_row = %{
            id: id,
            seed: seed,
            side: side,
            turns: g.turns,
            findings_count: findings_count,
            worlds_failed: Map.get(ss, :worlds_failed, 0),
            unsearched: Map.get(ss, :decisions_unsearched, 0),
            rollout_errors: Map.get(ss, :rollout_errors, 0)
          }

          case {g.status, g.outcome} do
            {:finished, {:win, ^side}} ->
              {:ok,
               Map.merge(base_row, %{pts: 1.0, status: :finished, outcome: :win, reason: nil})}

            {:finished, {:win, _}} ->
              {:ok,
               Map.merge(base_row, %{pts: 0.0, status: :finished, outcome: :loss, reason: nil})}

            {:finished, :draw} ->
              {:ok,
               Map.merge(base_row, %{pts: 0.5, status: :finished, outcome: :draw, reason: nil})}

            {cutoff_status, _} when cutoff_status in [:turn_limit, :step_limit] ->
              {:ok,
               Map.merge(base_row, %{
                 pts: nil,
                 status: cutoff_status,
                 outcome: nil,
                 reason: Atom.to_string(cutoff_status)
               })}

            {bad_status, reason} ->
              {:error, {bad_status, format_game_failure(g, reason)}}
          end
        end,
        ledger_dir: ledger_dir,
        resume?: resume?,
        serialize_result: & &1,
        deserialize_result: &deserialize_arena_result/1,
        max_concurrency: concurrency,
        timeout_ms: game_timeout,
        run_meta: %{
          pairs_per_matchup: pairs_per_matchup,
          base_seed: base_seed,
          max_turns: max_turns,
          max_steps: max_steps,
          card_store_digest: store_digest,
          git_rev: git_rev
        }
      )

    summarize_arena(jobs, jobs_by_id, ledger_out)
  end

  @doc "Exact two-sided binomial sign test p-value for `ahead` vs `behind` decisive pairs."
  def exact_sign_p(ahead, behind) do
    min(1.0, 2 * one_sided_sign_p(max(ahead, behind), min(ahead, behind)))
  end

  @doc "Probability of at least this many ahead pairs under a fair coin, excluding ties."
  def one_sided_sign_p(ahead, behind) do
    n = ahead + behind
    # Sum C(n, 0)..C(n, behind) with integer arithmetic.
    {_, tail} =
      Enum.reduce(1..behind//1, {1, 1}, fn i, {term, sum} ->
        next = div(term * (n - i + 1), i)
        {next, sum + next}
      end)

    # Scale both integers before float conversion. 2^1024 would overflow.
    shift = max(n - 1023, 0)
    Bitwise.bsr(tail, shift) / Integer.pow(2, n - shift)
  end

  # --- Search-Capable Session + Auto Driver ---

  defp play_with_search(store, decks, seats, opts) do
    seed = Keyword.get(opts, :seed, 1)
    max_steps = Keyword.get(opts, :max_steps, 2000)
    max_turns = Keyword.get(opts, :max_turns, 60)
    order = Keyword.get_lazy(opts, :turn_order, fn -> Enum.sort(Map.keys(decks)) end)
    on_attempt = Keyword.get(opts, :on_attempt)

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
          {pid, {:search, rt, sopts}}

        {pid, {mod, pctx}} ->
          {pid, {:policy, mod, Map.put_new(pctx, :card_store, store)}}
      end)

    session0 = Session.new(on_attempt: on_attempt)

    acc = %{
      seed: seed,
      turn_order: order,
      store: store,
      policies: init_policies,
      max_steps: max_steps,
      max_turns: max_turns,
      steps: 0,
      steps_this_turn: 0,
      decision_seq: 0,
      recent_events: Map.new(order, &{&1, []}),
      prompt_retries: 0,
      attempts_rev: [],
      action_log_rev: [],
      findings_rev: [],
      search_stats: %{
        decisions_searched: 0,
        decisions_unsearched: 0,
        unsearched_reasons: %{},
        worlds_failed: 0,
        world_failure_reasons: %{},
        rollout_errors: 0
      }
    }

    case Engine.new_game(spec) do
      {:awaiting_input, _, _, state, evs} ->
        loop(state, session0, record_events(acc, nil, state, evs))

      {:ok, state, evs} ->
        loop(state, session0, record_events(acc, nil, state, evs))

      {:error, reason} ->
        finalize(acc, :crashed, {:new_game_error, reason}, 0)
    end
  end

  defp loop(%{status: :finished, outcome: outcome, turn_number: t}, _session, acc) do
    finalize(acc, :finished, outcome, t)
  end

  defp loop(%{turn_number: t}, _session, %{max_turns: mt} = acc) when t > mt do
    finalize(acc, :turn_limit, nil, t)
  end

  defp loop(%{turn_number: t}, _session, %{steps: s, max_steps: ms} = acc) when s >= ms do
    finalize(acc, :step_limit, nil, t)
  end

  defp loop(g, session, acc) do
    remaining = max(1, acc.max_steps - acc.steps)

    {stop, session2} =
      Auto.advance(g, session,
        card_store: acc.store,
        max_steps: remaining,
        smart_pass?: false
      )

    case stop do
      {:finished, next_g, attempts, evs} ->
        acc2 = absorb_auto(acc, g, next_g, attempts, evs)
        finalize(acc2, :finished, next_g.outcome, next_g.turn_number)

      {:decision_needed, d, next_g, attempts, evs} ->
        acc2 = absorb_auto(acc, g, next_g, attempts, evs)

        cond do
          next_g.turn_number > acc2.max_turns ->
            finalize(acc2, :turn_limit, nil, next_g.turn_number)

          acc2.steps >= acc2.max_steps ->
            finalize(acc2, :step_limit, nil, next_g.turn_number)

          true ->
            handle_decision(next_g, d, session2, acc2)
        end

      {:stalled, :step_limit, next_g, attempts, evs} ->
        acc2 = absorb_auto(acc, g, next_g, attempts, evs)
        finalize(acc2, :step_limit, nil, next_g.turn_number)

      {:stalled, reason, next_g, attempts, evs} ->
        acc2 = absorb_auto(acc, g, next_g, attempts, evs)
        finalize(acc2, :stalled, reason, next_g.turn_number)

      {:crashed, reason, next_g, attempts, evs} ->
        acc2 =
          absorb_auto(acc, g, next_g, attempts, evs)
          |> add_crash_finding(List.last(attempts), next_g.turn_number)

        finalize(acc2, :crashed, reason, next_g.turn_number)
    end
  end

  defp handle_decision(g, %{kind: :priority, player_id: p} = d, session, acc) do
    view = Projection.for_player(g, p)
    recent = acc.recent_events[p] || []
    dec_ref = acc.decision_seq + 1
    {action, acc} = pick_priority_action(g, p, view, d.legal_actions, recent, acc)
    acc = %{acc | decision_seq: dec_ref}
    confirmed? = Attempt.confirmed?(action, d.legal_actions, d)

    {result, rec, session2} =
      Session.run(session, g, p, action,
        card_store: acc.store,
        decision_ref: dec_ref,
        source: :policy,
        confirmed_legal?: confirmed?
      )

    acc = push_attempt(acc, rec)

    case result do
      {:ok, next, evs} ->
        acc =
          if confirmed? and match?({:cancelled, _}, rec.outcome) do
            add_finding(
              acc,
              :confirmed_legal_action_cancelled,
              rec.step_before,
              g.turn_number,
              "Confirmed legal priority action cancelled",
              %{player: p, action: action}
            )
          else
            acc
          end

        loop(next, session2, advance_after_ok(acc, g, next, evs))

      {:error, reason} ->
        acc =
          if confirmed? do
            add_finding(
              acc,
              :confirmed_legal_action_rejected,
              rec.step_before,
              g.turn_number,
              "Confirmed legal priority action rejected: #{inspect(reason)}",
              %{player: p, action: action, reason: reason}
            )
          else
            acc
          end

        if action != :pass_priority and :pass_priority in d.legal_actions do
          {fb_res, fb_rec, session3} =
            Session.run(session2, g, p, :pass_priority,
              card_store: acc.store,
              decision_ref: dec_ref,
              source: :fallback,
              confirmed_legal?: true
            )

          acc = push_attempt(acc, fb_rec)

          case fb_res do
            {:ok, next, evs} ->
              loop(next, session3, advance_after_ok(acc, g, next, evs))

            {:error, fb_reason} ->
              finalize(acc, :stalled, fb_reason, g.turn_number)

            {:crash, _, _} ->
              acc = add_crash_finding(acc, fb_rec, g.turn_number)
              finalize(acc, :crashed, fb_rec.outcome, g.turn_number)
          end
        else
          finalize(acc, :stalled, {:action_rejected, action, reason}, g.turn_number)
        end

      {:crash, _, _} ->
        acc = add_crash_finding(acc, rec, g.turn_number)
        finalize(acc, :crashed, rec.outcome, g.turn_number)
    end
  end

  defp handle_decision(g, %{kind: :prompt, player_id: p} = d, session, acc) do
    prompt = g.pending_prompt
    view = Projection.for_player(g, p)
    proj_prompt = Map.put(d.prompt, :choice_spec, d.prompt_spec[:choice_spec])
    recent = acc.recent_events[p] || []
    dec_ref = acc.decision_seq + 1
    {answer, acc} = pick_prompt_answer(g, p, view, proj_prompt, recent, acc)
    acc = %{acc | decision_seq: dec_ref}

    if prompt.kind == :pay_optional_cost and answer == true do
      {result, rec, session2} =
        Session.run(session, g, p, :auto_pay_optional,
          card_store: acc.store,
          decision_ref: dec_ref,
          source: :auto_pay
        )

      acc = push_attempt(acc, rec)

      case result do
        {:ok, next, evs} ->
          loop(next, session2, advance_after_ok(acc, g, next, evs))

        {:error, _} ->
          try_prompt_answers(g, p, prompt.id, [true, false], session2, acc, dec_ref, 1)

        {:crash, _, _} ->
          acc = add_crash_finding(acc, rec, g.turn_number)
          finalize(acc, :crashed, rec.outcome, g.turn_number)
      end
    else
      fallbacks = build_fallback_answers(view, proj_prompt, prompt, acc.store)

      cands =
        [answer | fallbacks]
        |> Enum.uniq()
        |> Enum.reject(&MapSet.member?(session.cancelled, {:respond, prompt.id, &1}))

      try_prompt_answers(g, p, prompt.id, cands, session, acc, dec_ref, 0)
    end
  end

  defp try_prompt_answers(g, _p, _id, [], _session, acc, _dec_ref, _tries) do
    finalize(acc, :stalled, :prompt_rejected, g.turn_number)
  end

  defp try_prompt_answers(g, p, id, [ans | rest], session, acc, dec_ref, tries) do
    source = if tries == 0, do: :policy, else: :fallback

    {result, rec, session2} =
      Session.run(session, g, p, {:respond, id, ans},
        card_store: acc.store,
        decision_ref: dec_ref,
        source: source
      )

    acc = push_attempt(acc, rec)

    case result do
      {:ok, next, evs} ->
        acc2 =
          if tries > 0,
            do: %{acc | prompt_retries: acc.prompt_retries + 1},
            else: acc

        loop(next, session2, advance_after_ok(acc2, g, next, evs))

      {:error, _} ->
        try_prompt_answers(g, p, id, rest, session2, acc, dec_ref, tries + 1)

      {:crash, _, _} ->
        acc = add_crash_finding(acc, rec, g.turn_number)
        finalize(acc, :crashed, rec.outcome, g.turn_number)
    end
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

      {:search, rt, sopts} ->
        actions =
          Enum.reject(legal, &(&1 == :concede or match?({:activate_mana_ability, _, _}, &1)))

        {action, acc} =
          case actions do
            [only] ->
              {only, acc}

            _ ->
              state = State.build(view, recent, acc.store)
              req = %{state: state, kind: :priority, source: nil, assigned: %{}, actions: actions}
              prior_logits = Runtime.predict_logits(rt, req)
              prior_probs = Ranker.softmax(prior_logits)

              if acc.steps_this_turn < 16 and Search.contested?(req, prior_probs, sopts) do
                world_fn = fn w -> World.sample_safe(g, p, {acc.seed, acc.steps, w}) end

                res =
                  Search.search_decision(
                    rt,
                    world_fn,
                    req,
                    fn a, _w -> a end,
                    acc.store,
                    Keyword.put(sopts, :prior_logits, prior_logits)
                  )

                {Enum.fetch!(actions, res.selected), record_search_stats(acc, res)}
              else
                top = Enum.max(prior_probs)
                {Enum.fetch!(actions, Enum.find_index(prior_probs, &(&1 == top))), acc}
              end
          end

        {action, acc}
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

      {:search, rt, sopts} ->
        world_fn = fn w -> World.sample_safe(g, p, {acc.seed, acc.steps, w}) end

        {ans, acc} =
          cond do
            proj_prompt.kind in [:declare_attackers, :declare_blockers] ->
              mode = if proj_prompt.kind == :declare_attackers, do: :attack, else: :block
              st = State.build(view, recent, acc.store)

              res =
                Search.search_combat_plan_with_stats(
                  rt,
                  world_fn,
                  view,
                  proj_prompt,
                  st,
                  mode,
                  acc.store,
                  sopts
                )

              {res.plan, record_search_stats(acc, res)}

            proj_prompt.kind in [:choose_targets, :choose_modes] ->
              {Native, nctx} = Runtime.seat(rt, track_sickness?: false)
              nctx = Map.put(nctx, :card_store, acc.store)

              case Native.Choices.choices(proj_prompt) do
                [_ | _] = cands when length(cands) >= 2 ->
                  st = State.build(view, recent, acc.store)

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

                    {Enum.fetch!(cands, res.selected), record_search_stats(acc, res)}
                  else
                    top = Enum.max(prior_probs)
                    {Enum.fetch!(cands, Enum.find_index(prior_probs, &(&1 == top))), acc}
                  end

                _ ->
                  {elem(Native.answer_prompt(view, proj_prompt, recent, nctx), 0), acc}
              end

            true ->
              {Native, nctx} = Runtime.seat(rt, track_sickness?: false)
              nctx = Map.put(nctx, :card_store, acc.store)
              {elem(Native.answer_prompt(view, proj_prompt, recent, nctx), 0), acc}
          end

        {ans, acc}
    end
  end

  defp absorb_auto(acc, before_g, after_g, attempts, evs) do
    acc2 = Enum.reduce(attempts, acc, &push_attempt(&2, &1))
    completed = Enum.count(attempts, &completed_outcome?(&1.outcome))

    steps_this_turn =
      if after_g.turn_number == before_g.turn_number,
        do: acc2.steps_this_turn + completed,
        else: 0

    %{acc2 | steps: acc2.steps + completed, steps_this_turn: steps_this_turn}
    |> record_events(before_g, after_g, evs)
  end

  defp advance_after_ok(acc, before_g, after_g, evs) do
    steps_this_turn =
      if after_g.turn_number == before_g.turn_number, do: acc.steps_this_turn + 1, else: 0

    %{acc | steps: acc.steps + 1, steps_this_turn: steps_this_turn}
    |> record_events(before_g, after_g, evs)
  end

  defp push_attempt(acc, rec) do
    action_log_rev =
      if completed_outcome?(rec.outcome),
        do: [{rec.player_id, rec.action} | acc.action_log_rev],
        else: acc.action_log_rev

    %{acc | attempts_rev: [rec | acc.attempts_rev], action_log_rev: action_log_rev}
  end

  defp completed_outcome?(:ok), do: true
  defp completed_outcome?({:cancelled, _}), do: true
  defp completed_outcome?(_), do: false

  defp add_finding(acc, kind, step, turn, detail, meta) do
    f = %{kind: kind, step: step, turn: turn, detail: detail, meta: meta}
    %{acc | findings_rev: [f | acc.findings_rev]}
  end

  defp add_crash_finding(
         acc,
         %{action: action, player_id: pid, step_before: step, outcome: {:crash, ex, _}},
         turn
       ) do
    kind = Attempt.crash_kind(action)

    add_finding(acc, kind, step, turn, "Engine/planner crash: #{inspect(ex)}", %{
      player: pid,
      action: action,
      exception: ex
    })
  end

  defp add_crash_finding(acc, _, _), do: acc

  defp record_search_stats(acc, res) do
    st = acc.search_stats

    next =
      %{
        st
        | decisions_searched:
            st.decisions_searched + if(Map.get(res, :searched?, false), do: 1, else: 0),
          decisions_unsearched:
            st.decisions_unsearched + if(Map.get(res, :searched?, false), do: 0, else: 1),
          unsearched_reasons:
            case Map.get(res, :unsearched_reason) do
              nil -> st.unsearched_reasons
              reason -> Map.update(st.unsearched_reasons, reason, 1, &(&1 + 1))
            end,
          worlds_failed: st.worlds_failed + Map.get(res, :worlds_failed, 0),
          world_failure_reasons:
            Map.merge(
              st.world_failure_reasons,
              Map.get(res, :world_failure_reasons, %{}),
              fn _, a, b -> a + b end
            ),
          rollout_errors: st.rollout_errors + Map.get(res, :rollout_errors, 0)
      }

    %{acc | search_stats: next}
  end

  defp finalize(acc, status, outcome, turns) do
    %{
      seed: acc.seed,
      turn_order: acc.turn_order,
      status: status,
      outcome: outcome,
      turns: turns,
      steps: acc.steps,
      prompt_retries: acc.prompt_retries,
      search_stats: acc.search_stats,
      attempts: Enum.reverse(acc.attempts_rev),
      action_log: Enum.reverse(acc.action_log_rev),
      findings: Enum.reverse(acc.findings_rev),
      audit_flags: [],
      transcript: [],
      card_store_digest: CardStore.snapshot_digest(acc.store)
    }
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

  defp deserialize_arena_result(m) do
    status =
      case m["status"] do
        s when is_binary(s) -> String.to_atom(s)
        s when is_atom(s) and not is_nil(s) -> s
        _ -> :unknown
      end

    pts =
      if status == :finished and is_number(m["pts"]),
        do: m["pts"] * 1.0,
        else: nil

    outcome =
      case {status, m["outcome"], pts} do
        {:finished, "win", _} -> :win
        {:finished, "loss", _} -> :loss
        {:finished, "draw", _} -> :draw
        {:finished, nil, p} when p == 1.0 -> :win
        {:finished, nil, p} when p == 0.0 -> :loss
        {:finished, nil, p} when p == 0.5 -> :draw
        _ -> nil
      end

    reason =
      case {status, m["reason"]} do
        {:finished, _} -> nil
        {s, nil} -> "resumed #{s} game from ledger"
        {_, r} -> r
      end

    %{
      id: m["id"],
      seed: m["seed"],
      side: String.to_atom(m["side"]),
      pts: pts,
      status: status,
      outcome: outcome,
      reason: reason,
      turns: m["turns"],
      findings_count: m["findings_count"] || 0,
      worlds_failed: m["worlds_failed"] || 0,
      unsearched: m["unsearched"] || 0,
      rollout_errors: m["rollout_errors"] || 0
    }
  end

  defp format_game_failure(g, reason) do
    finding_kinds =
      g
      |> Map.get(:findings, [])
      |> Enum.map(& &1.kind)
      |> Enum.uniq()

    case finding_kinds do
      [] -> inspect(reason, limit: 10)
      kinds -> "#{inspect(reason, limit: 10)} (findings: #{inspect(kinds)})"
    end
  end

  defp classify_failure_status(%{status: status, reason: reason}) when is_binary(reason) do
    cond do
      String.starts_with?(reason, "{:crashed,") -> :crashed
      String.starts_with?(reason, "{:stalled,") -> :stalled
      true -> status
    end
  end

  defp classify_failure_status(%{status: status}), do: status

  defp summarize_arena(jobs, jobs_by_id, ledger_out) do
    results = ledger_out.results

    finished =
      Enum.filter(results, fn r ->
        r.status == :finished and r.outcome in [:win, :loss, :draw]
      end)

    cutoff_rows = Enum.filter(results, &(&1.status in [:turn_limit, :step_limit]))

    legacy_failed_rows =
      Enum.filter(results, fn r ->
        r.status not in [:finished, :turn_limit, :step_limit] or
          (r.status == :finished and r.outcome not in [:win, :loss, :draw])
      end)

    enriched_ledger_failures =
      Enum.map(ledger_out.failures, fn f ->
        job = Map.fetch!(jobs_by_id, f.game_id)
        game_status = classify_failure_status(f)

        Map.merge(f, %{
          matchup_id: job.matchup_id,
          seed: job.seed,
          side: job.side,
          game_status: game_status
        })
      end)

    legacy_failures =
      Enum.map(legacy_failed_rows, fn r ->
        gid =
          Enum.find_value(jobs, fn j ->
            if j.matchup_id == r.id and j.seed == r.seed and j.side == r.side, do: j.game_id
          end)

        %{
          game_id: gid || "#{r.id}-#{r.seed}-#{r.side}",
          attempt_id: nil,
          matchup_id: r.id,
          seed: r.seed,
          side: r.side,
          status: r.status,
          game_status: r.status,
          reason: r.reason || "incomplete game (#{r.status})",
          elapsed_ms: 0
        }
      end)

    all_failures = enriched_ledger_failures ++ legacy_failures

    wins = Enum.count(finished, &(&1.outcome == :win))
    losses = Enum.count(finished, &(&1.outcome == :loss))
    draws = Enum.count(finished, &(&1.outcome == :draw))
    total = length(finished)
    pts = wins + 0.5 * draws

    crashed = Enum.count(all_failures, &(&1.game_status == :crashed))
    stalled = Enum.count(all_failures, &(&1.game_status == :stalled))
    turn_limit = Enum.count(cutoff_rows, &(&1.status == :turn_limit))
    step_limit = Enum.count(cutoff_rows, &(&1.status == :step_limit))
    cutoff = length(cutoff_rows)
    games_failed = length(all_failures)

    finished_by_pair = Enum.group_by(finished, &{&1.id, &1.seed})
    scheduled_pairs = jobs |> Enum.map(&{&1.matchup_id, &1.seed}) |> Enum.uniq()

    pair_scores =
      for {{id, seed}, [a, b]} <- finished_by_pair,
          do: %{id: id, seed: seed, points: a.pts + b.pts}

    ahead = Enum.count(pair_scores, &(&1.points > 1))
    behind = Enum.count(pair_scores, &(&1.points < 1))
    tied = length(pair_scores) - ahead - behind
    incomplete_pairs = length(scheduled_pairs) - length(pair_scores)

    finished_by_m = Enum.group_by(finished, & &1.id)
    cutoff_by_m = Enum.group_by(cutoff_rows, & &1.id)
    fail_by_m = Enum.group_by(all_failures, & &1.matchup_id)
    matchup_ids = jobs |> Enum.map(& &1.matchup_id) |> Enum.uniq()

    by_matchup =
      Map.new(matchup_ids, fn id ->
        rs = Map.get(finished_by_m, id, [])
        cs = Map.get(cutoff_by_m, id, [])
        fs = Map.get(fail_by_m, id, [])
        w = Enum.count(rs, &(&1.outcome == :win))
        l = Enum.count(rs, &(&1.outcome == :loss))
        d = Enum.count(rs, &(&1.outcome == :draw))
        n = length(rs)
        m_crashed = Enum.count(fs, &(&1.game_status == :crashed))
        m_stalled = Enum.count(fs, &(&1.game_status == :stalled))

        {id,
         %{
           games: n,
           wins: w,
           losses: l,
           draws: d,
           crashed: m_crashed,
           stalled: m_stalled,
           cutoff: length(cs),
           failed: length(fs),
           score_pct: if(n > 0, do: Float.round((w + 0.5 * d) * 100 / n, 1), else: nil)
         }}
      end)

    cutoff_games =
      Enum.map(cutoff_rows, fn r ->
        %{
          matchup_id: r.id,
          seed: r.seed,
          side: r.side,
          status: r.status,
          turns: r.turns,
          reason: r.reason
        }
      end)

    ledger_summary =
      ledger_out.summary
      |> Map.put(:games_ok, total)
      |> Map.put(:games_failed, games_failed)
      |> Map.put(:games_cutoff, cutoff)

    %{
      games: total,
      games_scheduled: length(jobs),
      wins: wins,
      losses: losses,
      draws: draws,
      crashed: crashed,
      stalled: stalled,
      turn_limit: turn_limit,
      step_limit: step_limit,
      cutoff: cutoff,
      games_failed: games_failed,
      score_pct: if(total > 0, do: Float.round(pts * 100 / total, 2), else: nil),
      pair_scores: pair_scores,
      pairs_ahead: ahead,
      pairs_behind: behind,
      pairs_tied: tied,
      pairs_incomplete: incomplete_pairs,
      exact_p: Float.round(exact_sign_p(ahead, behind), 5),
      by_matchup: by_matchup,
      cutoff_games: cutoff_games,
      failures: all_failures,
      worlds_failed: Enum.sum_by(results, &Map.get(&1, :worlds_failed, 0)),
      unsearched: Enum.sum_by(results, &Map.get(&1, :unsearched, 0)),
      rollout_errors: Enum.sum_by(results, &Map.get(&1, :rollout_errors, 0)),
      ledger: ledger_summary
    }
  end
end

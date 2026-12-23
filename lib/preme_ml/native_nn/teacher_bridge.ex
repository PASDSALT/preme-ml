defmodule PremeMl.NativeNN.TeacherBridge do
  @moduledoc """
  Converts verified `PremeAgents.Replay` `.json.gz` files (such as `data/runs/gemini-v18/`)
  into clean `PremeMl.Native` v2 training examples `(request, probabilities, selected,
  value_target, step_subcount)` at `$0` API cost.

  Safeguards:
    * Replays each game through `PremeAgents.play/3` using each seat's recorded
      backend (`:heuristic` for heuristic seats, `:local` for model seats) with
      strict alignment checks (matching viewer, kind, questions, observation,
      metric, and recorded answer key/boolean — discarding the entire game on
      divergence).
    * Matches choice answers strictly by `chosen_key` (including inside
      `sub_decisions`) and reads full distributions from `choice_probabilities`
      via `PremeMl.NativeNN.TeacherBridge.choice_probabilities/2` — never falling back to
      display labels or the 8-item display shortlist.
    * Handles `metric: :yes_no` directly from recorded `yes_answer` / `yes_prob`
      (`:mulligan`, `:confirm_may`, `:choose_kicker`, `:choose_buyback`,
      `:pay_optional_cost`).
    * Decomposes joint combat distributions (`:attackers`, `:blockers`) into `Native`
      sequential per-creature steps via exact chain-rule conditionals
      `P(a_i | assigned_{<i})`.
    * Splits strictly by deal `(matchup_id, seed)` via `PremeMl.NativeNN.TeacherBridge.split_for_deal/3`,
      so mirrored games of the same deal (even across different folders) always land
      on the same side of `:train` vs `:val`.
  """

  alias PremeMl.RecordingGate
  alias PremeMl.Native.State

  @doc """
  Deterministic deal-level split (`:train` or `:val`) keyed strictly by
  `(matchup_id, seed)` so both mirrored games of a deal (and any duplicate runs
  of the same deal across folders) always land on the same side.
  """
  def split_for_deal(matchup_id, seed, val_mod \\ 10)
      when is_integer(val_mod) and val_mod > 0 do
    if :erlang.phash2({matchup_id, seed}, val_mod) == 0, do: :val, else: :train
  end

  @doc """
  Recover probabilities by option key from `choice_probabilities` using the
  original indexed engine items. Handles duplicate display labels and decisions
  with more than 8 options. Refuses partial, malformed, negative, or zero-sum maps.
  """
  def choice_probabilities(items, probs) when is_list(items) and is_map(probs) do
    keys = Enum.map(items, &elem(&1, 0))

    if length(items) > 1 and
         length(Enum.uniq(keys)) == length(items) and
         map_size(probs) == length(items) and
         Enum.all?(keys, fn k ->
           p = Map.get(probs, k)
           is_number(p) and p >= 0 and p <= 1
         end) and
         Enum.sum(Map.values(probs)) > 0 do
      {:ok, Map.take(probs, keys)}
    else
      :ambiguous
    end
  end

  def choice_probabilities(_, _), do: :ambiguous

  @doc """
  Extracts native v2 training & validation rows from a list of `.json.gz` replay
  paths using a loaded `suite.etf` (`{matches, setup}`).

  Options:
    * `:teachers` — list of allowed backend atoms/strings (default `[:gemini, :jev, "gemini", "jev"]`,
      or `:all`)
    * `:max_concurrency` — parallel replay workers (default `6`)
    * `:max_replays` — optional cap (default `:all`)
    * `:include_substituted?` — include decisions flagged `substituted?: true` or
      with non-nil `recovery` metadata (default `false`, excluding substituted
      decisions from imitation labels by default)
    * `:val_mod` — hash modulo for validation split (default `10`)
  """
  def extract_replays(paths, {matches, setup}, opts \\ []) when is_list(paths) do
    teachers = Keyword.get(opts, :teachers, :all)
    concurrency = Keyword.get(opts, :max_concurrency, 6)
    max_replays = Keyword.get(opts, :max_replays, :all)
    include_substituted? = Keyword.get(opts, :include_substituted?, false)
    val_mod = Keyword.get(opts, :val_mod, 10)
    log? = Keyword.get(opts, :log?, true)
    timeout_ms = Keyword.get(opts, :timeout_ms, 180_000)

    digest = Preme.CardStore.snapshot_digest(setup[:card_store])

    selected_paths =
      paths
      |> Enum.sort()
      |> then(fn ps -> if is_integer(max_replays), do: Enum.take(ps, max_replays), else: ps end)

    results =
      selected_paths
      |> Task.async_stream(
        fn path ->
          extract_one(path, matches, setup, teachers, include_substituted?, digest, val_mod)
        end,
        max_concurrency: concurrency,
        timeout: timeout_ms,
        on_timeout: :kill_task
      )
      |> Enum.reduce(
        %{
          gate_version: RecordingGate.receipt_version(),
          sources: [],
          games_total: 0,
          games_complete: 0,
          train_rows: [],
          val_rows: [],
          status_counts: %{},
          stats: empty_bridge_stats()
        },
        fn
          {:ok, {:ok, split, status, rows, game_stats}}, acc ->
            {source, game_stats} = Map.pop(game_stats, :source)

            acc =
              if status == :complete,
                do: Map.update!(acc, :sources, &[source | &1]),
                else: acc

            rk = if split == :val, do: :val_rows, else: :train_rows

            acc
            |> Map.update!(:games_total, &(&1 + 1))
            |> Map.update!(:games_complete, &(&1 + if(status == :complete, do: 1, else: 0)))
            |> Map.update!(rk, &(rows ++ &1))
            |> Map.update!(:status_counts, &Map.update(&1, status, 1, fn c -> c + 1 end))
            |> Map.update!(:stats, &merge_bridge_stats(&1, game_stats))

          {:exit, reason}, acc ->
            acc
            |> Map.update!(:games_total, &(&1 + 1))
            |> Map.update!(
              :status_counts,
              &Map.update(&1, {:task_exit, reason}, 1, fn c -> c + 1 end)
            )
        end
      )

    if length(results.sources) != results.games_complete,
      do: raise(ArgumentError, "bridge lost a replay source")

    results = Map.put(results, :skipped, results.stats.skipped)

    if log? do
      IO.puts(format_bridge_stats(results))
    end

    results
  end

  @doc "Formats TeacherBridge extraction counts and skip reasons."
  def format_bridge_stats(results) do
    st = results.stats
    rej_games = results.games_total - results.games_complete
    known_rej = Map.get(st, :rejected_games_with_decision_count, 0)

    rej_part =
      cond do
        rej_games == 0 or known_rej == 0 ->
          ""

        known_rej == rej_games ->
          " | rejected_decisions=#{st.rejected_decisions}"

        true ->
          " | rejected_decisions>=#{st.rejected_decisions} (#{known_rej}/#{rej_games} games)"
      end

    "[TeacherBridge] games=#{results.games_total} complete=#{results.games_complete} | " <>
      "train_rows=#{length(results.train_rows)} val_rows=#{length(results.val_rows)} | " <>
      "decisions=#{st.decisions_total} (used=#{st.used_decisions}, rows=#{st.rows_emitted}) | " <>
      "skipped={#{format_reason_counts(st.skipped)}}#{rej_part} | " <>
      "status=#{inspect(results.status_counts)}"
  end

  defp empty_bridge_stats do
    %{
      decisions_total: 0,
      used_decisions: 0,
      skipped: %{},
      steps_total: 0,
      used_steps: 0,
      skipped_steps: %{},
      rows_emitted: 0,
      rejected_decisions: 0,
      rejected_games_with_decision_count: 0
    }
  end

  defp merge_bridge_stats(a, b) do
    %{
      decisions_total: a.decisions_total + b.decisions_total,
      used_decisions: a.used_decisions + b.used_decisions,
      skipped: Map.merge(a.skipped, b.skipped, fn _k, v1, v2 -> v1 + v2 end),
      steps_total: a.steps_total + b.steps_total,
      used_steps: a.used_steps + b.used_steps,
      skipped_steps: Map.merge(a.skipped_steps, b.skipped_steps, fn _k, v1, v2 -> v1 + v2 end),
      rows_emitted: a.rows_emitted + b.rows_emitted,
      rejected_decisions: a.rejected_decisions + b.rejected_decisions,
      rejected_games_with_decision_count:
        Map.get(a, :rejected_games_with_decision_count, 0) +
          Map.get(b, :rejected_games_with_decision_count, 0)
    }
  end

  defp format_reason_counts(counts) when map_size(counts) == 0, do: "none"

  defp format_reason_counts(counts) do
    counts
    |> Enum.sort_by(fn {k, _v} -> inspect(k) end)
    |> Enum.map_join(", ", fn {k, v} ->
      label = if is_atom(k), do: Atom.to_string(k), else: inspect(k)
      "#{label}: #{v}"
    end)
  end

  @doc """
  Decomposes a joint combat distribution (`plan_probs = [{plan_map, prob}, ...]`)
  and `chosen_plan` into `Native` sequential per-creature rows via exact
  chain-rule conditionals `P(a_i | assigned_{<i})`.

  Automatically restores symmetry when `PremeAgents.CoordinatedDecision`
  collapsed identical creatures into one representative plan so symmetric
  creatures never receive contradictory labels.
  """
  def decompose_joint_combat(state, kind, candidates, plan_probs, chosen_plan, value_target)
      when kind in [:declare_attackers, :declare_blockers] and is_list(candidates) do
    plan_probs = symmetrize_deduped_plans(state, candidates, plan_probs)

    # Collect all observed legal choices per candidate across the legal plans
    targets_by_cand =
      Enum.reduce(plan_probs, %{}, fn {plan, _p}, acc ->
        Enum.reduce(candidates, acc, fn cid, m ->
          val = Map.get(plan, cid)
          Map.update(m, cid, MapSet.new([val]), &MapSet.put(&1, val))
        end)
      end)

    {emitted_rev, _prefix_cands, _assigned} =
      Enum.reduce_while(candidates, {[], [], %{}}, fn cid, {acc, prefix, assigned} ->
        consistent =
          Enum.filter(plan_probs, fn {plan, _p} ->
            Enum.all?(prefix, fn pc -> Map.get(plan, pc) == Map.get(assigned, pc) end)
          end)

        mass = Enum.sum_by(consistent, &elem(&1, 1))
        chosen_val = Map.get(chosen_plan, cid)

        if mass < 1.0e-6 do
          {:halt, {acc, prefix, assigned}}
        else
          raw_choices =
            targets_by_cand
            |> Map.get(cid, MapSet.new([nil]))
            |> MapSet.put(chosen_val)
            |> MapSet.to_list()
            |> Enum.sort_by(fn
              nil -> {0, nil}
              other -> {1, other}
            end)

          next_assigned =
            if is_nil(chosen_val), do: assigned, else: Map.put(assigned, cid, chosen_val)

          if length(raw_choices) < 2 do
            {:cont, {acc, [cid | prefix], next_assigned}}
          else
            probs =
              Enum.map(raw_choices, fn a ->
                p =
                  consistent
                  |> Enum.filter(fn {plan, _} -> Map.get(plan, cid) == a end)
                  |> Enum.sum_by(&elem(&1, 1))

                p / mass
              end)

            z = Enum.sum(probs)
            probs = if z > 0, do: Enum.map(probs, &(&1 / z)), else: uniform(length(raw_choices))
            sel = Enum.find_index(raw_choices, &(&1 === chosen_val)) || 0

            req = %{
              state: state,
              kind: kind,
              source: cid,
              assigned: assigned,
              actions: raw_choices
            }

            row = %{
              request: req,
              selected: sel,
              answer: Enum.fetch!(raw_choices, sel),
              probabilities: probs,
              value_target: value_target,
              step_subcount: 1
            }

            {:cont, {[row | acc], [cid | prefix], next_assigned}}
          end
        end
      end)

    rows = Enum.reverse(emitted_rev)
    subcount = max(1, length(rows))
    Enum.map(rows, &%{&1 | step_subcount: subcount})
  end

  defp symmetrize_deduped_plans(state, candidates, plan_probs) do
    nodes = state[:nodes] || %{}

    sym_groups =
      candidates
      |> Enum.group_by(fn cid ->
        case Map.get(nodes, cid) do
          nil -> {:unique, cid}
          n -> Map.drop(n, [:position])
        end
      end)
      |> Map.values()
      |> Enum.filter(&(length(&1) >= 2))

    if sym_groups == [] do
      plan_probs
    else
      existing = MapSet.new(plan_probs, &elem(&1, 0))

      plan_probs
      |> Enum.reduce(%{}, fn {plan, prob}, acc ->
        orbit = plan_symmetry_orbit(plan, sym_groups, 24)

        expanded =
          if length(orbit) > 1 and
               Enum.all?(orbit, fn p2 -> p2 == plan or not MapSet.member?(existing, p2) end) do
            share = prob / length(orbit)
            Enum.map(orbit, &{&1, share})
          else
            [{plan, prob}]
          end

        Enum.reduce(expanded, acc, fn {p2, pr}, m ->
          Map.update(m, p2, pr, &(&1 + pr))
        end)
      end)
      |> Map.to_list()
    end
  end

  defp plan_symmetry_orbit(plan, sym_groups, cap) do
    Enum.reduce(sym_groups, [plan], fn group, acc ->
      if length(acc) >= cap do
        acc
      else
        Enum.flat_map(acc, fn p ->
          vals = Enum.map(group, &Map.get(p, &1))

          if length(Enum.uniq(vals)) <= 1 do
            [p]
          else
            vals
            |> unique_permutations(max(1, div(cap, max(1, length(acc)))))
            |> Enum.map(fn perm ->
              Enum.zip(group, perm)
              |> Enum.reduce(p, fn {cid, v}, pm ->
                if is_nil(v), do: Map.delete(pm, cid), else: Map.put(pm, cid, v)
              end)
            end)
          end
        end)
        |> Enum.uniq()
        |> Enum.take(cap)
      end
    end)
  end

  defp unique_permutations([], _cap), do: [[]]
  defp unique_permutations([x], _cap), do: [[x]]

  defp unique_permutations(list, cap) do
    list
    |> Enum.uniq()
    |> Enum.reduce_while([], fn elem, acc ->
      rest = List.delete(list, elem)
      rem_cap = cap - length(acc)

      if rem_cap <= 0 do
        {:halt, acc}
      else
        sub = Enum.map(unique_permutations(rest, rem_cap), &[elem | &1])
        {:cont, acc ++ Enum.take(sub, rem_cap)}
      end
    end)
  end

  # --- Single Replay Recovery ---

  defp extract_one(path, matches, setup, teachers, include_substituted?, digest, val_mod) do
    case RecordingGate.load_source(path, digest) do
      {:ok, r, source} ->
        split = split_for_deal(r.matchup_id, r.seed, val_mod)
        winner = get_in(r, [:result, :winner_player_id])
        outcome = get_in(r, [:result, :outcome])
        total_decs = Enum.count(Map.get(r, :beats, []), &is_map(Map.get(&1, :decision)))

        if outcome not in [:win, "win"] or not is_binary(winner) do
          {:ok, split, :non_decisive, [], rejected_bridge_stats(total_decs)}
        else
          matched =
            Enum.find(matches, fn {mid, _, _} -> mid == r.matchup_id end) ||
              (
                m_idx = div(r.seed - 31_000_000, 1000)
                if m_idx >= 0, do: Enum.at(matches, m_idx), else: nil
              )

          case matched do
            {_mid, d1, d2} ->
              {:ok, ^split, status, rows, stats} =
                replay_game(split, r, d1, d2, setup, winner, teachers, include_substituted?)

              {:ok, split, status, rows, Map.put(stats, :source, source)}

            _ ->
              {:ok, split, :unknown_matchup, [], rejected_bridge_stats(total_decs)}
          end
        end

      {:error, reason} ->
        {:ok, :train, {:verification_failed, reason}, [], empty_bridge_stats()}
    end
  end

  defp replay_game(split, %{unrecorded_options: [{seat, option} | _]} = r, _, _, _, _, _, _) do
    {:ok, split, {:unrecorded_option, seat, option}, [],
     rejected_bridge_stats(Enum.count(r.beats, &is_map(&1.decision)))}
  end

  defp replay_game(split, r, d1, d2, setup, winner, teachers, include_substituted?) do
    indexed_decisions =
      for b <- r.beats, d = b.decision, is_map(d) do
        d
      end
      |> Enum.with_index()

    total_decs = length(indexed_decisions)

    {unprompted_outcomes_rev, ds_rev} =
      Enum.reduce(indexed_decisions, {[], []}, fn {d, dec_idx}, {unp_acc, step_acc} ->
        if Map.get(d, :prompt_requests, []) == [] do
          reason =
            if Map.get(d, :backend) in [:heuristic, "heuristic"],
              do: :heuristic_backend,
              else: :missing_prompt

          {[{dec_idx, {:skip, reason}} | unp_acc], step_acc}
        else
          debias? = (get_in(r, [:decision_options, d.player_id, :debias_margin]) || 0) > 0

          expanded =
            cond do
              debias? and length(d.prompt_requests) > 1 ->
                Enum.map(d.prompt_requests, fn pr ->
                  {dec_idx, d |> Map.put(:prompt_requests, [pr]) |> Map.put(:debias_step?, true)}
                end)

              d.options == [] and is_list(d.sub_decisions) and d.sub_decisions != [] and
                  length(d.sub_decisions) == length(d.prompt_requests) ->
                Enum.zip_with(d.sub_decisions, d.prompt_requests, fn sub, pr ->
                  {dec_idx,
                   d
                   |> Map.put(:options, Map.get(sub, :options, []))
                   |> Map.put(:prompt_requests, [pr])
                   |> Map.put(:kind, Map.get(sub, :kind) || d.kind)
                   |> Map.put(:metric, Map.get(sub, :metric) || d.metric)
                   |> Map.put(:chosen_key, Map.get(sub, :chosen_key))
                   |> Map.put(:choice_probabilities, Map.get(sub, :choice_probabilities))
                   |> Map.put(:yes_answer, Map.get(sub, :yes_answer))
                   |> Map.put(:yes_prob, Map.get(sub, :yes_prob))
                   |> Map.put(:from_sub_decision?, true)
                   |> Map.put(
                     :fallback?,
                     Map.get(sub, :fallback?, false) or Map.get(d, :fallback?, false)
                   )}
                end)

              true ->
                [{dec_idx, d}]
            end

          {unp_acc, Enum.reverse(expanded, step_acc)}
        end
      end)

    unprompted_outcomes = Enum.reverse(unprompted_outcomes_rev)
    ds = Enum.reverse(ds_rev)

    ref_ds = make_ref()
    ref_rows = make_ref()
    ref_mismatch = make_ref()
    ref_outcomes = make_ref()
    Process.put(ref_ds, ds)
    Process.put(ref_rows, [])
    Process.put(ref_mismatch, nil)
    Process.put(ref_outcomes, [])
    store = setup[:card_store]

    scorer = fn req ->
      try do
        case Process.get(ref_mismatch) do
          nil ->
            case score_replay_step(
                   req,
                   ref_ds,
                   ref_rows,
                   ref_outcomes,
                   store,
                   winner,
                   teachers,
                   include_substituted?
                 ) do
              {:ok, answers} ->
                {:ok, answers}

              {:mismatch, reason} ->
                Process.put(ref_mismatch, reason)
                {:error, {:replay_mismatch, reason}}
            end

          reason ->
            {:error, {:replay_mismatch, reason}}
        end
      rescue
        e in ArgumentError ->
          case Exception.message(e) do
            "unknown trigger event " <> event ->
              reason = {:unknown_trigger, event}
              Process.put(ref_mismatch, reason)
              {:error, {:replay_mismatch, reason}}

            _ ->
              reraise e, __STACKTRACE__
          end
      end
    end

    max_turns = max(60, get_in(r, [:result, :turn_count]) || 60)

    last_seq =
      case List.last(r.beats) do
        %{seq: s} when is_integer(s) -> s
        _ -> 1500
      end

    max_steps = max(1500, last_seq + 100)

    opts =
      [
        id: r.id,
        matchup_id: r.matchup_id,
        seed: r.seed,
        max_turns: max_turns,
        max_steps: max_steps,
        seat1_backend: seat_backend(r, "seat1"),
        seat1_name: r.seats["seat1"].display_name,
        seat1_model: r.seats["seat1"].model,
        seat1_client_opts:
          [local_scorer: scorer] ++ Map.to_list(get_in(r, [:decision_options, "seat1"]) || %{}),
        seat2_backend: seat_backend(r, "seat2"),
        seat2_name: r.seats["seat2"].display_name,
        seat2_model: r.seats["seat2"].model,
        seat2_client_opts:
          [local_scorer: scorer] ++ Map.to_list(get_in(r, [:decision_options, "seat2"]) || %{})
      ] ++ setup

    {status, rows, step_outcomes} =
      try do
        st =
          try do
            case PremeAgents.play(d1, d2, opts) do
              {:ok, out} ->
                cond do
                  mismatch = Process.get(ref_mismatch) ->
                    mismatch

                  total_fallbacks(out) > 0 ->
                    :fallback

                  Process.get(ref_ds) == [] and out.winner_player_id == winner ->
                    :complete

                  true ->
                    :partial
                end

              {:error, reason} ->
                Process.get(ref_mismatch) || {:play_error, reason}
            end
          rescue
            e ->
              {:exception, e.__struct__, Exception.message(e)}
          end

        {st, Enum.reverse(Process.get(ref_rows, [])),
         unprompted_outcomes ++ Enum.reverse(Process.get(ref_outcomes, []))}
      after
        Process.delete(ref_ds)
        Process.delete(ref_rows)
        Process.delete(ref_mismatch)
        Process.delete(ref_outcomes)
      end

    if status == :complete do
      game_stats = summarize_game_step_outcomes(total_decs, step_outcomes, length(rows))
      {:ok, split, status, rows, game_stats}
    else
      {:ok, split, status, [], rejected_bridge_stats(total_decs)}
    end
  end

  defp rejected_bridge_stats(total_decs) do
    %{
      empty_bridge_stats()
      | rejected_decisions: total_decs,
        rejected_games_with_decision_count: 1
    }
  end

  defp summarize_game_step_outcomes(total_decs, step_outcomes, rows_emitted) do
    {used_steps, skipped_steps} =
      Enum.reduce(step_outcomes, {0, %{}}, fn
        {_idx, {:used, _n}}, {u, sk} -> {u + 1, sk}
        {_idx, {:skip, reason}}, {u, sk} -> {u, Map.update(sk, reason, 1, &(&1 + 1))}
      end)

    by_dec = Enum.group_by(step_outcomes, &elem(&1, 0), &elem(&1, 1))

    {used_decs, skipped_decs} =
      Enum.reduce(0..(total_decs - 1)//1, {0, %{}}, fn idx, {u, sk} ->
        outcomes = Map.get(by_dec, idx, [{:skip, :unvisited}])

        if Enum.any?(outcomes, &match?({:used, _}, &1)) do
          {u + 1, sk}
        else
          reasons = for {:skip, r} <- outcomes, do: r

          reason =
            case Enum.uniq(reasons) do
              [only] -> only
              _ -> :multi_step
            end

          {u, Map.update(sk, reason, 1, &(&1 + 1))}
        end
      end)

    %{
      decisions_total: total_decs,
      used_decisions: used_decs,
      skipped: skipped_decs,
      steps_total: length(step_outcomes),
      used_steps: used_steps,
      skipped_steps: skipped_steps,
      rows_emitted: rows_emitted,
      rejected_decisions: 0
    }
  end

  defp score_replay_step(
         req,
         ref_ds,
         ref_rows,
         ref_outcomes,
         store,
         winner,
         teachers,
         include_substituted?
       ) do
    case Process.get(ref_ds) do
      [] ->
        {:mismatch, :extra}

      [{dec_idx, d} | rest] ->
        Process.put(ref_ds, rest)

        with :ok <- check_not_fallback(d),
             :ok <- check_kind(req, d),
             {:ok, pr} <- check_single_prompt(d),
             :ok <- check_questions_match(pr, req),
             :ok <- check_observation_match(pr, req),
             :ok <- if(d[:debias_step?], do: {:skip, :debias}, else: :ok),
             {:ok, k, q} <- check_single_question(req),
             :ok <- check_offers(pr, req),
             :ok <- check_metric(q, d),
             {:ok, ans, chosen_key_or_bool} <- build_replay_answer(q, d) do
          substituted? =
            Map.get(d, :substituted?, false) == true or not is_nil(Map.get(d, :recovery))

          step_outcome =
            cond do
              not teacher_allowed?(d.backend, teachers) ->
                if d.backend in [:heuristic, "heuristic"],
                  do: {:skip, :heuristic_backend},
                  else: {:skip, :filtered_teacher}

              not is_nil(Map.get(d, :rolled_back_by)) ->
                {:skip, :rolled_back}

              not include_substituted? and substituted? ->
                {:skip, :substituted}

              Map.get(d, :from_sub_decision?, false) == true ->
                {:skip, :multi_step}

              true ->
                vt = if req.proj.viewer_id == winner, do: 1.0, else: 0.0

                case convert_decision(req, d, chosen_key_or_bool, store, vt) do
                  {:ok, [_ | _] = new_rows} ->
                    Process.put(ref_rows, Enum.reverse(new_rows, Process.get(ref_rows)))
                    {:used, length(new_rows)}

                  {:skip, reason} ->
                    {:skip, reason}
                end
            end

          Process.put(ref_outcomes, [{dec_idx, step_outcome} | Process.get(ref_outcomes)])

          replay_answers(req.ctx, pr, k, ans)
        else
          {:skip, reason} ->
            [pr] = d.prompt_requests
            answers = pr[:answers]

            if is_map(answers) and
                 Map.keys(answers) |> Enum.sort() == Enum.sort(Map.keys(req.questions)) do
              skip =
                if Enum.all?(req.questions, fn {_, q} -> q["type"] == "score" end),
                  do: :score,
                  else: if(reason == :debias, do: :debias, else: :shared)

              Process.put(ref_outcomes, [{dec_idx, {:skip, skip}} | Process.get(ref_outcomes)])
              {:ok, answers}
            else
              {:mismatch, :missing_answers}
            end

          other ->
            other
        end
    end
  end

  @doc false
  def replay_answers(ctx, pr, k, ans) do
    if ctx.temperature > 0 or ctx.debias_margin > 0 do
      {:ok, pr.answers}
    else
      {:ok, %{k => ans}}
    end
  end

  defp seat_backend(r, seat) do
    case get_in(r, [:seats, seat, :backend]) do
      b when b in [:heuristic, "heuristic"] -> :heuristic
      _ -> :local
    end
  end

  defp check_not_fallback(d) do
    if Map.get(d, :fallback?, false) == true, do: {:mismatch, :fallback}, else: :ok
  end

  defp check_kind(req, d) do
    if req.proj.viewer_id == d.player_id and req.kind == d.kind,
      do: :ok,
      else: {:mismatch, :kind}
  end

  defp check_single_prompt(d) do
    case d.prompt_requests do
      [pr] -> {:ok, pr}
      _ -> {:mismatch, :multi}
    end
  end

  defp check_single_question(req) do
    case Map.to_list(req.questions) do
      [{k, q}] -> {:ok, k, q}
      _ -> {:skip, :shared}
    end
  end

  defp check_questions_match(pr, req) do
    if pr.questions == req.questions, do: :ok, else: {:mismatch, :questions}
  end

  defp check_observation_match(pr, req) do
    if pr.observation == req.observation, do: :ok, else: {:mismatch, :observation}
  end

  defp check_offers(%{offered_actions: recorded}, req) do
    current = for {key, action, _, _} <- req.items || [], do: {key, action}
    if recorded == current, do: :ok, else: {:mismatch, :offered_actions}
  end

  defp check_offers(_, _), do: :ok

  defp check_metric(%{"type" => "choice"}, %{metric: :probability}), do: :ok
  defp check_metric(%{"type" => "choice"}, _d), do: {:mismatch, :metric}
  defp check_metric(%{"type" => "noul"}, %{metric: :yes_no}), do: :ok
  defp check_metric(%{"type" => "noul"}, _d), do: {:mismatch, :metric}
  defp check_metric(_q, _d), do: :ok

  defp build_replay_answer(%{"type" => "choice"} = q, d) do
    criteria = q["criteria"] || %{}

    case Map.get(d, :chosen_key) do
      key when is_binary(key) ->
        if Map.has_key?(criteria, key) do
          ans = %{
            "probabilities" =>
              Map.new(criteria, fn {id, _} ->
                {id, if(id == key, do: 1.0, else: 0.0)}
              end)
          }

          {:ok, ans, key}
        else
          {:mismatch, :unknown_chosen_key}
        end

      _ ->
        {:mismatch, :missing_chosen_key}
    end
  end

  defp build_replay_answer(%{"type" => "noul"}, d) do
    case Map.get(d, :yes_answer) do
      yes when is_boolean(yes) ->
        {:ok, %{"noul" => if(yes, do: 1.0, else: 0.0)}, yes}

      _ ->
        {:mismatch, :missing_yes_answer}
    end
  end

  defp build_replay_answer(_q, _d), do: {:skip, :other}

  defp total_fallbacks(%{seat_stats: stats}) when is_map(stats) do
    Enum.reduce(Map.values(stats), 0, fn seat_stat, acc ->
      acc + Map.get(seat_stat, :fallbacks, 0)
    end)
  end

  defp total_fallbacks(_), do: 0

  @doc false
  def convert_decision(req, d, chosen_val, store, vt) do
    state = State.build(req.proj, [], store)
    # Validate printed events while the scorer can still identify the failed game.
    for {_, node} <- state.nodes, ab <- node.printed, ab[:event] do
      PremeMl.Native.IR.extract_ability(ab)
    end

    source = get_in(req.proj, [:pending_prompt, :source, :object_id])

    case req.kind do
      :mulligan when is_boolean(chosen_val) ->
        case yes_prob(d) do
          {:ok, p_keep} ->
            probs = [p_keep, 1.0 - p_keep]
            sel = if chosen_val, do: 0, else: 1

            {:ok,
             [
               %{
                 request: %{
                   state: state,
                   kind: :mulligan_decision,
                   source: nil,
                   assigned: %{},
                   actions: [:keep, :mulligan]
                 },
                 selected: sel,
                 answer: if(chosen_val, do: :keep, else: :mulligan),
                 probabilities: probs,
                 value_target: vt,
                 step_subcount: 1,
                 teacher: d.backend
               }
             ]}

          :error ->
            {:skip, :missing_yes_probability}
        end

      k
      when k in [:confirm_may, :kicker, :choose_kicker, :choose_buyback, :pay_optional_cost] and
             is_boolean(chosen_val) ->
        case yes_prob(d) do
          {:ok, p_yes} ->
            native_kind = if k == :kicker, do: :choose_kicker, else: k
            probs = [1.0 - p_yes, p_yes]
            sel = if chosen_val, do: 1, else: 0

            {:ok,
             [
               %{
                 request: %{
                   state: state,
                   kind: native_kind,
                   source: source,
                   assigned: %{},
                   actions: [false, true]
                 },
                 selected: sel,
                 answer: chosen_val,
                 probabilities: probs,
                 value_target: vt,
                 step_subcount: 1,
                 teacher: d.backend
               }
             ]}

          :error ->
            {:skip, :missing_yes_probability}
        end

      :pay_optional_cost when is_binary(chosen_val) ->
        with {:ok, key_probs} <- choice_key_probs(req.items, d),
             {:ok, chosen_bool} <- find_item_value(req.items, chosen_val),
             true <- is_boolean(chosen_bool),
             {k_false, _, _, _} <- Enum.find(req.items, &(elem(&1, 1) === false)),
             {k_true, _, _, _} <- Enum.find(req.items, &(elem(&1, 1) === true)) do
          probs =
            normalize_probs([Map.get(key_probs, k_false, 0.0), Map.get(key_probs, k_true, 0.0)])

          sel = if chosen_bool, do: 1, else: 0

          {:ok,
           [
             %{
               request: %{
                 state: state,
                 kind: :pay_optional_cost,
                 source: source,
                 assigned: %{},
                 actions: [false, true]
               },
               selected: sel,
               answer: chosen_bool,
               probabilities: probs,
               value_target: vt,
               step_subcount: 1,
               teacher: d.backend
             }
           ]}
        else
          {:skip, reason} -> {:skip, reason}
          :error -> {:skip, :chosen_not_found}
          _ -> {:skip, :unsupported_optional_cost}
        end

      :priority when is_binary(chosen_val) ->
        case choice_key_probs(req.items, d) do
          {:ok, key_probs} ->
            actions = Enum.map(req.items, &elem(&1, 1))
            keys = Enum.map(req.items, &elem(&1, 0))
            probs = normalize_probs(Enum.map(keys, &Map.get(key_probs, &1, 0.0)))
            sel = Enum.find_index(keys, &(&1 == chosen_val))

            cond do
              sel == nil ->
                {:skip, :chosen_not_found}

              length(actions) < 2 ->
                {:skip, :trivial_choice}

              true ->
                {:ok,
                 [
                   %{
                     request: %{
                       state: state,
                       kind: :priority,
                       source: nil,
                       assigned: %{},
                       actions: actions
                     },
                     selected: sel,
                     answer: Enum.fetch!(actions, sel),
                     probabilities: probs,
                     value_target: vt,
                     step_subcount: 1,
                     teacher: d.backend
                   }
                 ]}
            end

          {:skip, reason} ->
            {:skip, reason}
        end

      :targets when is_binary(chosen_val) ->
        case choice_key_probs(req.items, d) do
          {:ok, key_probs} ->
            actions =
              Enum.map(req.items, fn {_, v, _, _} ->
                if is_list(v), do: v, else: [v]
              end)

            keys = Enum.map(req.items, &elem(&1, 0))
            probs = normalize_probs(Enum.map(keys, &Map.get(key_probs, &1, 0.0)))
            sel = Enum.find_index(keys, &(&1 == chosen_val))

            # Only accept single-target actions ([{:object, id}] or [{:player, pid}])
            # matching Native's single-target Roles.resolve schema.
            single_target_ok? =
              Enum.all?(actions, fn
                [{t, _}] when t in [:object, :player] -> true
                _ -> false
              end)

            cond do
              sel == nil ->
                {:skip, :chosen_not_found}

              length(actions) < 2 ->
                {:skip, :trivial_choice}

              not single_target_ok? ->
                {:skip, :unsupported_target_shape}

              true ->
                {:ok,
                 [
                   %{
                     request: %{
                       state: state,
                       kind: :choose_targets,
                       source: source,
                       assigned: %{},
                       actions: actions
                     },
                     selected: sel,
                     answer: Enum.fetch!(actions, sel),
                     probabilities: probs,
                     value_target: vt,
                     step_subcount: 1,
                     teacher: d.backend
                   }
                 ]}
            end

          {:skip, reason} ->
            {:skip, reason}
        end

      :mulligan_bottom when is_binary(chosen_val) ->
        case choice_key_probs(req.items, d) do
          {:ok, key_probs} ->
            actions = Enum.map(req.items, &elem(&1, 1))
            keys = Enum.map(req.items, &elem(&1, 0))
            probs = normalize_probs(Enum.map(keys, &Map.get(key_probs, &1, 0.0)))
            sel = Enum.find_index(keys, &(&1 == chosen_val))

            cond do
              sel == nil ->
                {:skip, :chosen_not_found}

              length(actions) < 2 ->
                {:skip, :trivial_choice}

              not Enum.all?(actions, &is_integer/1) ->
                {:skip, :unsupported_mulligan_bottom}

              true ->
                {:ok,
                 [
                   %{
                     request: %{
                       state: state,
                       kind: :mulligan_bottom,
                       source: nil,
                       assigned: [],
                       actions: actions
                     },
                     selected: sel,
                     answer: Enum.fetch!(actions, sel),
                     probabilities: probs,
                     value_target: vt,
                     step_subcount: 1,
                     teacher: d.backend
                   }
                 ]}
            end

          {:skip, reason} ->
            {:skip, reason}
        end

      k when k in [:attackers, :blockers] and is_binary(chosen_val) ->
        with {:ok, key_probs} <- choice_key_probs(req.items, d),
             {:maps, true} <- {:maps, Enum.all?(req.items, &is_map(elem(&1, 1)))},
             {:chosen, {:ok, chosen_plan}} <- {:chosen, find_item_value(req.items, chosen_val)} do
          native_kind = if k == :attackers, do: :declare_attackers, else: :declare_blockers

          plan_probs =
            Enum.map(req.items, fn {key, plan, _, _} ->
              {plan, Map.get(key_probs, key, 0.0)}
            end)

          candidates =
            case get_in(req.proj, [:pending_prompt, :options, :candidates]) do
              [_ | _] = cands ->
                cands

              _ ->
                plan_probs
                |> Enum.flat_map(fn {plan, _} -> Map.keys(plan) end)
                |> Enum.uniq()
                |> Enum.sort()
            end

          decomposed =
            decompose_joint_combat(state, native_kind, candidates, plan_probs, chosen_plan, vt)
            |> Enum.map(&Map.put(&1, :teacher, d.backend))

          if decomposed == [],
            do: {:skip, :combat_decomposition_empty},
            else: {:ok, decomposed}
        else
          {:skip, reason} -> {:skip, reason}
          {:maps, false} -> {:skip, :non_map_combat_plan}
          {:chosen, :error} -> {:skip, :chosen_not_found}
        end

      other_kind ->
        {:skip, {:unsupported_kind, other_kind}}
    end
  end

  defp choice_key_probs(items, _d) when not is_list(items), do: {:skip, :unindexed}
  defp choice_key_probs(items, _d) when length(items) < 2, do: {:skip, :trivial_choice}

  defp choice_key_probs(items, %{choice_probabilities: probs}) when is_map(probs) do
    case choice_probabilities(items, probs) do
      {:ok, key_probs} -> {:ok, key_probs}
      :ambiguous -> {:skip, :alignment_mismatch}
    end
  end

  defp choice_key_probs(_items, _d), do: {:skip, :missing_choice_probabilities}

  defp find_item_value(items, key) do
    case Enum.find(items, &(elem(&1, 0) == key)) do
      {^key, val, _, _} -> {:ok, val}
      nil -> :error
    end
  end

  defp yes_prob(%{yes_prob: p}) when is_number(p) and p >= 0.0 and p <= 1.0,
    do: {:ok, p * 1.0}

  defp yes_prob(_), do: :error

  defp normalize_probs(ps) do
    z = Enum.sum(ps)
    if z > 0, do: Enum.map(ps, &(&1 / z)), else: uniform(length(ps))
  end

  defp uniform(n), do: List.duplicate(1.0 / max(1, n), n)

  defp teacher_allowed?(backend, :all), do: backend not in [:heuristic, "heuristic"]

  defp teacher_allowed?(backend, allowed) when is_list(allowed) do
    backend in allowed or to_string(backend) in Enum.map(allowed, &to_string/1)
  end
end

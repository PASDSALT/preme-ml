defmodule PremeMl.Native.Record do
  @moduledoc """
  Collect one game in the calling process. Capture proposals immediately,
  then verify submissions against the engine's committed action log.

  Options:
    * `:on_cancel` — `:reject` (default, strict: rejects the whole game on any
      cancellation or prompt retry) or `:drop_cancelled` (unwinds rolled-back
      proposals and drops retried prompts while keeping all verified committed
      decisions).

  Each accepted row includes `:value_target` (`1.0` win, `0.5` draw, `0.0` loss
  from the acting player's view) and `:step_subcount` (number of sequential
  decisions sharing the same committed engine action).
  """
  alias PremeMl.Native

  def record(store, decks, scorers, opts \\ []) do
    on_cancel = Keyword.get(opts, :on_cancel, :reject)
    ref = make_ref()
    push = fn item -> Process.put(ref, [item | Process.get(ref, [])]) end

    policies =
      Map.new(scorers, fn {pid, scorer} ->
        seat =
          Native.seat(scorer,
            on_decision: fn row -> push.({:row, row}) end,
            on_submit_meta: fn meta -> push.({:submit, Map.put(meta, :player, pid)}) end,
            on_delegate: fn kind -> push.({:delegate, kind}) end
          )

        {pid, seat}
      end)

    try do
      result = Native.play(store, decks, policies, opts)
      entries = Enum.reverse(Process.get(ref, []))
      {units, delegated} = group_units(entries)
      submissions = Enum.map(units, &{&1.player, &1.action})
      scored = Enum.sum_by(units, &length(&1.rows))
      info = %{game: result, delegated: Enum.frequencies(delegated), scored: scored}

      case verify_units(result, units, submissions, on_cancel) do
        {:ok, kept_units, dropped_count} ->
          {rows, steps} = expand_units(kept_units, result.outcome)

          {:ok,
           Map.merge(info, %{
             rows: rows,
             steps: steps,
             dropped_submissions: dropped_count
           })}

        reason ->
          {:error, Map.put(info, :reason, reason)}
      end
    after
      Process.delete(ref)
    end
  end

  @doc false
  def verify(game, submissions) do
    case checked_steps_strict(game, submissions) do
      {:ok, _} -> :ok
      reason -> reason
    end
  end

  defp group_units(entries) do
    {units, pending_rows, delegated} =
      Enum.reduce(entries, {[], [], []}, fn
        {:row, row}, {us, rs, del} ->
          {us, [row | rs], del}

        {:submit, meta}, {us, rs, del} ->
          unit = Map.put(meta, :rows, Enum.reverse(rs))
          {[unit | us], [], del}

        {:delegate, kind}, {us, rs, del} ->
          {us, rs, [kind | del]}
      end)

    true = pending_rows == []
    {Enum.reverse(units), Enum.reverse(delegated)}
  end

  defp verify_units(game, units, submissions, :reject) do
    case checked_steps_strict(game, submissions) do
      {:ok, indices} ->
        {:ok, Enum.zip(indices, units), 0}

      reason ->
        reason
    end
  end

  defp verify_units(game, units, _submissions, :drop_cancelled) do
    cond do
      game.status != :finished ->
        :incomplete

      length(units) != game.policy_decisions ->
        :missing_submission

      true ->
        case align_drop_cancelled(units, length(units), game.action_log, 0, [], 0, MapSet.new()) do
          {:error, _failed} -> :action_mismatch
          {:ok, kept, dropped} -> {:ok, kept, dropped}
        end
    end
  end

  defp checked_steps_strict(game, submissions) do
    cond do
      game.status != :finished ->
        :incomplete

      game.prompt_retries > 0 ->
        :prompt_retry

      Enum.any?(game.action_log, &match?({_, {:respond, _, :cancel}}, &1)) ->
        :cancelled

      length(submissions) != game.policy_decisions ->
        :missing_submission

      true ->
        case align_strict(submissions, game.action_log, 0, []) do
          :error -> :action_mismatch
          indices -> {:ok, indices}
        end
    end
  end

  # Strict alignment: skip only forced priority windows, automatic payments and
  # other prompt IDs. An alternate answer to the same prompt fails closed.
  defp align_strict([], [], _, acc), do: Enum.reverse(acc)
  defp align_strict([h | xs], [h | ys], i, acc), do: align_strict(xs, ys, i + 1, [i | acc])

  defp align_strict([{p, {:respond, _, true}} | xs], [{p, :auto_pay_optional} | ys], i, acc),
    do: align_strict(xs, ys, i + 1, [i | acc])

  defp align_strict(xs, [{_, action} | ys], i, acc)
       when action in [:pass_priority, :auto_pay_mana, :auto_pay_all_sources],
       do: align_strict(xs, ys, i + 1, acc)

  defp align_strict([{_, {:respond, id, _}} | _], [{_, {:respond, id, _}} | _], _, _), do: :error

  defp align_strict(xs, [{_, {:respond, _, _}} | ys], i, acc),
    do: align_strict(xs, ys, i + 1, acc)

  defp align_strict(_, _, _, _), do: :error

  # Resilient alignment (:drop_cancelled) with memoized DP over `{u_rem, log_idx}`:
  # - Exact committed matches are kept with their step index.
  # - On `{pid, {:respond, _, :cancel}}`, unwinds all trailing cancellable
  #   submissions plus the initiating `:priority` / `:choose_cast_from_exile`
  #   proposal for `pid`.
  # - On a prompt retry (same prompt ID with a fallback answer in `action_log`),
  #   drops only that retried submission unit.
  # - On `{lp, :pass_priority}` while holding a non-pass priority unit for `lp`,
  #   prefers skipping forced auto-pass first and falls back to dropping the
  #   rejected priority proposal only if the suffix cannot align otherwise.
  #   Memoizing failed `{u_rem, i}` pairs eliminates exponential backtracking.
  defp align_drop_cancelled([], 0, [], _i, kept, dropped, _failed),
    do: {:ok, Enum.reverse(kept), dropped}

  defp align_drop_cancelled(units, u_rem, log, i, kept, dropped, failed) do
    if MapSet.member?(failed, {u_rem, i}) do
      {:error, failed}
    else
      case step_drop_cancelled(units, u_rem, log, i, kept, dropped, failed) do
        {:ok, _, _} = ok -> ok
        {:error, f2} -> {:error, MapSet.put(f2, {u_rem, i})}
      end
    end
  end

  # Cancelled policy prompt (same player & prompt ID): consume unit AND unwind rolled-back chain.
  defp step_drop_cancelled(
         [%{player: pid, action: {:respond, id, _}} | xs],
         u_rem,
         [{pid, {:respond, id, :cancel}} | ys],
         i,
         kept,
         dropped,
         failed
       ) do
    {kept2, unwound} = unwind_cancelled(kept, pid)
    align_drop_cancelled(xs, u_rem - 1, ys, i + 1, kept2, dropped + 1 + unwound, failed)
  end

  # Cancellation in action_log (e.g. Runner auto-cancel at :pay_mana): unwind rolled-back chain.
  defp step_drop_cancelled(
         units,
         u_rem,
         [{pid, {:respond, _id, :cancel}} | ys],
         i,
         kept,
         dropped,
         failed
       ) do
    {kept2, unwound} = unwind_cancelled(kept, pid)
    align_drop_cancelled(units, u_rem, ys, i + 1, kept2, dropped + unwound, failed)
  end

  # Exact submission match
  defp step_drop_cancelled(
         [%{player: p, action: a} = u | xs],
         u_rem,
         [{p, a} | ys],
         i,
         kept,
         dropped,
         failed
       ) do
    align_drop_cancelled(xs, u_rem - 1, ys, i + 1, [{i, u} | kept], dropped, failed)
  end

  # Optional cost paid via auto_pay_optional
  defp step_drop_cancelled(
         [%{player: p, action: {:respond, _, true}} = u | xs],
         u_rem,
         [{p, :auto_pay_optional} | ys],
         i,
         kept,
         dropped,
         failed
       ) do
    align_drop_cancelled(xs, u_rem - 1, ys, i + 1, [{i, u} | kept], dropped, failed)
  end

  # Retried prompt: same player & prompt ID, different answer (fallback accepted by engine)
  defp step_drop_cancelled(
         [%{player: p, action: {:respond, id, _}} | xs],
         u_rem,
         [{p, {:respond, id, _}} | ys],
         i,
         kept,
         dropped,
         failed
       ) do
    align_drop_cancelled(xs, u_rem - 1, ys, i + 1, kept, dropped + 1, failed)
  end

  # Auto-paid mana in action_log
  defp step_drop_cancelled(units, u_rem, [{_, action} | ys], i, kept, dropped, failed)
       when action in [:auto_pay_mana, :auto_pay_all_sources] do
    align_drop_cancelled(units, u_rem, ys, i + 1, kept, dropped, failed)
  end

  # Non-pass priority unit vs same-player :pass_priority:
  # Try keeping the unit (forced auto-pass before it) first; if that cannot align,
  # fall back to dropping the unit (engine-rejected unsure action replaced by :pass_priority).
  defp step_drop_cancelled(
         [%{player: p, kind: :priority, action: a} | xs] = units,
         u_rem,
         [{p, :pass_priority} | ys],
         i,
         kept,
         dropped,
         failed
       )
       when a != :pass_priority do
    case align_drop_cancelled(units, u_rem, ys, i + 1, kept, dropped, failed) do
      {:ok, _, _} = ok ->
        ok

      {:error, f2} ->
        align_drop_cancelled(xs, u_rem - 1, ys, i + 1, kept, dropped + 1, f2)
    end
  end

  # Any other forced :pass_priority in action_log
  defp step_drop_cancelled(units, u_rem, [{_, :pass_priority} | ys], i, kept, dropped, failed) do
    align_drop_cancelled(units, u_rem, ys, i + 1, kept, dropped, failed)
  end

  # Trivial / auto-answered prompt (different prompt ID)
  defp step_drop_cancelled(units, u_rem, [{_, {:respond, _, _}} | ys], i, kept, dropped, failed) do
    align_drop_cancelled(units, u_rem, ys, i + 1, kept, dropped, failed)
  end

  defp step_drop_cancelled(_, _, _, _, _, _, failed), do: {:error, failed}

  # Pop trailing cancellable sub-prompts for `pid`, then pop the single
  # initiating proposal (`:priority` or `:choose_cast_from_exile`) for `pid`.
  defp unwind_cancelled(kept, pid), do: do_unwind(kept, pid, 0, true)

  defp do_unwind([{_, %{player: pid, cancellable?: true}} | rest], pid, n, true) do
    do_unwind(rest, pid, n + 1, true)
  end

  defp do_unwind([{_, %{player: pid, kind: k}} | rest], pid, n, true)
       when k in [:priority, :choose_cast_from_exile] do
    {rest, n + 1}
  end

  defp do_unwind(kept, _pid, n, _), do: {kept, n}

  defp expand_units(kept_units, outcome) do
    {rows_rev, steps_rev} =
      Enum.reduce(kept_units, {[], []}, fn {step_idx, unit}, {r_acc, s_acc} ->
        subcount = max(1, length(unit.rows))
        vt = outcome_value(outcome, unit.player)

        Enum.reduce(unit.rows, {r_acc, s_acc}, fn row, {ra, sa} ->
          enriched =
            row
            |> Map.put(:value_target, vt)
            |> Map.put(:step_subcount, subcount)

          {[enriched | ra], [step_idx | sa]}
        end)
      end)

    {Enum.reverse(rows_rev), Enum.reverse(steps_rev)}
  end

  defp outcome_value({:win, pid}, pid), do: 1.0
  defp outcome_value({:win, _}, _pid), do: 0.0
  defp outcome_value(:draw, _pid), do: 0.5
  defp outcome_value(_, _pid), do: 0.5
end

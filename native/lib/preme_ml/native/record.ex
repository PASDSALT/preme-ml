defmodule PremeMl.Native.Record do
  @moduledoc """
  Collect one game in the calling process. Capture proposals immediately, then
  verify submissions directly against PREME's structured v4 `attempts` records
  (`decision_ref`, `step_before`, `outcome`, and `rolled_back_attempts`), with
  a legacy fallback for older synthetic fixtures lacking structured attempts.

  Options:
    * `:on_cancel` — `:reject` (default, strict: rejects the whole game on any
      cancellation or prompt retry) or `:drop_cancelled` (drops rejected,
      substituted, and engine-rolled-back proposals while keeping all verified
      committed decisions).

  Each accepted row includes `:value_target` (`1.0` win, `0.5` draw, `0.0` loss
  from the acting player's view) and `:step_subcount` (number of sequential
  decisions sharing the same committed engine action).
  """
  alias Preme.CardStore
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

      info = %{
        game: result,
        delegated: Enum.frequencies(delegated),
        scored: scored,
        findings: Map.get(result, :findings, []),
        card_store_digest: CardStore.snapshot_digest(store)
      }

      with {:ok, kept_units, dropped_count} <- verify_units(result, units, submissions, on_cancel),
           :ok <- Native.Verification.check(store, decks, result, info.card_store_digest) do
        {rows, steps} = expand_units(kept_units, result.outcome)

        {:ok,
         Map.merge(info, %{
           rows: rows,
           steps: steps,
           dropped_submissions: dropped_count
         })}
      else
        {:error, reason} -> {:error, Map.put(info, :reason, {:verification, reason})}
        reason -> {:error, Map.put(info, :reason, reason)}
      end
    after
      Process.delete(ref)
    end
  end

  @doc false
  def verify(game, submissions) do
    if structured_attempts?(game) do
      units = Enum.map(submissions, fn {p, a} -> %{player: p, action: a, rows: []} end)

      case verify_units_v4(game, units, :reject) do
        {:ok, _, _} -> :ok
        reason -> reason
      end
    else
      case checked_steps_strict(game, submissions) do
        {:ok, _} -> :ok
        reason -> reason
      end
    end
  end

  defp structured_attempts?(%{attempts: [%{} | _]}), do: true
  defp structured_attempts?(%{attempts: [], policy_decisions: 0}), do: true
  defp structured_attempts?(_), do: false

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

  defp verify_units(game, units, submissions, on_cancel) do
    if structured_attempts?(game) do
      verify_units_v4(game, units, on_cancel)
    else
      verify_units_legacy(game, units, submissions, on_cancel)
    end
  end

  # --- Direct v4 Attempt Verification (O(N), engine-exact rollback attribution) ---

  defp verify_units_v4(game, units, :reject) do
    attempts = game.attempts

    cond do
      game.status != :finished ->
        :incomplete

      Map.get(game, :prompt_retries, 0) > 0 ->
        :prompt_retry

      Enum.any?(attempts, &match?(%{outcome: {:cancelled, _}}, &1)) ->
        :cancelled

      length(units) != game.policy_decisions ->
        :missing_submission

      true ->
        by_ref = index_attempts_by_decision_ref(attempts)
        rolled_back = collect_rolled_back(attempts)
        match_units_v4(units, by_ref, rolled_back, :reject)
    end
  end

  defp verify_units_v4(game, units, :drop_cancelled) do
    attempts = game.attempts

    cond do
      game.status != :finished ->
        :incomplete

      length(units) != game.policy_decisions ->
        :missing_submission

      true ->
        by_ref = index_attempts_by_decision_ref(attempts)
        rolled_back = collect_rolled_back(attempts)
        match_units_v4(units, by_ref, rolled_back, :drop_cancelled)
    end
  end

  defp index_attempts_by_decision_ref(attempts) do
    attempts
    |> Enum.filter(&(is_integer(&1[:decision_ref]) and &1[:outcome] != :started))
    |> Enum.group_by(& &1.decision_ref)
  end

  defp collect_rolled_back(attempts) do
    Enum.reduce(attempts, MapSet.new(), fn
      %{
        attempt_index: idx,
        outcome: {:cancelled, %{root_attempt: root, rolled_back_attempts: rb}}
      },
      acc ->
        acc = MapSet.put(acc, idx)
        acc = if is_integer(root), do: MapSet.put(acc, root), else: acc
        Enum.reduce(List.wrap(rb), acc, &MapSet.put(&2, &1))

      %{attempt_index: idx, outcome: {:cancelled, _}}, acc ->
        MapSet.put(acc, idx)

      _, acc ->
        acc
    end)
  end

  defp match_units_v4(units, by_ref, rolled_back, mode) do
    units
    |> Enum.with_index(1)
    |> Enum.reduce_while({:ok, [], 0}, fn {unit, ref_id}, {:ok, kept, dropped} ->
      case Map.get(by_ref, ref_id) do
        [first | rest] ->
          # Handle :pay_optional_cost where Runner tries :auto_pay_optional first
          # and on {:error, _} immediately retries unit.action ({:respond, id, true})
          primary = select_primary_attempt(unit, first, rest)

          cond do
            primary.player_id != unit.player ->
              {:halt, :action_mismatch}

            not action_matches?(unit.action, primary.action) ->
              if mode == :drop_cancelled,
                do: {:cont, {:ok, kept, dropped + 1}},
                else: {:halt, :action_mismatch}

            primary.outcome != :ok or MapSet.member?(rolled_back, primary.attempt_index) ->
              if mode == :drop_cancelled,
                do: {:cont, {:ok, kept, dropped + 1}},
                else:
                  {:halt,
                   if(match?({:cancelled, _}, primary.outcome),
                     do: :cancelled,
                     else: :action_mismatch
                   )}

            true ->
              {:cont, {:ok, [{primary.step_before, unit} | kept], dropped}}
          end

        _ ->
          {:halt, :action_mismatch}
      end
    end)
    |> case do
      {:ok, kept_rev, dropped} -> {:ok, Enum.reverse(kept_rev), dropped}
      err -> err
    end
  end

  defp select_primary_attempt(
         %{action: {:respond, id, true}},
         %{action: :auto_pay_optional, outcome: {:error, _}},
         [%{action: {:respond, id, true}} = retry | _]
       ),
       do: retry

  defp select_primary_attempt(_unit, first, _rest), do: first

  defp action_matches?(same, same), do: true
  defp action_matches?({:respond, _, true}, :auto_pay_optional), do: true
  defp action_matches?(_, _), do: false

  # --- Legacy Fallback (synthetic fixtures without structured v4 attempts) ---

  defp verify_units_legacy(game, units, submissions, :reject) do
    case checked_steps_strict(game, submissions) do
      {:ok, indices} -> {:ok, Enum.zip(indices, units), 0}
      reason -> reason
    end
  end

  defp verify_units_legacy(game, units, _submissions, :drop_cancelled) do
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

  defp step_drop_cancelled(units, u_rem, [{_, action} | ys], i, kept, dropped, failed)
       when action in [:auto_pay_mana, :auto_pay_all_sources] do
    align_drop_cancelled(units, u_rem, ys, i + 1, kept, dropped, failed)
  end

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

  defp step_drop_cancelled(units, u_rem, [{_, :pass_priority} | ys], i, kept, dropped, failed) do
    align_drop_cancelled(units, u_rem, ys, i + 1, kept, dropped, failed)
  end

  defp step_drop_cancelled(units, u_rem, [{_, {:respond, _, _}} | ys], i, kept, dropped, failed) do
    align_drop_cancelled(units, u_rem, ys, i + 1, kept, dropped, failed)
  end

  defp step_drop_cancelled(_, _, _, _, _, _, failed), do: {:error, failed}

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

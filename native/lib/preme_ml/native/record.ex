defmodule PremeMl.Native.Record do
  @moduledoc """
  Collect one game in the calling process. Capture proposals immediately,
  then check submissions against the engine's committed action log. Reject
  the whole game on retries or mismatches. Forced actions and delegated
  answers never supply imitation labels.
  """
  alias PremeMl.Native

  def record(store, decks, scorers, opts \\ []) do
    ref = make_ref()
    push = fn item -> Process.put(ref, [item | Process.get(ref, [])]) end

    policies =
      Map.new(scorers, fn {pid, scorer} ->
        seat =
          Native.seat(scorer,
            on_decision: fn row -> push.({:row, row}) end,
            on_submit: fn action -> push.({:submit, {pid, action}}) end,
            on_delegate: fn kind -> push.({:delegate, kind}) end
          )

        {pid, seat}
      end)

    try do
      result = Native.play(store, decks, policies, opts)
      entries = Enum.reverse(Process.get(ref, []))
      submissions = for {:submit, s} <- entries, do: s
      delegated = for {:delegate, k} <- entries, do: k
      rows = for {:row, row} <- entries, do: row
      info = %{game: result, delegated: Enum.frequencies(delegated), scored: length(rows)}

      case checked_steps(result, submissions) do
        {:ok, indices} ->
          # All choices that build a compound answer share its step.
          {steps, []} =
            Enum.map_reduce(entries, indices, fn
              {:submit, _}, [_ | rest] -> {nil, rest}
              {:row, _}, [i | _] = state -> {i, state}
              _, state -> {nil, state}
            end)

          steps = Enum.reject(steps, &is_nil/1)
          {:ok, Map.merge(info, %{rows: rows, steps: steps})}

        reason ->
          {:error, Map.put(info, :reason, reason)}
      end
    after
      Process.delete(ref)
    end
  end

  @doc false
  def verify(game, submissions) do
    case checked_steps(game, submissions) do
      {:ok, _} -> :ok
      reason -> reason
    end
  end

  defp checked_steps(game, submissions) do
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
        case align(submissions, game.action_log, 0, []) do
          :error -> :action_mismatch
          indices -> {:ok, indices}
        end
    end
  end

  # Skip only forced priority windows, automatic payments and other
  # prompt IDs. An alternate answer to the same prompt fails closed.
  defp align([], [], _, acc), do: Enum.reverse(acc)
  defp align([h | xs], [h | ys], i, acc), do: align(xs, ys, i + 1, [i | acc])

  defp align([{p, {:respond, _, true}} | xs], [{p, :auto_pay_optional} | ys], i, acc),
    do: align(xs, ys, i + 1, [i | acc])

  defp align(xs, [{_, action} | ys], i, acc)
       when action in [:pass_priority, :auto_pay_mana, :auto_pay_all_sources],
       do: align(xs, ys, i + 1, acc)

  defp align([{_, {:respond, id, _}} | _], [{_, {:respond, id, _}} | _], _, _), do: :error
  defp align(xs, [{_, {:respond, _, _}} | ys], i, acc), do: align(xs, ys, i + 1, acc)
  defp align(_, _, _, _), do: :error
end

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

      case verify(result, submissions) do
        :ok -> {:ok, Map.put(info, :rows, rows)}
        reason -> {:error, Map.put(info, :reason, reason)}
      end
    after
      Process.delete(ref)
    end
  end

  @doc false
  def verify(game, submissions) do
    cond do
      game.status != :finished -> :incomplete
      game.prompt_retries > 0 -> :prompt_retry
      Enum.any?(game.action_log, &match?({_, {:respond, _, :cancel}}, &1)) -> :cancelled
      length(submissions) != game.policy_decisions -> :missing_submission
      not matches?(submissions, game.action_log) -> :action_mismatch
      true -> :ok
    end
  end

  # Skip only forced priority windows, automatic payments and other
  # prompt IDs. An alternate answer to the same prompt fails closed.
  defp matches?([], []), do: true
  defp matches?([h | xs], [h | ys]), do: matches?(xs, ys)

  defp matches?([{p, {:respond, _, true}} | xs], [{p, :auto_pay_optional} | ys]),
    do: matches?(xs, ys)

  defp matches?(xs, [{_, action} | ys])
       when action in [:pass_priority, :auto_pay_mana, :auto_pay_all_sources],
       do: matches?(xs, ys)

  defp matches?([{_, {:respond, id, _}} | _], [{_, {:respond, id, _}} | _]), do: false
  defp matches?(xs, [{_, {:respond, _, _}} | ys]), do: matches?(xs, ys)
  defp matches?(_, _), do: false
end

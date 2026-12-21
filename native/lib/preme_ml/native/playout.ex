defmodule PremeMl.Native.Playout do
  @moduledoc false
  alias Preme.{Engine, PaymentPlanner, Projection}
  alias Preme.Playtest.Policy.Heuristic

  def step(g, pid, action, store) do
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
      {:ok, next, events} -> check(next, events)
      {:awaiting_input, _, _, next, events} -> check(next, events)
      {:error, _} -> {:error, :rejected}
    end
  end

  defp check(next, events) do
    if Preme.Events.cancelled?(events), do: {:error, :cancelled}, else: {:ok, next}
  end

  def points(world, viewer, action, store, budget) do
    with {:ok, gs} <- step(world, viewer, action, store) do
      continue(gs, viewer, store, budget - 1, 0)
    end
  end

  defp continue(%{status: :finished, outcome: outcome}, viewer, _, _, _) do
    case outcome do
      {:win, ^viewer} -> {:ok, 1.0}
      {:win, _} -> {:ok, 0.0}
      :draw -> {:ok, 0.5}
      _ -> {:error, :outcome}
    end
  end

  defp continue(_, _, _, left, _) when left <= 0, do: {:error, :limit}

  defp continue(g, viewer, store, left, n) do
    with {:ok, next} <- advance(g, store, n) do
      count = if next.turn_number == g.turn_number, do: n + 1, else: 0
      continue(next, viewer, store, left - 1, count)
    end
  end

  defp advance(%{pending_prompt: %{kind: :pay_mana, player_id: p}} = g, store, _) do
    case step(g, p, :auto_pay_mana, store) do
      {:error, :rejected} -> step(g, p, :auto_pay_all_sources, store)
      result -> result
    end
  end

  defp advance(%{pending_prompt: %{player_id: p, id: id}} = g, store, n) do
    view = Projection.for_player(g, p)

    {answer, _} =
      Heuristic.answer_prompt(view, view.pending_prompt, [], %{
        card_store: store,
        steps_this_turn: n
      })

    if answer == :cancel,
      do: {:error, :cancelled},
      else: step(g, p, {:respond, id, answer}, store)
  end

  defp advance(%{priority_player_id: p} = g, store, n) when not is_nil(p) do
    actions = Engine.legal_actions(g, p)

    if :pass_priority in actions and
         Enum.all?(
           actions,
           &(&1 in [:pass_priority, :concede] or match?({:activate_mana_ability, _, _}, &1))
         ) do
      step(g, p, :pass_priority, store)
    else
      view = Projection.for_player(g, p)

      {action, _} =
        Heuristic.choose_action(view, actions, [], %{card_store: store, steps_this_turn: n})

      step(g, p, action, store)
    end
  end

  defp advance(_, _, _), do: {:error, :stalled}
end

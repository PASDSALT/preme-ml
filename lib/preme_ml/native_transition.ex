defmodule PremeMl.NativeTransition do
  @moduledoc """
  Optional one-action preview using a player-scoped determinization.
  The same sampled world is used for all alternatives. This stops at
  the next decision and does not assume spells resolve unopposed.
  Only public totals and the viewer's hand size are returned.
  """
  alias Preme.{Engine, PaymentPlanner, Projection}
  @missing List.duplicate(0, 10)
  def missing, do: @missing

  def previews(%{kind: :priority, determinize_fn: sample, proj: p, ctx: ctx, items: items})
      when is_function(sample, 1) and is_list(items) do
    gs = sample.(47_113)
    me = p.viewer_id
    start = totals(p, me)

    Map.new(items, fn {id, action, _, _} ->
      result = Engine.handle_action(gs, me, action, card_store: ctx.card_store)

      delta =
        case settle(result, 12) do
          nil ->
            @missing

          next ->
            visible = Projection.for_player(next, me)
            [1 | Enum.zip_with(totals(visible, me), start, &-/2)]
        end

      {id, delta}
    end)
  end

  def previews(_), do: %{}

  defp settle({:ok, gs, _}, n), do: pay(gs, n)
  defp settle({:awaiting_input, _, _, gs, _}, n), do: pay(gs, n)
  defp settle({:error, _}, _), do: nil

  defp pay(%{pending_prompt: %{kind: :pay_mana, player_id: pid}} = gs, n) when n > 0 do
    case PaymentPlanner.auto_pay(gs, pid, sources: :auto) do
      {:error, _} -> settle(PaymentPlanner.auto_pay(gs, pid, sources: :all_sources), n - 1)
      result -> settle(result, n - 1)
    end
  end

  defp pay(%{pending_prompt: %{kind: :pay_mana}}, _), do: nil
  defp pay(gs, _), do: gs

  defp totals(p, me) do
    opp = Enum.find(p.turn_order, &(&1 != me))
    {mine, theirs} = Enum.split_with(p.battlefield, &(&1.controller_id == me))

    [
      p.players[me].life,
      p.players[opp].life,
      length(p.players[me].hand),
      length(p.stack),
      length(mine),
      length(theirs),
      Enum.count(mine, & &1.tapped?),
      power(mine),
      power(theirs)
    ]
  end

  defp power(cards),
    do: Enum.sum(for c <- cards, :creature in c.types, is_integer(c.power), do: c.power)
end

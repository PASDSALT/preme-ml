defmodule PremeMl.Native.Choices do
  @moduledoc false
  def choices(%{kind: :mulligan_decision, options: opts}),
    do: Map.get(opts, :choices, [:keep, :mulligan])

  def choices(%{kind: k})
      when k in [:confirm_may, :choose_kicker, :choose_buyback, :pay_optional_cost],
      do: [false, true]

  def choices(%{kind: :choose_player, options: o}), do: o.players
  def choices(%{kind: :choose_attach, options: o}), do: o.legal_targets

  def choices(%{kind: :choose_targets, options: o}) do
    min = o[:min_targets] || get_in(o, [:spec, :min]) || 1
    max = o[:max_targets] || get_in(o, [:spec, :max]) || min
    constraint = get_in(o, [:spec, :constraint])

    cond do
      max == 1 and min in [0, 1] ->
        if(min == 0, do: [[]], else: []) ++ Enum.map(o.legal_targets, &[&1])

      max > 1 and max <= 4 and is_nil(constraint) ->
        {:sequence, o.legal_targets, min, max}

      true ->
        :delegate
    end
  end

  def choices(%{kind: :choose_modes, options: o}) do
    legal = o[:legal_modes] || []
    min = o[:min] || 1
    max = o[:max] || min
    allow_repeat? = Map.get(o, :allow_repeat?, false)

    cond do
      legal == [] ->
        :delegate

      min == 1 and max == 1 ->
        Enum.map(legal, &[&1])

      max > 1 and max <= 4 and not allow_repeat? ->
        {:sequence, legal, min, max}

      true ->
        :delegate
    end
  end

  def choices(%{kind: :declare_attackers}), do: {:combat, :attack}
  def choices(%{kind: :declare_blockers}), do: {:combat, :block}

  def choices(%{kind: :choose_starting_player, options: o}), do: o.players
  def choices(%{kind: :legend_rule, options: o}), do: ids(o.candidates)

  def choices(%{kind: :choose_cast_from_exile, options: o}),
    do: [:done | Enum.map(ids(o.cards), &{:cast, &1})]

  def choices(%{kind: :choose_x, options: %{max: max} = o}) when is_integer(max) and max <= 128,
    do: Enum.to_list(Map.get(o, :min, 0)..max//1)

  def choices(%{kind: :choose_color}),
    do: [:white, :blue, :black, :red, :green]

  def choices(%{kind: :choose_hybrid, options: %{alternatives: [_ | _] = alts}}),
    do: alts

  def choices(%{kind: :choose_additional_cost, options: %{choices: [_ | _] = cs}}) do
    if Enum.all?(cs, &(is_map(&1) and Map.has_key?(&1, :index))),
      do: Enum.map(cs, & &1.index),
      else: :delegate
  end

  def choices(%{kind: :choose_cast_plan, options: %{plans: [_ | _] = plans}}) do
    if Enum.all?(plans, &(is_map(&1) and Map.has_key?(&1, :id))),
      do: Enum.map(plans, & &1.id),
      else: :delegate
  end

  def choices(%{kind: :choose_option, options: %{options: [_ | _] = opts}}),
    do: opts

  def choices(%{kind: :choose_pile, options: %{piles: [_ | _] = piles}}),
    do: piles

  def choices(%{kind: k, options: %{cards: [c]}}) when k in [:scry, :surveil] do
    other = if k == :scry, do: :bottom, else: :graveyard
    [%{other => [], top: ids([c])}, %{other => ids([c]), top: []}]
  end

  def choices(%{kind: k, options: %{cards: [_, _ | _] = cards}}) when k in [:scry, :surveil] do
    other = if k == :scry, do: :bottom, else: :graveyard
    {:scry_seq, ids(cards), other}
  end

  def choices(%{kind: k, options: o}) when k in [:discard, :cleanup_discard, :mulligan_bottom] do
    count = Map.get(o, :count, 1)

    if o[:optional?] && count > 1,
      do: :delegate,
      else: {:sequence, ids(o.hand), if(o[:optional?], do: 0, else: count), count}
  end

  def choices(%{kind: k, options: o}) when k in [:pay_cost_objects, :sacrifice_objects] do
    count = o[:count] || o[:min] || 1

    if o[:mode] == :min_total_power or (o[:optional?] == true and count > 1),
      do: :delegate,
      else: {:sequence, ids(o.candidates), if(o[:optional?], do: 0, else: count), count}
  end

  def choices(%{kind: k, options: o}) when k in [:choose_objects, :search_library] do
    ids = ids(o[:candidates] || o[:cards] || [])
    max = if k == :search_library, do: 1, else: length(ids)
    {:sequence, ids, o[:min] || 0, o[:max] || max}
  end

  def choices(%{kind: k, options: o}) when k in [:order_graveyard_cards, :order_library_cards] do
    n = length(o.cards)
    {:sequence, ids(o.cards), n, n}
  end

  def choices(_), do: :delegate

  defp ids(xs),
    do:
      Enum.map(xs, fn
        %{object_id: id} -> id
        id when is_integer(id) -> id
      end)
end

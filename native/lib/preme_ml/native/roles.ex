defmodule PremeMl.Native.Roles do
  @moduledoc false

  @object_select_kinds [
    :legend_rule,
    :discard,
    :cleanup_discard,
    :mulligan_bottom,
    :pay_cost_objects,
    :sacrifice_objects,
    :choose_objects,
    :search_library,
    :order_library_cards,
    :order_graveyard_cards
  ]

  def resolve(%{kind: :priority}, a) when is_tuple(a) do
    variant =
      case a do
        {:cast_spell, _, %{using: mode}} -> mode
        {:special_action, _, kind, _} -> kind
        _ -> nil
      end

    {{elem(a, 0), variant}, elem(a, 1), nil}
  end

  def resolve(%{kind: :declare_attackers, source: id}, nil), do: {:hold, id, nil}
  def resolve(%{kind: :declare_attackers, source: id}, target), do: {:attack, id, target}

  def resolve(%{kind: :declare_blockers, source: id}, nil), do: {:hold, id, nil}
  def resolve(%{kind: :declare_blockers, source: id}, [aid]), do: {:block, id, {:object, aid}}
  def resolve(%{kind: :declare_blockers, source: id}, [aid | _]), do: {:block, id, {:object, aid}}

  def resolve(%{kind: :choose_targets, source: id}, []), do: {:hold, id, nil}
  def resolve(%{kind: :choose_targets, source: id}, nil), do: {:hold, id, nil}
  def resolve(%{kind: :choose_targets, source: id}, [t]), do: {:target, id, t}

  def resolve(%{kind: :choose_targets, source: id}, {k, _} = t) when k in [:object, :player],
    do: {:target, id, t}

  def resolve(%{kind: :choose_modes, source: id}, nil), do: {:hold, id, nil}
  def resolve(%{kind: :choose_modes, source: id}, [m]) when is_integer(m), do: {:mode, id, nil}
  def resolve(%{kind: :choose_modes, source: id}, m) when is_integer(m), do: {:mode, id, nil}

  def resolve(%{kind: :choose_x, source: id}, x) when is_integer(x), do: {:choose_x, id, nil}

  def resolve(%{kind: k, source: id}, p) when k in [:choose_player, :choose_starting_player],
    do: {:choose, id, {:player, p}}

  def resolve(%{kind: :choose_attach, source: id}, t), do: {:target, id, t}

  def resolve(%{kind: k, source: id}, _)
      when k in [
             :choose_additional_cost,
             :choose_cast_plan,
             :choose_hybrid,
             :choose_color,
             :choose_option,
             :choose_pile
           ],
      do: {k, id, nil}

  def resolve(%{source: id}, {:cast, oid}), do: {:cast, id, {:object, oid}}

  def resolve(%{kind: k, source: id}, oid) when k in @object_select_kinds and is_integer(oid),
    do: {:select, id, {:object, oid}}

  def resolve(%{source: id}, {:top, oid}) when is_integer(oid), do: {:top, id, {:object, oid}}
  def resolve(%{source: id}, {:bury, oid}) when is_integer(oid), do: {:bury, id, {:object, oid}}
  def resolve(%{source: id}, %{top: [oid]}), do: {:top, id, {:object, oid}}
  def resolve(%{source: id}, %{top: [], bottom: [oid]}), do: {:bury, id, {:object, oid}}
  def resolve(%{source: id}, %{top: [], graveyard: [oid]}), do: {:bury, id, {:object, oid}}
  def resolve(%{source: id}, %{top: []}), do: {:bury, id, nil}
  def resolve(%{source: id}, nil), do: {:hold, id, nil}
  def resolve(%{source: id}, t) when is_tuple(t), do: {:select, id, t}
  def resolve(%{source: id}, a), do: {a, id, nil}
end

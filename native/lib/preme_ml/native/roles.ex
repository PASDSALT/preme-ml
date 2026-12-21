defmodule PremeMl.Native.Roles do
  @moduledoc false
  def resolve(%{kind: :priority}, a) when is_tuple(a) do
    variant =
      case a do
        {:cast_spell, _, %{using: mode}} -> mode
        {:special_action, _, kind, _} -> kind
        _ -> nil
      end

    {{elem(a, 0), variant}, elem(a, 1), nil}
  end

  def resolve(%{kind: :declare_blockers, source: id}, [aid]), do: {:block, id, {:object, aid}}
  def resolve(%{kind: :choose_targets, source: id}, [t]), do: {:target, id, t}

  def resolve(%{kind: k, source: id}, p) when k in [:choose_player, :choose_starting_player],
    do: {:choose, id, {:player, p}}

  def resolve(%{source: id}, {:cast, oid}), do: {:cast, id, {:object, oid}}

  def resolve(%{kind: k, source: id}, oid) when is_integer(oid) and k != :choose_x,
    do: {:select, id, {:object, oid}}

  def resolve(%{source: id}, %{top: [oid]}), do: {:top, id, {:object, oid}}
  def resolve(%{source: id}, %{top: []}), do: {:bury, id, nil}
  def resolve(%{source: id}, nil), do: {:hold, id, nil}
  def resolve(%{source: id}, t) when is_tuple(t), do: {:select, id, t}
  def resolve(%{source: id}, a), do: {a, id, nil}
end

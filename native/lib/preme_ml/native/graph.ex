defmodule PremeMl.Native.Graph do
  @moduledoc """
  Sparse, variable-size input for the native graph policy. Each card and
  player receives its neighbors' features over directed, typed edges.
  Relation-specific input weights are shared across nodes. Object and
  player IDs only index the graph. No vocabulary of card names is needed.
  """
  alias PremeMl.Native.Roles

  def encode(%{state: %{version: 1} = s} = r) do
    cards = for {id, c} <- s.nodes, into: %{}, do: {{:object, id}, card(c, s.viewer)}

    nodes =
      Enum.reduce(s.players, cards, fn {id, p}, nodes ->
        f =
          tags([{:player, id == s.viewer}]) ++
            numbers(p, life: 20, hand_size: 7, library_size: 60) ++ mana(:pool, p.mana_pool)

        Map.put(nodes, {:player, id}, f)
      end)

    assignments =
      case r.assigned do
        xs when is_list(xs) ->
          for id <- xs, do: {id, :chosen, {:player, s.viewer}}

        m ->
          for {id, t} <- m,
              dest <- List.wrap(t),
              do: {id, :assigned, if(is_integer(dest), do: {:object, dest}, else: dest)}
      end

    graph =
      Enum.reduce(s.edges ++ assignments, nodes, fn {id, k, t}, acc ->
        from = {:object, id}

        if Map.has_key?(nodes, from) and Map.has_key?(nodes, t) do
          acc |> message(from, {:out, k}, nodes[t]) |> message(t, {:in, k}, nodes[from])
        else
          acc
        end
      end)

    context =
      tags([{:kind, r.kind}, {:active, s.active == s.viewer}, {:phase, s.phase}, {:step, s.step}]) ++
        [turn: min(s.turn, 30) / 15] ++
        for e <- s.events, is_atom(e[:type]), do: {{:event, e[:type]}, 0.15}

    actions =
      for a <- r.actions do
        {verb, src, dst} = Roles.resolve(r, a)

        extra =
          case a do
            {:activate_ability, oid, id} ->
              node = s.nodes[oid] || %{}
              ability = Enum.find(node[:printed] || [], &(&1[:id] == id))

              if ability,
                do: Enum.map(mechanics(ability), fn {k, x} -> {{:activate, k}, x} end),
                else: []

            {:cast_spell, _, %{face: f}} ->
              [{{:face, f}, 1.0}]

            _ ->
              []
          end

        {tags([{:verb, verb}, {:choice, r.kind, verb}]) ++ Enum.sort(extra), {:object, src}, dst}
      end

    {Map.new(graph, fn {id, f} -> {id, Enum.sort(f)} end), Enum.sort(context), actions}
  end

  defp message(acc, id, rel, features) do
    msg = for {k, v} <- features, do: {{rel, k}, v}
    Map.update!(acc, id, &(msg ++ &1))
  end

  defp card(c, me) do
    tags([{:zone, c.zone}, {:controller, c[:controller_id] == me}, {:owner, c[:owner_id] == me}]) ++
      tags(for k <- [:tapped?, :face_down?, :token?, :summoning_sick?], c[k], do: k) ++
      tags(for t <- c[:types] || [], do: {:type, t}) ++
      tags(for t <- c[:colors] || [], do: {:color, t}) ++
      tags(for k <- c[:keywords] || [], is_atom(k), do: {:keyword, k}) ++
      tags(for a <- c.abilities, do: {:live, a.kind}) ++
      numbers(c, mana_value: 6, power: 6, toughness: 6, damage_marked: 5, loyalty: 6, position: 8) ++
      mana(:cost, c[:mana_cost]) ++ Enum.flat_map(c.printed, &mechanics/1)
  end

  defp mechanics(a) do
    effects =
      case a[:effect] do
        op when is_tuple(op) and tuple_size(op) > 0 and is_atom(elem(op, 0)) ->
          tags([{:effect, elem(op, 0)}])

        _ ->
          []
      end

    effects ++
      Enum.flat_map(List.wrap(a[:cost]), fn
        {:mana, c} -> mana(:ability_cost, c)
        _ -> []
      end)
  end

  defp tags(xs), do: for(k <- xs, do: {k, 1.0})

  defp numbers(c, fields),
    do: for({k, d} <- fields, is_number(c[k]), c[k] != 0, do: {k, min(2.0, max(-2.0, c[k] / d))})

  defp mana(label, m) when is_map(m),
    do: for({k, v} <- m, is_number(v), v > 0, do: {{label, k}, min(v, 6) / 3})

  defp mana(_, _), do: []
end

defmodule PremeMl.Native.Graph do
  @moduledoc """
  Sparse, variable-size input for the native graph policy. Each card and
  player receives its neighbors' features over directed, typed edges.
  Relation-specific input weights are shared across nodes. Object and
  player IDs only index the graph. No vocabulary of card names is needed.
  """
  alias PremeMl.Native.{IR, Roles}

  @object_assigned_kinds [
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

  def encode(%{state: %{version: v} = s} = r) when v in [1, 2] do
    cards = for {id, c} <- s.nodes, into: %{}, do: {{:object, id}, card(c, s.viewer)}

    nodes =
      Enum.reduce(s.players, cards, fn {id, p}, nodes ->
        supply = p[:mana_supply] || %{}

        f =
          tags([{:player, id == s.viewer}]) ++
            numbers(p, life: 20, hand_size: 7, library_size: 60) ++
            numbers(supply, total_lands: 8, untapped_lands: 8, untapped_sources: 8) ++
            mana(:pool, p[:mana_pool]) ++
            mana(:supply, Map.take(supply, [:W, :U, :B, :R, :G, :C, :any])) ++
            counters(:player_counter, p[:counters])

        Map.put(nodes, {:player, id}, f)
      end)

    assignments = assigned_edges(r.kind, r.assigned, s.viewer)

    graph =
      Enum.reduce(s.edges ++ assignments, nodes, fn {id, k, t}, acc ->
        from = if match?({_, _}, id), do: id, else: {:object, id}

        if Map.has_key?(nodes, from) and Map.has_key?(nodes, t) do
          acc |> message(from, {:out, k}, nodes[t]) |> message(t, {:in, k}, nodes[from])
        else
          acc
        end
      end)

    prompt = s[:prompt] || %{}
    combat = s[:combat] || %{}

    context =
      tags([{:kind, r.kind}, {:active, s.active == s.viewer}, {:phase, s.phase}, {:step, s.step}]) ++
        tags(for k <- [:optional?, :has_x?], prompt[k], do: {:prompt, k}) ++
        tags(
          for k <- [:attackers_declared?, :blockers_declared?],
              combat[k],
              do: {:combat, k}
        ) ++
        if(s.viewer in List.wrap(s[:passed]), do: [{{:passed, :me}, 1.0}], else: []) ++
        [turn: min(s.turn, 30) / 15] ++
        numbers(prompt, min: 4, max: 4, count: 4, face_down_count: 4) ++
        event_features(s[:events] || [], s.viewer)

    actions =
      for a <- r.actions do
        {verb, src, dst} = Roles.resolve(r, a)
        extra = action_extra(r, a, s)
        {tags([{:verb, verb}, {:choice, r.kind, verb}]) ++ Enum.sort(extra), {:object, src}, dst}
      end

    {Map.new(graph, fn {id, f} -> {id, Enum.sort(f)} end), Enum.sort(context), actions}
  end

  defp assigned_edges(kind, xs, viewer) when is_list(xs) do
    cond do
      kind in @object_assigned_kinds ->
        for id <- xs, is_integer(id), do: {{:object, id}, :chosen, {:player, viewer}}

      kind == :choose_targets ->
        for t <- xs,
            match?({k, _} when k in [:object, :player], t),
            do: {t, :chosen, {:player, viewer}}

      true ->
        []
    end
  end

  defp assigned_edges(kind, m, viewer) when is_map(m) and kind in [:scry, :surveil] do
    top =
      for id <- Map.get(m, :top, []),
          is_integer(id),
          do: {{:object, id}, :chosen, {:player, viewer}}

    other_key = if kind == :scry, do: :bottom, else: :graveyard

    bury =
      for id <- Map.get(m, other_key, []),
          is_integer(id),
          do: {{:object, id}, :assigned, {:player, viewer}}

    top ++ bury
  end

  defp assigned_edges(_kind, m, _viewer) when is_map(m) do
    for {id, t} <- m,
        is_integer(id),
        dest <- List.wrap(t),
        dest_ref = if(is_integer(dest), do: {:object, dest}, else: dest),
        match?({k, _} when k in [:object, :player], dest_ref),
        do: {{:object, id}, :assigned, dest_ref}
  end

  defp assigned_edges(_, _, _), do: []

  defp event_features(events, viewer) do
    for e <- events, is_atom(e[:type]) do
      actor = e[:active_player_id] || e[:player_id] || e[:controller_id]
      mine? = if is_nil(actor), do: :none, else: actor == viewer
      {{:event, mine?, e[:type]}, 0.15}
    end
  end

  defp action_extra(%{kind: :choose_x}, x, _s) when is_integer(x) do
    [{{:x_val}, min(x, 12) / 6}, {{:x_zero}, if(x == 0, do: 1.0, else: 0.0)}]
  end

  defp action_extra(%{kind: :choose_modes, source: src}, a, s) do
    mode_id =
      case a do
        [m] when is_integer(m) -> m
        m when is_integer(m) -> m
        _ -> nil
      end

    if is_integer(mode_id) do
      node = s.nodes[src] || %{}

      mode_spec =
        Enum.find_value(node[:printed] || [], fn ab ->
          Enum.find(List.wrap(ab[:modes]), &(&1[:id] == mode_id))
        end)

      mode_feats =
        if mode_spec do
          ir = IR.extract_ability(mode_spec)
          Enum.map(ir.effects, &{{:mode_effect, &1}, 1.0})
        else
          []
        end

      [{{:mode_id, mode_id}, 1.0} | mode_feats]
    else
      []
    end
  end

  defp action_extra(%{kind: k}, a, _s)
       when k in [
              :choose_additional_cost,
              :choose_cast_plan,
              :choose_hybrid,
              :choose_color,
              :choose_option,
              :choose_pile
            ] do
    [{{:choice_val, k, a}, 1.0}]
  end

  defp action_extra(_r, {:activate_ability, oid, id}, s) do
    node = s.nodes[oid] || %{}
    ability = Enum.find(node[:printed] || [], &(&1[:id] == id))

    if ability do
      ir = IR.extract_ability(ability)

      Enum.map(ir.effects, &{{:activate, {:effect, &1}}, 1.0}) ++
        Enum.map(ir.costs, &{{:activate_cost, &1}, 1.0}) ++
        Enum.map(ir.mana_colors, &{{:activate_mana, &1}, 1.0}) ++
        mana(:ability_cost, ir.mana_cost)
    else
      []
    end
  end

  defp action_extra(_r, {:cast_spell, _, %{face: f}}, _s), do: [{{:face, f}, 1.0}]
  defp action_extra(_, _, _), do: []

  defp message(acc, id, rel, features) do
    msg = for {k, v} <- features, do: {{rel, k}, v}
    Map.update!(acc, id, &(msg ++ &1))
  end

  defp card(c, me) do
    ir = IR.extract_card(c)
    stack = c[:stack] || %{}

    tags([{:zone, c.zone}, {:controller, c[:controller_id] == me}, {:owner, c[:owner_id] == me}]) ++
      tags(for k <- [:tapped?, :face_down?, :token?, :summoning_sick?, :renowned?], c[k], do: k) ++
      tags(for t <- c[:types] || [], do: {:type, t}) ++
      tags(for t <- c[:supertypes] || [], do: {:supertype, t}) ++
      tags(for sub <- c[:subtypes] || [], is_binary(sub), do: {:subtype, sub}) ++
      tags(for t <- c[:colors] || [], do: {:color, t}) ++
      tags(for k <- ir.keywords, do: {:keyword, k}) ++
      tags(for a <- c[:abilities] || [], do: {:live, a.kind}) ++
      tags(for k <- ir.ability_kinds, do: {:printed_kind, k}) ++
      tags(for ev <- ir.trigger_events, do: {:trigger, ev}) ++
      tags(for cost <- ir.costs, do: {:non_mana_cost, cost}) ++
      tags(for eff <- ir.effects, do: {:effect, eff}) ++
      tags(for col <- ir.mana_colors, do: {:produces, col}) ++
      numbers(c, mana_value: 6, power: 6, toughness: 6, damage_marked: 5, loyalty: 6, position: 8) ++
      numbers(stack, x_value: 6) ++
      mana(:cost, c[:mana_cost]) ++
      counters(:counter, c[:counters])
  end

  defp counters(label, m) when is_map(m) do
    for {k, v} <- m, is_number(v), v > 0 do
      {{label, normalize_counter_key(k)}, min(v, 8) / 4}
    end
  end

  defp counters(_, _), do: []

  defp normalize_counter_key("+1/+1"), do: :p1p1
  defp normalize_counter_key("-1/-1"), do: :m1m1
  defp normalize_counter_key("loyalty"), do: :loyalty
  defp normalize_counter_key("charge"), do: :charge
  defp normalize_counter_key("time"), do: :time
  defp normalize_counter_key("poison"), do: :poison
  defp normalize_counter_key(k) when is_atom(k), do: k
  defp normalize_counter_key(_), do: :other

  defp tags(xs), do: for(k <- xs, do: {k, 1.0})

  defp numbers(c, fields),
    do: for({k, d} <- fields, is_number(c[k]), c[k] != 0, do: {k, min(2.0, max(-2.0, c[k] / d))})

  defp mana(label, m) when is_map(m),
    do: for({k, v} <- m, is_number(v), v > 0, do: {{label, k}, min(v, 6) / 3})

  defp mana(_, _), do: []
end

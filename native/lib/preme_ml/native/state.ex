defmodule PremeMl.Native.State do
  @moduledoc """
  Versioned graph built exclusively from an engine player projection and
  that seat's filtered events. IDs join nodes and edges within a decision.
  Printed rules are supplemental and distinct from live characteristics.
  """
  @fields ~w(owner_id controller_id kind face_down? tapped? damage_marked counters
    power toughness loyalty defense mana_cost mana_value types supertypes subtypes
    colors keywords token? renowned? summoning_sick?)a

  def build(view, events, store) do
    me = view.viewer_id

    players =
      Map.new(view.players, fn {pid, p} ->
        hand = if pid == me, do: length(p.hand), else: count(p.hand)

        {pid,
         Map.merge(Map.take(p, [:life, :counters, :mana_pool]), %{
           hand_size: hand,
           library_size: count(p.library)
         })}
      end)

    zones =
      for z <- [:battlefield, :stack, :exile, :command, :entering_battlefield],
          do: {z, List.wrap(view[z])}

    private = [{:hand, view.players[me].hand}]

    public =
      Enum.flat_map(view.players, fn {_, p} ->
        [{:graveyard, p.graveyard}, {:library_top, List.wrap(get_in(p, [:library, :top]))}]
      end)

    # Explicit prompt reveals include searches and looks. Retain only
    # search candidates and never use the order of a searched library.
    prompt = view[:pending_prompt] || %{}
    opts = prompt[:options] || %{}

    revealed =
      case prompt[:kind] do
        :search_library ->
          ids = MapSet.new(opts[:candidates] || [])
          Enum.filter(opts[:library] || [], &MapSet.member?(ids, &1.object_id))

        k
        when k in [
               :scry,
               :surveil,
               :order_library_cards,
               :order_graveyard_cards,
               :choose_cast_from_exile
             ] ->
          opts[:cards]

        k when k in [:pay_cost_objects, :sacrifice_objects, :choose_objects, :legend_rule] ->
          opts[:candidates] || opts[:cards]

        _ ->
          []
      end

    cards =
      for {zone, xs} <- [{:prompt, revealed || []}] ++ zones ++ public ++ private,
          {c, i} <- Enum.with_index(xs),
          is_map(c),
          is_integer(c[:object_id]),
          do: {c.object_id, zone, i, c}

    nodes =
      Map.new(cards, fn {id, z, i, c} ->
        node = card(c, store) |> Map.put(:zone, z)
        {id, if(z in [:stack, :graveyard], do: Map.put(node, :position, i), else: node)}
      end)

    attachments =
      for {id, _, _, %{attached_to: t}} <- cards,
          is_integer(t),
          do: {id, :attached_to, {:object, t}}

    targets =
      for {id, :stack, _, c} <- cards,
          t <- List.wrap(get_in(c, [:stack_info, :targets])),
          dest = ref(t),
          dest != nil,
          do: {id, :targets, dest}

    sources =
      for {id, :stack, _, c} <- cards,
          source = get_in(c, [:stack_info, :source, :object_id]),
          is_integer(source),
          do: {id, :source, {:object, source}}

    attacks = get_in(view, [:combat, :attackers]) || []
    attacking = for a <- attacks, do: {a.attacker_id, :attacks, ref(a.target)}
    blocking = for a <- attacks, b <- a.blocked_by, do: {b, :blocks, {:object, a.attacker_id}}

    %{
      version: 1,
      viewer: me,
      players: players,
      nodes: nodes,
      edges: attachments ++ sources ++ targets ++ attacking ++ blocking,
      prompt:
        Map.take(opts, [:min, :max, :count, :min_targets, :max_targets, :optional?, :has_x?]),
      phase: view.phase,
      step: view.step,
      turn: view.turn_number,
      active: view.active_player_id,
      priority: view.priority_player_id,
      passed: view[:passed_priority],
      combat:
        Map.take(view.combat || %{}, [:damage_step, :attackers_declared?, :blockers_declared?]),
      blocked: for(a <- attacks, a[:blocked?], do: a.attacker_id),
      events:
        Enum.map(
          events,
          &Map.take(&1, [
            :type,
            :player_id,
            :controller_id,
            :object_id,
            :amount,
            :from_zone,
            :to_zone,
            :phase,
            :step
          ])
        )
    }
  end

  defp count(%{count: n}), do: n
  defp count(xs) when is_list(xs), do: length(xs)

  defp ref(%{player_id: p}), do: {:player, p}
  defp ref(%{object_id: id}), do: {:object, id}
  defp ref({k, _} = r) when k in [:object, :player], do: r
  defp ref(_), do: nil

  defp card(c, store) do
    # The projection masks face-down characteristics. Never use the
    # printed definition or private face-up fields for such an object.
    printed =
      with false <- c[:face_down?] == true,
           false <- c[:token?] == true,
           name when is_binary(name) <- c[:name],
           {:ok, defn} <- Preme.CardStore.fetch_by_name(store, name) do
        for a <- defn.abilities, is_map(a) do
          data =
            a
            |> Map.take([:kind, :cost, :effect, :event, :condition, :targets, :keywords, :modes])
            |> mechanical()

          Map.merge(data, Map.take(a, [:id]))
        end
      else
        _ -> []
      end

    live = for a <- c[:abilities] || [], do: Map.take(a, [:id, :kind, :granted?, :from_keyword?])
    stack = Map.take(c[:stack_info] || %{}, [:kind, :ability_id, :x_value, :hybrid_choice])
    Map.merge(Map.take(c, @fields), %{abilities: live, printed: printed, stack: stack})
  end

  # Keep operation tags, parameters and nesting. Strip display fields
  # even inside compiled branches (modes, target specs, etc.).
  defp mechanical(x) when is_tuple(x),
    do: x |> Tuple.to_list() |> Enum.map(&mechanical/1) |> List.to_tuple()

  defp mechanical(x) when is_list(x), do: Enum.map(x, &mechanical/1)

  defp mechanical(x) when is_map(x) do
    for {k, v} <- Map.to_list(x),
        is_atom(k),
        k not in [:__struct__, :text, :name, :description, :label, :line, :id],
        into: %{},
        do: {k, mechanical(v)}
  end

  defp mechanical(x) when is_atom(x) or is_number(x), do: x
  defp mechanical(_), do: nil
end

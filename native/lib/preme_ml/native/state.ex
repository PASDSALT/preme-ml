defmodule PremeMl.Native.State do
  @moduledoc """
  Versioned graph built exclusively from an engine player projection and
  that seat's filtered events. IDs join nodes and edges within a decision.
  Printed rules are supplemental (fetched via `Preme.CardStore.fetch_face_abilities/2`
  and scrubbed via `Preme.IR.mechanical_abilities/1`) and distinct from live
  engine characteristics (`summoning_sick?`, `repeatable_mana_colors`,
  `keyword_spec`, and per-player `mana_supply`).
  """
  alias Preme.{CardStore, Projection}
  alias PremeMl.Native.IR

  @fields ~w(owner_id controller_id kind face_down? tapped? damage_marked counters
    power toughness loyalty defense mana_cost mana_value types supertypes subtypes
    colors keywords keyword_spec repeatable_mana_colors token? renowned?
    summoning_sick?)a

  @ability_fields ~w(id kind cost effect event condition targets keywords modes
    mode_count allow_repeat_modes? modifications statics filter other_filter
    applies_to replace_with pattern modification source_zones timing
    activation_condition trigger_condition max_per_turn sacrificer mana amount
    choice count action cycling? equip? affinity? unearth? encore? ninjutsu?
    echo? cumulative_upkeep? megamorph? station?)a

  @prompt_fields ~w(min max count min_targets max_targets optional? has_x?
    allow_repeat? face_down_count source_kind)a

  def build(view, events, store) do
    me = view.viewer_id

    zones =
      for z <- [:battlefield, :stack, :exile, :command, :entering_battlefield],
          do: {z, List.wrap(view[z])}

    private = [{:hand, List.wrap(view.players[me].hand)}]

    public =
      Enum.flat_map(view.players, fn {_, p} ->
        [
          {:graveyard, List.wrap(p.graveyard)},
          {:library_top, List.wrap(get_in(p, [:library, :top]))}
        ]
      end)

    # Explicit prompt reveals include searches and looks. Retain only
    # search candidates and never use the order of a searched library.
    prompt = view[:pending_prompt] || %{}
    opts = prompt[:options] || %{}
    revealed = prompt_revealed_cards(prompt, opts)

    cards =
      for {zone, xs} <- [{:prompt, revealed}] ++ zones ++ public ++ private,
          {c, i} <- Enum.with_index(xs),
          is_map(c),
          is_integer(c[:object_id]),
          do: {c.object_id, zone, i, c}

    nodes =
      Map.new(cards, fn {id, z, i, c} ->
        node = card(c, store) |> Map.put(:zone, z)
        {id, if(z in [:stack, :graveyard], do: Map.put(node, :position, i), else: node)}
      end)

    players =
      Map.new(view.players, fn {pid, p} ->
        hand = if pid == me, do: length(List.wrap(p.hand)), else: count(p.hand)

        mana_supply =
          case p[:mana_supply] do
            %{} = ms when map_size(ms) > 0 -> ms
            _ -> IR.mana_supply(nodes, pid)
          end

        {pid,
         Map.merge(Map.take(p, [:life, :counters, :mana_pool]), %{
           hand_size: hand,
           library_size: count(p.library),
           mana_supply: mana_supply
         })}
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

    prompt_meta =
      opts
      |> Map.take(@prompt_fields)
      |> maybe_put(:constraint, get_in(opts, [:spec, :constraint]))

    %{
      version: 2,
      viewer: me,
      players: players,
      nodes: nodes,
      edges: attachments ++ sources ++ targets ++ attacking ++ blocking,
      prompt: prompt_meta,
      phase: view.phase,
      step: view.step,
      turn: view.turn_number,
      active: view.active_player_id,
      priority: view.priority_player_id,
      passed: view[:passed_priority],
      combat:
        Map.take(view.combat || %{}, [:damage_step, :attackers_declared?, :blockers_declared?]),
      blocked: for(a <- attacks, a[:blocked?], do: a.attacker_id),
      events: Enum.map(events, &sanitize_event/1)
    }
  end

  @doc """
  Builds graphs for multiple viewers from a single shared characteristics
  snapshot via `Preme.Projection.for_players/2`.
  """
  def build_for_players(game_state, viewers, events_by_player, store)
      when is_list(viewers) and is_map(events_by_player) do
    views = Projection.for_players(game_state, viewers)

    Map.new(viewers, fn pid ->
      {pid, build(Map.fetch!(views, pid), Map.get(events_by_player, pid, []), store)}
    end)
  end

  @doc """
  Removes derived `:summoning_sick?` flags and recomputes `mana_supply` without
  them, allowing `Rollout` replay verification to match legacy captured states
  whose policy callbacks skipped auto-passed turns.
  """
  def strip_derived_sickness(%{nodes: nodes, players: players} = state) do
    clean_nodes = Map.new(nodes, fn {id, n} -> {id, Map.delete(n, :summoning_sick?)} end)

    clean_players =
      Map.new(players, fn {pid, p} ->
        {pid, Map.put(p, :mana_supply, IR.mana_supply(clean_nodes, pid))}
      end)

    %{state | nodes: clean_nodes, players: clean_players}
  end

  defp prompt_revealed_cards(%{kind: :search_library} = prompt, opts) do
    ids = MapSet.new(opts[:candidates] || [])
    source = prompt[:revealed_cards] || opts[:library] || []
    Enum.filter(source, &(is_map(&1) and MapSet.member?(ids, &1[:object_id])))
  end

  defp prompt_revealed_cards(prompt, opts) do
    from_facts =
      case prompt[:revealed_cards] do
        xs when is_list(xs) -> xs
        _ -> []
      end

    from_opts =
      case prompt[:kind] do
        :choose_pile ->
          opts[:face_up] || []

        k
        when k in [
               :scry,
               :surveil,
               :order_library_cards,
               :order_graveyard_cards,
               :choose_cast_from_exile
             ] ->
          opts[:cards] || []

        k when k in [:pay_cost_objects, :sacrifice_objects, :choose_objects, :legend_rule] ->
          (opts[:candidates] || opts[:cards] || []) ++ (opts[:revealed_hand] || [])

        _ ->
          []
      end

    (from_facts ++ from_opts)
    |> Enum.filter(&(is_map(&1) and is_integer(&1[:object_id])))
    |> Enum.uniq_by(& &1.object_id)
  end

  defp maybe_put(map, _k, nil), do: map
  defp maybe_put(map, k, v), do: Map.put(map, k, v)

  defp count(%{count: n}), do: n
  defp count(xs) when is_list(xs), do: length(xs)
  defp count(_), do: 0

  defp ref(%{player_id: p}), do: {:player, p}
  defp ref(%{object_id: id}), do: {:object, id}
  defp ref({k, _} = r) when k in [:object, :player], do: r
  defp ref(_), do: nil

  defp sanitize_event(ev) when is_map(ev) do
    base =
      Map.take(ev, [
        :type,
        :actor_player_id,
        :player_id,
        :active_player_id,
        :controller_id,
        :object_id,
        :new_object_id,
        :amount,
        :delta,
        :from,
        :to,
        :from_zone,
        :to_zone,
        :phase,
        :step
      ])

    base =
      case ev[:card] do
        %{object_id: oid} = c ->
          Map.put(base, :card, Map.take(c, [:object_id, :controller_id]))
          |> Map.put_new(:object_id, oid)

        _ ->
          base
      end

    base =
      case ev[:target] do
        %{player_id: pid} when not is_nil(pid) -> Map.put(base, :target_player_id, pid)
        _ -> base
      end

    case ev[:cards] do
      xs when is_list(xs) ->
        Map.put(
          base,
          :cards,
          Enum.map(xs, &if(is_map(&1), do: Map.take(&1, [:object_id, :controller_id]), else: %{}))
        )

      _ ->
        base
    end
  end

  defp sanitize_event(_), do: %{}

  defp card(c, store) do
    # The projection masks face-down characteristics. Never use the
    # printed definition or private face-up fields for such an object.
    printed =
      with false <- c[:face_down?] == true,
           false <- c[:token?] == true,
           name when is_binary(name) <- c[:name],
           {:ok, abilities} <- CardStore.fetch_face_abilities(store, name) do
        abilities
        |> Preme.IR.mechanical_abilities()
        |> Enum.filter(&is_map/1)
        |> Enum.map(&Map.take(&1, @ability_fields))
      else
        _ -> []
      end

    live = for a <- c[:abilities] || [], do: Map.take(a, [:id, :kind, :granted?, :from_keyword?])
    stack = Map.take(c[:stack_info] || %{}, [:kind, :ability_id, :x_value, :hybrid_choice])
    Map.merge(Map.take(c, @fields), %{abilities: live, printed: printed, stack: stack})
  end
end

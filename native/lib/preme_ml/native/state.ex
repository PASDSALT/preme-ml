defmodule PremeMl.Native.State do
  @moduledoc """
  Versioned graph built exclusively from an engine player projection and
  that seat's filtered events. IDs join nodes and edges within a decision.
  Printed rules are supplemental and distinct from live characteristics.
  """
  alias PremeMl.Native.IR

  @fields ~w(owner_id controller_id kind face_down? tapped? damage_marked counters
    power toughness loyalty defense mana_cost mana_value types supertypes subtypes
    colors keywords token? renowned? summoning_sick?)a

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

    revealed =
      case prompt[:kind] do
        :search_library ->
          ids = MapSet.new(opts[:candidates] || [])
          Enum.filter(opts[:library] || [], &MapSet.member?(ids, &1.object_id))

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
          opts[:cards]

        k when k in [:pay_cost_objects, :sacrifice_objects, :choose_objects, :legend_rule] ->
          (opts[:candidates] || opts[:cards] || []) ++ (opts[:revealed_hand] || [])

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

    players =
      Map.new(view.players, fn {pid, p} ->
        hand = if pid == me, do: length(List.wrap(p.hand)), else: count(p.hand)

        {pid,
         Map.merge(Map.take(p, [:life, :counters, :mana_pool]), %{
           hand_size: hand,
           library_size: count(p.library),
           mana_supply: IR.mana_supply(nodes, pid)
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
  Removes derived `:summoning_sick?` flags and recomputes `mana_supply` without
  them, allowing `Rollout` replay verification to match `Runner`-captured states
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
           {:ok, abilities} <- fetch_abilities(store, name) do
        for a <- abilities, is_map(a) do
          a
          |> Map.take(@ability_fields)
          |> mechanical(true)
        end
      else
        _ -> []
      end

    live = for a <- c[:abilities] || [], do: Map.take(a, [:id, :kind, :granted?, :from_keyword?])
    stack = Map.take(c[:stack_info] || %{}, [:kind, :ability_id, :x_value, :hybrid_choice])
    Map.merge(Map.take(c, @fields), %{abilities: live, printed: printed, stack: stack})
  end

  defp fetch_abilities(store, name) do
    case Preme.CardStore.fetch_by_name(store, name) do
      {:ok, defn} ->
        faces = defn.faces || []

        if faces != [] and String.contains?(name, " // ") do
          {:ok, Enum.flat_map(faces, &(&1.abilities || []))}
        else
          {:ok, defn.abilities || []}
        end

      _ ->
        # Fallback for multi-face cards projected under a single face name (e.g. Adventure / MDFC back face)
        Enum.find_value(Map.get(store, :by_name, %{}), :error, fn {full_name, defn} ->
          if is_binary(full_name) and String.contains?(full_name, " // ") do
            case Enum.find(defn.faces || [], &(&1.name == name)) do
              %{abilities: abs} ->
                {:ok, abs || []}

              nil ->
                if name in String.split(full_name, " // "),
                  do: {:ok, defn.abilities || []},
                  else: nil
            end
          else
            nil
          end
        end)
    end
  end

  # Keep operation tags, parameters, nesting, and structural IDs (ability/mode/target IDs).
  # Strip display prose and scrub card-name tuples so no card names ever leak into IR.
  # Allow strings ONLY in explicit mechanical positions (counter names & subtypes).
  defp mechanical({:name, _}, _), do: {:name, nil}
  defp mechanical({:set_name, _}, _), do: {:set_name, nil}
  defp mechanical({:any_number_in_deck, _}, _), do: {:any_number_in_deck, nil}
  defp mechanical({:max_in_deck, _, n}, _), do: {:max_in_deck, nil, n}
  defp mechanical({:subtype, s}, _) when is_binary(s), do: {:subtype, s}
  defp mechanical({:typecycling, s}, _) when is_binary(s), do: {:typecycling, s}

  defp mechanical({:modify_counters, op, subj, kind, amt}, keep_id?) when is_binary(kind) do
    {:modify_counters, mechanical(op, keep_id?), mechanical(subj, keep_id?), kind,
     mechanical(amt, keep_id?)}
  end

  defp mechanical({:lki_counter_count, subj, kind}, keep_id?) when is_binary(kind) do
    {:lki_counter_count, mechanical(subj, keep_id?), kind}
  end

  defp mechanical({:player_counter_cmp, kind, cmp, n}, keep_id?) when is_binary(kind) do
    {:player_counter_cmp, kind, mechanical(cmp, keep_id?), mechanical(n, keep_id?)}
  end

  defp mechanical(x, keep_id?) when is_tuple(x),
    do: x |> Tuple.to_list() |> Enum.map(&mechanical(&1, keep_id?)) |> List.to_tuple()

  defp mechanical(x, keep_id?) when is_list(x),
    do: Enum.map(x, &mechanical(&1, keep_id?))

  defp mechanical(x, keep_id?) when is_map(x) do
    strip_keys =
      if keep_id?,
        do: [:__struct__, :text, :name, :description, :label, :line],
        else: [:__struct__, :text, :name, :description, :label, :line, :id]

    for {k, v} <- Map.to_list(x),
        is_atom(k),
        k not in strip_keys,
        into: %{} do
      val =
        cond do
          k == :subtypes and is_list(v) ->
            Enum.filter(v, &is_binary/1)

          k == :counter_kind and is_binary(v) ->
            v

          k in [:modes, :targets] ->
            mechanical(v, true)

          true ->
            mechanical(v, false)
        end

      {k, val}
    end
  end

  defp mechanical(x, _) when is_atom(x) or is_number(x), do: x
  defp mechanical(_, _), do: nil
end

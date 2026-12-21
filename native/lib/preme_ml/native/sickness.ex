defmodule PremeMl.Native.Sickness do
  @moduledoc """
  Strictly public summoning sickness tracker derived solely from observed
  battlefield transitions, PREME filtered public events, and legal-action proofs.

  Parses PREME's exact `Preme.Projection.Events` schemas (`:turn_started` with
  `:active_player_id`, `:move_zone` with `:to` + `:new_object_id`,
  `:control_changed` with `card.object_id` + `:to`, and `:create_token` with
  `cards`), avoids tap-out false positives across unobserved turns, and clears
  opponent sickness properly when turns advance even across skipped turns.
  """

  def new do
    %{
      last_turn_by_active: %{},
      last_turn: 0,
      seen: %{},
      sick: MapSet.new()
    }
  end

  @doc """
  Only uses 100% rules-exact public proofs: non-tap mana abilities (like Skirk
  Prospector / Heritage Druid) can activate while summoning sick, so priority
  legal actions do not prove creatures awake.
  """
  def proven_awake_from_legal(_legal_actions), do: MapSet.new()

  def proven_awake_from_prompt(%{kind: :declare_attackers, options: %{candidates: cands}})
      when is_list(cands),
      do: MapSet.new(cands)

  def proven_awake_from_prompt(_), do: MapSet.new()

  @doc """
  Updates `tracker` using public `view` and filtered `events`, returning
  `{enriched_view, next_tracker}` where battlefield creatures without `:haste`
  receive `summoning_sick?: true/false` when not already provided by `view`.
  """
  def update(tracker, view, events, proven_awake \\ MapSet.new()) do
    bf = view[:battlefield]
    turn = view[:turn_number]
    active = view[:active_player_id]

    if is_list(bf) and is_integer(turn) and turn > 0 do
      last_turns = tracker.last_turn_by_active
      prev_turn = Map.get(tracker, :last_turn, 0)
      seen_prev = tracker.seen
      sick_prev = tracker.sick

      cur_ids = MapSet.new(bf, & &1.object_id)
      seen_cur = Map.take(seen_prev, MapSet.to_list(cur_ids))
      sick_cur = MapSet.intersection(sick_prev, cur_ids)

      same_turn_observed? = Map.get(last_turns, active) == turn
      new_turn_for_active? = map_size(last_turns) > 0 and not same_turn_observed?
      # If >= 2 turns elapsed since last observation, every player has started a new turn
      skipped_full_cycle? = prev_turn > 0 and turn - prev_turn >= 2

      {turns_started_players, recent_arrivals} = scan_events(events)

      {next_seen, next_sick} =
        Enum.reduce(bf, {seen_cur, sick_cur}, fn obj, {s_acc, k_acc} ->
          oid = obj.object_id
          ctrl = obj[:controller_id]
          prev_ctrl = Map.get(s_acc, oid)

          cond do
            is_boolean(obj[:summoning_sick?]) ->
              k2 =
                if obj.summoning_sick?,
                  do: MapSet.put(k_acc, oid),
                  else: MapSet.delete(k_acc, oid)

              {Map.put(s_acc, oid, ctrl), k2}

            MapSet.member?(proven_awake, oid) ->
              {Map.put(s_acc, oid, ctrl), MapSet.delete(k_acc, oid)}

            prev_ctrl == ctrl ->
              cleared? =
                (new_turn_for_active? and ctrl == active) or
                  skipped_full_cycle? or
                  MapSet.member?(turns_started_players, ctrl)

              k2 = if cleared?, do: MapSet.delete(k_acc, oid), else: k_acc
              {s_acc, k2}

            # Controller changed on a known battlefield object -> summoning sick
            prev_ctrl != nil ->
              {Map.put(s_acc, oid, ctrl), MapSet.put(k_acc, oid)}

            # Newly seen object arrived mid-turn or via explicit post-TurnStarted event
            same_turn_observed? or MapSet.member?(recent_arrivals, {oid, ctrl}) ->
              {Map.put(s_acc, oid, ctrl), MapSet.put(k_acc, oid)}

            # First sight after unobserved/auto-passed turns: assume awake
            true ->
              {Map.put(s_acc, oid, ctrl), MapSet.delete(k_acc, oid)}
          end
        end)

      next_last = if is_nil(active), do: last_turns, else: Map.put(last_turns, active, turn)

      next_tracker = %{
        last_turn_by_active: next_last,
        last_turn: max(prev_turn, turn),
        seen: next_seen,
        sick: next_sick
      }

      enriched_bf =
        Enum.map(bf, fn obj ->
          if is_boolean(obj[:summoning_sick?]) do
            obj
          else
            types = obj[:types] || []
            kws = obj[:keywords] || []
            is_creature? = :creature in types

            sick? =
              is_creature? and :haste not in kws and MapSet.member?(next_sick, obj.object_id)

            Map.put(obj, :summoning_sick?, sick?)
          end
        end)

      {Map.put(view, :battlefield, enriched_bf), next_tracker}
    else
      {view, tracker}
    end
  end

  # Chronological scan matching Preme.Projection.Events exact field names:
  # - :turn_started     -> %{active_player_id: p} (fallback :player_id)
  # - :move_zone        -> %{to: :battlefield, new_object_id: oid, controller_id: ctrl}
  # - :control_changed  -> %{card: %{object_id: oid}, to: new_ctrl}
  # - :create_token     -> %{controller_id: ctrl, cards: [%{object_id: oid}, ...]}
  defp scan_events(events) when is_list(events) do
    Enum.reduce(events, {MapSet.new(), MapSet.new()}, fn ev, {started, arrivals} ->
      case ev[:type] do
        :turn_started ->
          p = ev[:active_player_id] || ev[:player_id]
          started2 = if is_nil(p), do: started, else: MapSet.put(started, p)
          arrivals2 = MapSet.reject(arrivals, fn {_oid, ctrl} -> ctrl == p end)
          {started2, arrivals2}

        :move_zone ->
          dest = ev[:to] || ev[:to_zone]
          oid = ev[:new_object_id] || ev[:object_id]
          ctrl = ev[:controller_id] || ev[:player_id]

          if dest == :battlefield and is_integer(oid) do
            {started, MapSet.put(arrivals, {oid, ctrl})}
          else
            {started, arrivals}
          end

        :control_changed ->
          oid = get_in(ev, [:card, :object_id]) || ev[:object_id]
          ctrl = ev[:to] || ev[:controller_id]

          if is_integer(oid) do
            {started, MapSet.put(arrivals, {oid, ctrl})}
          else
            {started, arrivals}
          end

        :create_token ->
          base_ctrl = ev[:controller_id] || ev[:player_id]

          arrivals2 =
            Enum.reduce(List.wrap(ev[:cards]), arrivals, fn c, acc ->
              if is_map(c) and is_integer(c[:object_id]) do
                MapSet.put(acc, {c.object_id, c[:controller_id] || base_ctrl})
              else
                acc
              end
            end)

          {started, arrivals2}

        _ ->
          {started, arrivals}
      end
    end)
  end

  defp scan_events(_), do: {MapSet.new(), MapSet.new()}
end

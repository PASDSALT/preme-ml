defmodule PremeMl.RowVerifier do
  @moduledoc "Reconstructs expected labels and visible inputs from raw engine attempts."
  alias Preme.Playtest.{Attempt, Session}

  @kinds %{
    priority: :priority,
    targets: :choose_targets,
    mulligan: :mulligan_decision,
    attackers: :declare_attackers,
    blockers: :declare_blockers,
    confirm_may: :confirm_may,
    kicker: :choose_kicker,
    choose_kicker: :choose_kicker,
    choose_buyback: :choose_buyback,
    pay_optional_cost: :pay_optional_cost,
    mulligan_bottom: :mulligan_bottom
  }
  def check!(bundle, replay, store, rows) do
    accounting =
      case PremeMl.CancellationAccounting.verify(bundle, replay) do
        {:ok, result} -> result
        {:error, reason} -> raise "invalid cancellation accounting: #{inspect(reason)}"
      end

    decks =
      Map.new(bundle.deck_names, fn {p, names} ->
        {p,
         Enum.map(names, fn name ->
           {:ok, c} = Preme.CardStore.fetch_by_name(store, name)
           c
         end)}
      end)

    state =
      case Attempt.new_game(store, decks, bundle.turn_order, bundle.seed) do
        {:awaiting_input, _, _, s, _} -> s
        {:ok, s, _} -> s
      end

    decisions = Map.new(for %{decision: d} <- replay.beats, is_map(d), do: {d.id, d})

    undone = accounting.undone
    {:win, winner} = bundle.outcome

    {final, _, unvisited, left} =
      Enum.reduce(bundle.attempts, {state, Session.new(), decisions, rows}, fn a, acc ->
        {st, session, ds, left} = acc
        opts = [card_store: store] ++ Keyword.take(Map.to_list(a), [:manland_exclude_oid])
        {res, rec, session} = Session.run(session, st, a.player_id, a.action, opts)

        unless rec.outcome == a.outcome and
                 (accounting.historical? or
                    Map.take(rec, [
                      :attempt_index,
                      :prompt_kind,
                      :prompt_id,
                      :recovery_of,
                      :step_before,
                      :step_after
                    ]) ==
                      Map.take(a, [
                        :attempt_index,
                        :prompt_kind,
                        :prompt_id,
                        :recovery_of,
                        :step_before,
                        :step_after
                      ])), do: raise("attempt diverged at #{a.attempt_index}")

        {d, ds} = Map.pop(ds, a.decision_ref)

        left =
          if d && eligible?(d) && !MapSet.member?(undone, a.attempt_index) do
            answer =
              case a.action do
                {:respond, _, x} -> x
                :auto_pay_optional -> true
                x -> x
              end

            expected =
              labels(@kinds[d.kind], hd(d.prompt_requests), answer, st, a.player_id, store)

            Enum.reduce(expected, left, fn label, rest ->
              case rest do
                [row | tail] ->
                  verify_row!(row, label, st, a, winner, length(expected), store)
                  tail

                [] ->
                  raise "missing row at decision #{d.id}"
              end
            end)
          else
            left
          end

        next =
          case res do
            {:ok, s, _} -> s
            _ -> st
          end

        {next, session, ds, left}
      end)

    unless final.outcome == bundle.outcome and left == [] and
             not Enum.any?(Map.values(unvisited), &eligible?/1),
           do: raise("unexpected outcome or extra rows")

    :ok
  end

  defp eligible?(d) do
    d.backend == :local and Map.has_key?(@kinds, d.kind) and d.sub_decisions == [] and
      not Map.get(d, :fallback?, false) and not d.substituted? and is_nil(d[:recovery]) and
      length(d.prompt_requests) == 1 and
      (d.metric == :yes_no or (d.metric == :probability and map_size(d.choice_probabilities) > 1))
  end

  @player_fields ~w(life mana_pool mana_supply hand_size library_size counters)a
  @object_fields ~w(zone owner_id controller_id tapped? damage_marked counters kind face_down? power toughness loyalty defense mana_value types supertypes subtypes colors mana_cost)a
  @facts ~w(printed abilities keywords keyword_spec repeatable_mana_colors summoning_sick? renowned? token? position stack)a
  @prompt_fields ~w(min max count min_targets max_targets optional? has_x? face_down_count earlier_choices)a
  @state_fields ~w(version viewer turn step active phase priority passed combat blocked prompt players nodes edges)a
  @doc false
  def compared_fields,
    do: %{
      state: @state_fields,
      player: @player_fields,
      object: @object_fields ++ @facts,
      prompt: @prompt_fields,
      row: ~w(value_target selected answer probabilities step_subcount teacher)a,
      request: ~w(kind source assigned actions)a
    }

  @doc false
  def verify_state!(state, st, pid, store) do
    _visible = board!(state, st, pid, store)
    :ok
  end

  @doc false
  def expected_source(kind, st, pid) do
    %{rules: rules} = Preme.Characteristics.snapshot(st)
    entering = MapSet.new(entering_battlefield_oids(st))

    case question_source(kind, st) do
      oid when is_integer(oid) ->
        if object_visible?(st, rules, entering, pid, oid), do: oid, else: nil

      _ ->
        nil
    end
  end

  defp equal!(field, got, want) do
    unless got == want,
      do:
        raise(
          "wrong #{field}: got #{inspect(got, limit: 5)}, expected #{inspect(want, limit: 5)}"
        )
  end

  defp supply(st, chars, bf, player) do
    controlled = for id <- bf, chars[id].controller_id == player, do: {st.objects[id], chars[id]}
    lands = Enum.filter(controlled, fn {_, c} -> :land in c.types end)

    sources =
      for {o, c} <- controlled,
          not o.tapped?,
          not Preme.Characteristics.summoning_sick_for?(o, c) do
        for %{cost: [:tap], effect: effect} = a <- c.abilities,
            Preme.Characteristics.mana_ability?(a),
            Preme.Characteristics.functions_in_zone?(a, :battlefield),
            color <- colors(effect),
            uniq: true,
            do: color
      end

    counts = Enum.frequencies(List.flatten(sources))

    Map.merge(
      Map.new([:any | Preme.ManaTypes.types()], &{&1, Map.get(counts, &1, 0)}),
      %{
        total_lands: length(lands),
        untapped_lands: Enum.count(lands, fn {o, _} -> not o.tapped? end),
        untapped_sources: Enum.count(sources, &(&1 != []))
      }
    )
  end

  defp colors({:seq, ops}), do: Enum.flat_map(ops, &colors/1)

  defp colors(effect) when is_tuple(effect) and tuple_size(effect) in 2..4 do
    case {elem(effect, 0), elem(effect, 1)} do
      {:add_mana_choice, choices} when is_list(choices) ->
        if Preme.ManaTypes.colored_symbols() -- choices == [], do: [:any | choices], else: choices

      {kind, pool} when kind in [:add_mana, :add_mana_tracked] and is_map(pool) ->
        Map.keys(pool)

      {:add_mana, color} when is_atom(color) ->
        [color]

      _ ->
        []
    end
  end

  defp colors(_), do: []

  @printed_fields ~w(id kind cost effect event condition targets keywords modes
    mode_count allow_repeat_modes? modifications statics filter other_filter
    applies_to replace_with pattern modification source_zones timing
    activation_condition trigger_condition max_per_turn sacrificer mana amount
    choice count action cycling? equip? affinity? unearth? encore? ninjutsu?
    echo? cumulative_upkeep? megamorph? station?)a
  defp object_facts(o, c, st, store, chars, visible_ids, pid, redacted_exile?) do
    sd = o.stack_data || %{}

    stack =
      if o.zone == :stack do
        if o.kind == :ability do
          %{
            kind: if(sd[:kind] == :triggered_ability, do: :triggered, else: :activated),
            ability_id: sd[:ability_id],
            x_value: sd[:x_value],
            hybrid_choice: sd[:hybrid_choice]
          }
        else
          %{kind: :spell, x_value: sd[:x_value], hybrid_choice: sd[:hybrid_choice]}
        end
      else
        %{}
      end

    # Stack abilities use their source card, including last-known information,
    # unless the ability's hidden-zone source stays unrevealed to `pid`.
    face_name =
      if o.kind == :ability do
        if stack_ability_source_hidden?(o, sd, st, visible_ids, pid) do
          nil
        else
          case chars[sd[:source_object_id]] do
            nil -> sd[:source_name]
            source -> source.name
          end
        end
      else
        c.name
      end

    printed =
      with false <- redacted_exile? or o.face_down? or o.kind == :token,
           name when is_binary(name) <- face_name,
           {:ok, abs} <- Preme.CardStore.fetch_face_abilities(store, name) do
        for a <- Preme.IR.mechanical_abilities(abs), is_map(a), do: Map.take(a, @printed_fields)
      else
        _ -> []
      end

    facts = %{
      token?: o.kind == :token,
      renowned?: Map.get(o.meta, :renowned?, false),
      printed: printed,
      stack: stack,
      keywords:
        if(redacted_exile?,
          do: [],
          else: c.keywords |> Enum.map(&keyword/1) |> Enum.uniq() |> Enum.sort()
        ),
      abilities:
        if(redacted_exile?,
          do: [],
          else: for(a <- c.abilities, Preme.Characteristics.mana_ability?(a), do: %{kind: :mana})
        )
    }

    case Preme.Zones.zone_kind(o.zone) do
      z when z in [:graveyard, :stack] ->
        Map.put(facts, :position, Enum.find_index(st.zones[o.zone], &(&1 == o.object_id)))

      :battlefield ->
        mana =
          for %{cost: [:tap], effect: effect} = a <- c.abilities,
              Preme.Characteristics.mana_ability?(a),
              Preme.Characteristics.functions_in_zone?(a, :battlefield),
              color <- colors(effect),
              uniq: true,
              do: color

        Map.merge(facts, %{
          repeatable_mana_colors: Enum.sort(mana),
          keyword_spec: Enum.flat_map(c.keywords, &spec/1),
          summoning_sick?: Preme.Characteristics.summoning_sick_for?(o, c)
        })

      _ ->
        facts
    end
  end

  defp stack_ability_source_hidden?(o, sd, st, visible_ids, pid) do
    src_oid = Map.get(sd, :source_object_id)

    cond do
      is_integer(src_oid) and src_oid == o.object_id ->
        true

      Map.get(sd, :kind) == :ability or Map.get(sd, :source_revealed?, false) == true ->
        false

      is_integer(src_oid) and Map.has_key?(st.objects, src_oid) ->
        not MapSet.member?(visible_ids, src_oid)

      true ->
        lki = Preme.ObjectInfo.record(st, src_oid)
        zone = (is_map(lki) and Map.get(lki, :zone)) || Map.get(sd, :source_zone)
        not Preme.Zones.visible_to?(zone, pid)
    end
  end

  defp keyword({:ward, costs}) when is_list(costs),
    do: {:ward, Preme.RulesText.describe_cost_list(costs)}

  defp keyword({:protection, p, _}), do: keyword({:protection, p})
  defp keyword({:protection, :everything} = kw), do: kw

  defp keyword({k, p}) when k in [:protection, :hexproof_from],
    do: {k, Preme.RulesText.describe_hexproof_quality(p)}

  defp keyword({k, m}) when k in [:squad, :offspring] and is_map(m),
    do: {k, Preme.ManaCost.format(m)}

  defp keyword(k), do: k
  defp spec({:protection, p, _}), do: spec({:protection, p})
  defp spec({:protection, p}), do: [%{kind: :protection, predicate: plain(p)}]
  defp spec({:ward, c}) when is_list(c), do: [%{kind: :ward, costs: plain(c)}]
  defp spec(_), do: []
  defp plain(t) when is_tuple(t), do: %{op: elem(t, 0), args: plain(tl(Tuple.to_list(t)))}
  defp plain(l) when is_list(l), do: Enum.map(l, &plain/1)
  defp plain(m) when is_map(m), do: Map.new(m, fn {k, v} -> {k, plain(v)} end)
  defp plain(x), do: x

  defp board!(s, st, pid, store) do
    bf = st.zones[:battlefield] || []
    combat = st.combat || %{}

    attacks =
      for {id, to} <- Map.get(combat, :attackers) || %{}, id in bf, do: {id, :attacks, to}

    blocks =
      for {id, _, _} <- attacks,
          b <- Map.get(combat.blocked_by, id, []),
          b in bf,
          do: {b, :blocks, {:object, id}}

    blocked = for {id, _, _} <- attacks, MapSet.member?(combat.blocked_attackers, id), do: id

    passed =
      if st.status == :finished do
        []
      else
        Enum.filter(
          st.turn_order,
          &(MapSet.member?(st.passed_priority, &1) and Preme.Player.live?(st.players, &1))
        )
      end

    meta = %{
      version: 2,
      viewer: pid,
      turn: st.turn_number,
      step: st.step,
      active: st.active_player_id,
      phase: st.phase,
      priority: st.priority_player_id,
      passed: passed,
      combat: Map.take(combat, [:damage_step, :attackers_declared?, :blockers_declared?]),
      blocked: Enum.sort(blocked),
      prompt:
        Map.take(if(st.pending_prompt, do: st.pending_prompt.options, else: %{}), @prompt_fields)
    }

    for {k, v} <- meta, do: equal!(k, Map.fetch!(s, k), v)
    equal!(:players, Map.keys(s.players) |> Enum.sort(), Enum.sort(st.turn_order))

    %{chars: chars, rules: rules} = Preme.Characteristics.snapshot(st)

    for {id, p} <- st.players do
      equal!(:unknown_player_keys, Map.keys(s.players[id]) -- @player_fields, [])

      want = %{
        life: p.life,
        counters: p.counters,
        mana_pool: Preme.ManaPool.non_zero_map(p.mana_pool),
        mana_supply: supply(st, chars, bf, id),
        hand_size: length(st.zones[{:hand, id}] || []),
        library_size: length(st.zones[{:library, id}] || [])
      }

      for k <- @player_fields, do: equal!(k, Map.fetch!(s.players[id], k), Map.fetch!(want, k))
    end

    entering = entering_battlefield_oids(st)
    entering_set = MapSet.new(entering)

    zone_entries =
      for {z, oids} <-
            [
              {:battlefield, st.zones[:battlefield] || []},
              {:stack, st.zones[:stack] || []},
              {:exile, st.zones[:exile] || []},
              {:command, st.zones[:command] || []},
              {:entering_battlefield, entering}
            ] ++
              Enum.flat_map(st.turn_order, fn owner ->
                top =
                  case Preme.Zones.top(st, {:library, owner}) do
                    t when not is_nil(t) ->
                      if Map.get(st.frozen_library_tops, owner, t) == t and
                           MapSet.member?(
                             Preme.RuleEffects.top_of_library_viewers(rules, owner),
                             pid
                           ),
                         do: [t],
                         else: []

                    _ ->
                      []
                  end

                [{:graveyard, st.zones[{:graveyard, owner}] || []}, {:library_top, top}]
              end) ++
              [{:hand, st.zones[{:hand, pid}] || []}],
          oid <- oids do
        {oid, z}
      end

    zone_by_id = Map.new(zone_entries)
    ids = Map.keys(zone_by_id)
    visible_ids = MapSet.new(Enum.filter(ids, &object_visible?(st, rules, entering_set, pid, &1)))
    equal!(:nodes, Enum.sort(Map.keys(s.nodes)), Enum.sort(ids))

    for {id, n} <- s.nodes do
      o = st.objects[id]

      foretold_owner? =
        o.zone == :exile and o.face_down? and o.owner_id == pid and
          Map.get(o.meta, :face_down_kind) == :foretold

      redacted_exile? = o.zone == :exile and o.face_down? and not foretold_owner?

      want =
        Map.merge(
          Map.from_struct(o),
          Map.take(
            chars[id],
            @object_fields --
              [:kind, :zone, :owner_id, :tapped?, :counters, :damage_marked, :face_down?]
          )
        )

      want = Map.put(want, :zone, Map.fetch!(zone_by_id, id))

      want =
        cond do
          foretold_owner? ->
            {face, _} = Preme.CardDefinition.effective_base(o.base, :exile, o.active_face || 1)

            Map.merge(
              want,
              Map.take(
                face,
                ~w(mana_cost mana_value supertypes types subtypes colors power toughness defense loyalty)a
              )
            )

          redacted_exile? ->
            Map.merge(want, %{
              tapped?: false,
              damage_marked: 0,
              power: nil,
              toughness: nil,
              loyalty: nil,
              defense: nil,
              mana_cost: nil,
              mana_value: 0,
              supertypes: [],
              types: [],
              subtypes: [],
              colors: []
            })

          true ->
            want
        end

      for k <- @object_fields, do: equal!(k, Map.fetch!(n, k), Map.fetch!(want, k))
      facts = object_facts(o, chars[id], st, store, chars, visible_ids, pid, redacted_exile?)
      for k <- @facts, do: equal!(k, Map.fetch(n, k), Map.fetch(facts, k))
      equal!(:unknown_object_fields, Map.drop(n, @facts ++ @object_fields), %{})
    end

    attachments =
      for id <- ids,
          o = st.objects[id],
          not (o.zone == :exile and o.face_down?),
          t = o.attached_to,
          is_integer(t),
          do: {id, :attached_to, {:object, t}}

    equal!(
      :edges,
      Enum.sort(s.edges),
      Enum.sort(attachments ++ attacks ++ blocks ++ stack_links(st, MapSet.to_list(visible_ids)))
    )

    visible_ids
  end

  defp entering_battlefield_oids(%Preme.GameState{
         objects: objects,
         pending_prompt: %Preme.Prompt{
           continuation:
             {Preme.EventPipeline, :handle_replacement_choice, %{plan: %{items: items} = plan}}
         }
       })
       when is_map(items) do
    ordered_keys =
      case Map.get(plan, :order) do
        order when is_list(order) -> order ++ Enum.sort(Map.keys(items) -- order)
        _ -> items |> Map.keys() |> Enum.sort()
      end

    {oids_rev, _seen} =
      Enum.reduce(ordered_keys, {[], MapSet.new()}, fn idx, acc ->
        case Map.get(items, idx) do
          %{} = item ->
            acc1 =
              item
              |> Map.get(:subs, [])
              |> List.wrap()
              |> Enum.reduce(acc, fn
                %{event: ev}, a -> add_entering_event_oid(ev, objects, a)
                _, a -> a
              end)

            item
            |> Map.get(:done, [])
            |> List.wrap()
            |> Enum.reduce(acc1, &add_entering_event_oid(&1, objects, &2))

          _ ->
            acc
        end
      end)

    Enum.reverse(oids_rev)
  end

  defp entering_battlefield_oids(_), do: []

  defp add_entering_event_oid(
         %Preme.Events.MoveZone{object_id: oid, to: :battlefield} = ev,
         objects,
         {list, seen} = acc
       )
       when is_integer(oid) do
    if Preme.Events.MoveZone.meta(ev, :face_down?, false) or
         not Map.has_key?(objects, oid) or MapSet.member?(seen, oid),
       do: acc,
       else: {[oid | list], MapSet.put(seen, oid)}
  end

  defp add_entering_event_oid(
         %Preme.Events.PlayLand{object_id: oid, move: nil},
         objects,
         {list, seen} = acc
       )
       when is_integer(oid) do
    if not Map.has_key?(objects, oid) or MapSet.member?(seen, oid),
      do: acc,
      else: {[oid | list], MapSet.put(seen, oid)}
  end

  defp add_entering_event_oid(
         %Preme.Events.PlayLand{object_id: oid, move: %Preme.Events.MoveZone{to: :battlefield}},
         objects,
         {list, seen} = acc
       )
       when is_integer(oid) do
    if not Map.has_key?(objects, oid) or MapSet.member?(seen, oid),
      do: acc,
      else: {[oid | list], MapSet.put(seen, oid)}
  end

  defp add_entering_event_oid(_, _, acc), do: acc

  defp object_visible?(st, rules, entering_set, pid, oid) when is_integer(oid) do
    case Map.fetch(st.objects, oid) do
      {:ok, %Preme.GameObject{kind: :ability, zone: :stack}} ->
        true

      {:ok,
       %Preme.GameObject{
         zone: :exile,
         face_down?: true,
         owner_id: owner,
         meta: %{face_down_kind: :foretold}
       }} ->
        MapSet.member?(entering_set, oid) or owner == pid

      {:ok, %Preme.GameObject{zone: :exile, face_down?: true}} ->
        MapSet.member?(entering_set, oid)

      {:ok, %Preme.GameObject{zone: zone}} ->
        cond do
          MapSet.member?(entering_set, oid) ->
            true

          match?({:hand, _}, zone) ->
            elem(zone, 1) == pid

          match?({:library, _}, zone) ->
            owner = elem(zone, 1)
            top = Preme.Zones.top(st, zone)

            top == oid and Map.get(st.frozen_library_tops, owner, top) == top and
              MapSet.member?(Preme.RuleEffects.top_of_library_viewers(rules, owner), pid)

          true ->
            Preme.Zones.public?(zone)
        end

      :error ->
        false
    end
  end

  defp object_visible?(_, _, _, _, _), do: false

  @doc false
  def stack_links(st, ids) do
    stack = for id <- st.zones[:stack] || [], do: {id, st.objects[id].stack_data || %{}}

    # Last-known information may carry a name, but only live visible objects expose IDs.
    sources =
      for {id, data} <- stack,
          st.objects[id].kind == :ability,
          src = Map.get(data, :source_object_id),
          is_integer(src),
          src in ids,
          src != id,
          do: {id, :source, {:object, src}}

    targets =
      for {id, data} <- stack,
          {_, refs} <- Map.get(data, :targets) || %{},
          {type, _} = ref <- List.wrap(refs),
          type in [:object, :player],
          do:
            {id, :targets,
             if(type == :object and elem(ref, 1) not in ids, do: {:object, nil}, else: ref)}

    sources ++ targets
  end

  defp question_source(kind, _) when kind in [:priority, :mulligan_decision, :mulligan_bottom],
    do: nil

  defp question_source(_, %{pending_prompt: nil}), do: nil

  defp question_source(_, st) do
    %{kind: pkind, options: opts, continuation: cont} = st.pending_prompt

    case cont do
      {Preme.Stack, _, data} when is_map(data) ->
        stack_oid =
          opts[:spell_id] || opts[:ability_stack_id] || data[:spell_id] ||
            get_in(data, [:cast_ctx, :spell_id]) || data[:stack_oid] ||
            get_in(data, [:act_ctx, :stack_oid]) || get_in(data, [:pay_ctx, :stack_oid])

        if is_integer(stack_oid) do
          stack_oid
        else
          opts[:source_object_id] || data[:source_oid] ||
            get_in(data, [:mana_ctx, :source_oid]) || get_in(data, [:pay_ctx, :source_oid])
        end

      {Preme.Triggers, _, %{trigger: trig}} when is_map(trig) ->
        Map.get(trig, :source_object_id)

      {mod, _, data}
      when mod in [Preme.Effects.VM, Preme.Effects.LibraryActions, Preme.Effects.EachPlayer] and
             is_map(data) ->
        ctx = Map.get(data, :ctx) || %{}

        stack_oid =
          Map.get(ctx, :stack_object_id) ||
            case Map.get(data, :on_complete) do
              {Preme.Stack, fun, %{stack_oid: oid}}
              when fun in [:finish_resolve_spell, :finish_resolve_ability] and is_integer(oid) ->
                oid

              _ ->
                nil
            end

        cond do
          is_integer(stack_oid) and match?(%Preme.GameObject{zone: :stack}, st.objects[stack_oid]) ->
            stack_oid

          is_integer(Map.get(ctx, :source_object_id)) ->
            ctx.source_object_id

          true ->
            nil
        end

      {Preme.EventPipeline, :handle_replacement_choice, data} when is_map(data) ->
        case pkind do
          :choose_prevention_split ->
            get_in(opts, [:shield, :source_object_id])

          :choose_replacement ->
            pending_replacement_oid(data, true)

          _ ->
            opts[:object_id] || opts[:aura_object_id] || pending_replacement_oid(data, false)
        end

      _ ->
        nil
    end
  end

  defp pending_replacement_oid(%{plan: %{items: items, pending: idx}}, bf_only?)
       when is_map(items) do
    case Map.get(items, idx) do
      %{subs: [%{event: ev} | _]} -> replacement_event_oid(ev, bf_only?)
      _ -> nil
    end
  end

  defp pending_replacement_oid(_, _), do: nil

  defp replacement_event_oid(%Preme.Events.MoveZone{object_id: oid, to: :battlefield}, true)
       when is_integer(oid),
       do: oid

  defp replacement_event_oid(%Preme.Events.MoveZone{object_id: oid}, false) when is_integer(oid),
    do: oid

  defp replacement_event_oid(%Preme.Events.PlayLand{object_id: oid, move: nil}, true)
       when is_integer(oid),
       do: oid

  defp replacement_event_oid(
         %Preme.Events.PlayLand{object_id: oid, move: %Preme.Events.MoveZone{to: :battlefield}},
         true
       )
       when is_integer(oid),
       do: oid

  defp replacement_event_oid(%Preme.Events.PlayLand{object_id: oid}, false) when is_integer(oid),
    do: oid

  defp replacement_event_oid(_, _), do: nil

  defp verify_row!(row, {kind, source, assigned, answer, choices}, st, a, winner, count, store) do
    rq = row.request
    fields = compared_fields()

    for {map, allowed} <- [
          {row, [:request | fields.row]},
          {rq, [:state | fields.request]},
          {rq.state, fields.state}
        ] do
      equal!(:unknown_keys, Map.keys(map) -- allowed, [])
    end

    visible_ids = board!(rq.state, st, a.player_id, store)
    equal!(:step_subcount, row.step_subcount, count)
    equal!(:teacher, row.teacher, :local)

    want_source =
      if is_integer(source) and MapSet.member?(visible_ids, source), do: source, else: nil

    equal!(:source, rq.source, want_source)
    equal!(:assigned, rq.assigned, assigned)

    tolerance =
      if kind in [
           :mulligan_decision,
           :choose_buyback,
           :choose_kicker,
           :confirm_may,
           :pay_optional_cost
         ], do: 5.1e-5, else: 1.0e-6

    valid =
      rq.kind == kind and
        row.value_target == if(winner == a.player_id, do: 1.0, else: 0.0) and
        row.answer == answer and is_integer(row.selected) and row.selected >= 0 and
        row.selected < length(rq.actions) and
        Enum.fetch!(rq.actions, row.selected) == answer and
        length(rq.actions) == map_size(choices) and
        Enum.sort(rq.actions) == Enum.sort(Map.keys(choices)) and
        length(row.probabilities) == length(rq.actions) and
        Enum.all?(Enum.zip(rq.actions, row.probabilities), fn {x, p} ->
          abs(p - Map.fetch!(choices, x)) < tolerance
        end)

    unless valid,
      do:
        raise(
          "wrong #{kind} row at #{a.decision_ref}: #{inspect({answer, choices, row.answer, rq.actions, row.probabilities})}"
        )
  end

  defp labels(kind, pr, answer, st, player, store) do
    case Map.values(pr.answers) do
      [%{"noul" => p}] ->
        choices =
          if kind == :mulligan_decision,
            do: %{keep: p, mulligan: 1 - p},
            else: %{true => p, false => 1 - p}

        [{kind, question_source(kind, st), %{}, answer, choices}]

      [%{"probabilities" => ps}] ->
        total = Enum.sum(Map.values(ps))

        pairs =
          for {k, x} <- pr.offered_actions,
              do:
                {if(kind == :choose_targets, do: List.wrap(x), else: x),
                 Map.fetch!(ps, k) / total}

        choices = Map.new(pairs)

        if kind == :priority and Map.keys(choices) -- Preme.Engine.legal_actions(st, player) != [],
          do: raise("illegal priority choice")

        unless length(pairs) == map_size(ps) and map_size(choices) == length(pairs),
          do: raise("ambiguous raw actions")

        cond do
          kind in [:declare_attackers, :declare_blockers] ->
            combat(kind, st, answer, pairs, store)

          kind == :pay_optional_cost and Enum.any?(Map.keys(choices), &(not is_boolean(&1))) ->
            []

          kind == :choose_targets and
              Enum.any?(Map.keys(choices), fn
                [{t, _}] when t in [:object, :player] -> false
                _ -> true
              end) ->
            []

          kind == :mulligan_bottom ->
            [{kind, nil, [], hd(answer), choices}]

          true ->
            [{kind, question_source(kind, st), %{}, answer, choices}]
        end
    end
  end

  @grant_provenance_fields ~w(id line text from_object_id from_entity_id from_line from_keyword? granted_timestamp granted? source_object_id source_entity_id)a

  @doc false
  def combat_groups(st, ids, store) do
    chars = Preme.Layers.evaluate_all(st)
    combat_groups_with_chars(st, ids, chars, store)
  end

  @doc false
  def combat_labels(kind, st, chosen, pairs, store) do
    combat(kind, st, chosen, pairs, store)
  end

  defp combat_groups_with_chars(st, ids, chars, store) do
    ids
    |> Enum.group_by(fn id ->
      attachments =
        for i <- st.zones[:battlefield],
            st.objects[i].attached_to == id,
            do: combat_key(i, st, chars, store)

      {combat_key(id, st, chars, store), Enum.sort(attachments)}
    end)
    |> Map.values()
  end

  defp combat_key(id, st, chars, store) do
    o = st.objects[id]
    c = chars[id]

    base =
      Map.merge(
        o |> Map.from_struct() |> Map.take(@object_fields),
        Map.take(
          c,
          @object_fields --
            [:kind, :zone, :owner_id, :tapped?, :counters, :damage_marked, :face_down?]
        )
      )

    printed =
      with false <- o.face_down? or o.kind == :token,
           name when is_binary(name) <- c.name,
           {:ok, abs} <- Preme.CardStore.fetch_face_abilities(store, name) do
        for a <- Preme.IR.mechanical_abilities(abs), is_map(a), do: Map.take(a, @printed_fields)
      else
        _ -> []
      end

    mana =
      for %{cost: [:tap], effect: effect} = a <- c.abilities,
          Preme.Characteristics.mana_ability?(a),
          Preme.Characteristics.functions_in_zone?(a, :battlefield),
          color <- colors(effect),
          uniq: true,
          do: color

    live_abilities =
      c.abilities
      |> Enum.reject(&match?(%{kind: :keyword}, &1))
      |> Enum.map(&normalize_combat_ability/1)
      |> Enum.sort()

    %{
      base: base,
      token?: o.kind == :token,
      renowned?: Map.get(o.meta, :renowned?, false),
      printed: printed,
      keywords: c.keywords |> Enum.map(&keyword/1) |> Enum.uniq() |> Enum.sort(),
      keyword_spec: Enum.flat_map(c.keywords, &spec/1) |> Enum.sort(),
      repeatable_mana_colors: Enum.sort(mana),
      summoning_sick?: Preme.Characteristics.summoning_sick_for?(o, c),
      live_abilities: live_abilities
    }
  end

  defp normalize_combat_ability(ab) when is_map(ab) do
    cleaned = Map.drop(ab, @grant_provenance_fields)

    case Map.get(cleaned, :statics) do
      subs when is_list(subs) ->
        %{cleaned | statics: subs |> Enum.map(&normalize_combat_ability/1) |> Enum.sort()}

      _ ->
        cleaned
    end
  end

  defp normalize_combat_ability(other), do: other

  defp combat(kind, st, chosen, pairs, store) do
    ids = st.pending_prompt.options.candidates
    chars = Preme.Layers.evaluate_all(st)
    groups = combat_groups_with_chars(st, ids, chars, store)

    # Compute each conditional from the full original plans. For exchangeable
    # groups the likelihood of a prefix is a ratio of falling factorials.
    classes =
      Enum.group_by(pairs, fn {p, _} ->
        Enum.map(groups, fn group -> Enum.sort(Enum.map(group, &p[&1])) end)
      end)

    plans =
      for {_, members} <- classes, {p, w} <- members do
        {p, w, if(length(members) == 1, do: groups, else: Enum.map(ids, &[&1]))}
      end

    for {id, i} <- Enum.with_index(ids),
        possible =
          Enum.flat_map(plans, fn {p, _, gs} -> Enum.map(Enum.find(gs, &(id in &1)), &p[&1]) end)
          |> Enum.uniq(),
        length(possible) > 1,
        before = Enum.take(ids, i),
        prefix = Map.new(before, &{&1, chosen[&1]}),
        masses = Map.new(possible, fn a -> {a, mass(plans, Map.put(prefix, id, a))} end),
        total = Enum.sum(Map.values(masses)),
        total > 0 do
      odds = Map.new(masses, fn {a, w} -> {a, w / total} end)
      {kind, id, Map.take(chosen, before), chosen[id], odds}
    end
  end

  defp mass(plans, assignments) do
    Enum.sum_by(plans, fn {plan, w, groups} ->
      Enum.reduce(groups, w, fn group, weight ->
        need = Map.take(assignments, group)
        have = Enum.frequencies_by(group, &plan[&1])

        numerator =
          Enum.reduce(Enum.frequencies(Map.values(need)), 1, fn {a, n}, acc ->
            acc * falling(Map.get(have, a, 0), n)
          end)

        weight * (numerator / falling(length(group), map_size(need)))
      end)
    end)
  end

  defp falling(_, 0), do: 1
  defp falling(n, k) when n < k, do: 0
  defp falling(n, k), do: n * falling(n - 1, k - 1)
end

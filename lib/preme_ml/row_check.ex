defmodule PremeMl.RowCheck do
  @moduledoc """
  Independently reconstruct local teacher labels from engine attempts and the
  raw scorer inputs and answers. A receipt covers one complete replay directory.
  Files are trusted local artifacts, as for RecordingGate.
  """
  alias Preme.Playtest.{Attempt, Session}
  alias PremeMl.RecordingGate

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
  @receipt "row-check.json"

  def paths(dir), do: Path.wildcard(Path.join([dir, "replays", "*.json.gz"])) |> Enum.sort()

  @rows "checked-rows.etf"
  @root Path.expand("../..", __DIR__)

  def check_batch!(dir, suite), do: write_batch!(dir, suite, :verified)
  @doc false
  def check_fixture_batch!(dir, suite), do: write_batch!(dir, suite, :fixture)

  defp checkout do
    {rev, 0} = System.cmd("git", ["rev-parse", "HEAD"], cd: @root)
    {status, 0} = System.cmd("git", ["status", "--porcelain"], cd: @root)
    {String.trim(rev), status == ""}
  end

  defp write_batch!(dir, {_, setup} = suite, mode) do
    receipt = Path.join(dir, @receipt)
    file = Path.join(dir, @rows)

    for path <- [receipt, file] do
      case File.rm(path) do
        :ok -> :ok
        {:error, :enoent} -> :ok
        {:error, reason} -> raise File.Error, reason: reason, path: path, action: "invalidate"
      end
    end

    {commit, clean} = checkout()
    store = Keyword.fetch!(setup, :card_store)
    digest = Preme.CardStore.snapshot_digest(store)

    batches =
      for path <- paths(dir) do
        id = Path.basename(path, ".json.gz")

        try do
          [bp] = Path.wildcard(Path.join([dir, "ledger", "repro", id, "findings", "*.etf"]))
          bundle = bp |> File.read!() |> :erlang.binary_to_term()
          {:ok, raw} = PremeAgents.Replay.load(path)

          for {_, seat} <- raw.seats,
              seat.backend not in [:local, :heuristic, "local", "heuristic"] do
            raise ArgumentError, "hosted teachers unsupported, local teachers only"
          end

          certify =
            if mode == :fixture,
              do: &RecordingGate.certify_fixture/3,
              else: &RecordingGate.certify/3

          key = {raw.matchup_id, raw.seed, Enum.map(bundle.attempts, &{&1.player_id, &1.action})}

          case certify.(path, bp, store) do
            {:error, :non_decisive} ->
              game = %{
                file: Path.basename(path),
                sha256: RecordingGate.fingerprint(File.read!(path)),
                verification: verification(path),
                skipped: :no_winner,
                rows: 0,
                kinds: %{}
              }

              {game, [], [], key}

            {:error, why} ->
              raise ArgumentError, "recording refused #{inspect(why)}"

            :ok ->
              {:ok, replay, source} = source(mode, path, digest)

              result =
                PremeMl.NativeNN.TeacherBridge.build_game!(path, suite, mode, replay, source)

              # Compute the deal assignment independently of the bridge.
              validation? = :erlang.phash2({replay.matchup_id, replay.seed}, 10) == 0

              {rows, other} =
                if validation?,
                  do: {result.val_rows, result.train_rows},
                  else: {result.train_rows, result.val_rows}

              unless other == [], do: raise("wrong split for #{id}")
              check!(bundle, replay, store, rows)

              game = %{
                file: Path.basename(path),
                sha256: source.replay_sha256,
                rows: length(rows),
                kinds: Enum.frequencies_by(rows, & &1.request.kind),
                verification: verification(path)
              }

              {game, result.train_rows, result.val_rows, key}
          end
        rescue
          e in ArgumentError -> raise ArgumentError, "#{id} #{Exception.message(e)}"
          e -> raise "#{id} #{Exception.message(e)}"
        end
      end

    if length(Enum.uniq_by(batches, &elem(&1, 3))) != length(batches),
      do: raise(ArgumentError, "duplicate game in batch")

    games = Enum.map(batches, &elem(&1, 0))
    if games == [], do: raise("no checked teacher rows")

    bytes =
      :erlang.term_to_binary(
        %{
          train_rows: Enum.flat_map(batches, &elem(&1, 1)),
          val_rows: Enum.flat_map(batches, &elem(&1, 2))
        },
        [:compressed]
      )

    stamp = %{
      version: 2,
      mode: mode,
      games: games,
      commit: commit,
      clean: clean and checkout() == {commit, true},
      store_digest: digest,
      rows_sha256: RecordingGate.fingerprint(bytes)
    }

    File.write!(file, bytes)
    File.write!(receipt, Jason.encode!(stamp))
    games
  end

  defp source(mode, path, digest) when mode in [:fixture, "fixture"],
    do: RecordingGate.load_fixture_source(path, digest)

  defp source(_, path, digest), do: RecordingGate.load_source(path, digest)

  defp verification(path), do: RecordingGate.fingerprint(File.read!(path <> ".verification.json"))

  def load!(dir, store), do: read_batch!(dir, store, "verified")
  @doc false
  def load_fixture!(dir, store), do: read_batch!(dir, store, "fixture")

  defp read_batch!(dir, store, mode) do
    digest = Preme.CardStore.snapshot_digest(store)

    {current, _} = checkout()

    with {:ok, json} <- File.read(Path.join(dir, @receipt)),
         {:ok,
          %{
            "mode" => ^mode,
            "version" => 2,
            "games" => [_ | _] = games,
            "store_digest" => ^digest,
            "commit" => ^current
          } = stamp} <- Jason.decode(json),
         true <-
           mode == "fixture" or
             stamp["clean"] == true,
         true <- Enum.map(games, & &1["file"]) == Enum.map(paths(dir), &Path.basename/1),
         {:ok, bytes} <- File.read(Path.join(dir, @rows)),
         true <- RecordingGate.fingerprint(bytes) == stamp["rows_sha256"] do
      for g <- games do
        path = Path.join([dir, "replays", g["file"]])

        valid =
          case g["skipped"] do
            "no_winner" ->
              g["rows"] == 0 and RecordingGate.fingerprint(File.read!(path)) == g["sha256"]

            nil ->
              match?(
                {:ok, _, %{replay_sha256: hash}} when hash == :erlang.map_get("sha256", g),
                source(mode, path, digest)
              )

            _ ->
              false
          end

        unless valid and verification(path) == g["verification"],
          do: raise(ArgumentError, "stale row check for #{path}")
      end

      :erlang.binary_to_term(bytes)
    else
      _ -> raise ArgumentError, "missing, dirty or stale row check for #{dir}"
    end
  end

  def check!(bundle, replay, store, rows) do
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

    undone =
      for %{outcome: {:cancelled, %{rolled_back_attempts: ids}}} <- bundle.attempts,
          i <- ids,
          into: MapSet.new(),
          do: i

    {:win, winner} = bundle.outcome

    {final, _, unvisited, left} =
      Enum.reduce(bundle.attempts, {state, Session.new(), decisions, rows}, fn a, acc ->
        {st, session, ds, left} = acc
        opts = [card_store: store] ++ Keyword.take(Map.to_list(a), [:manland_exclude_oid])
        {res, rec, session} = Session.run(session, st, a.player_id, a.action, opts)
        unless rec.outcome == a.outcome, do: raise("attempt diverged at #{a.attempt_index}")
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
      not d.substituted? and is_nil(d[:recovery]) and length(d.prompt_requests) == 1 and
      (d.metric == :yes_no or (d.metric == :probability and map_size(d.choice_probabilities) > 1))
  end

  @player_fields ~w(life mana_pool mana_supply hand_size library_size counters)a
  @object_fields ~w(zone owner_id controller_id tapped? damage_marked counters kind face_down? power toughness loyalty defense mana_value types supertypes subtypes colors mana_cost)a
  @facts ~w(printed abilities keywords keyword_spec repeatable_mana_colors summoning_sick? renowned? token? position stack)a
  @prompt_fields ~w(min max count min_targets max_targets optional? has_x? face_down_count)a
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

    # Last-known information may carry a name, but only live visible objects expose IDs.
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
  defp object_facts(o, c, st, store) do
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

    printed =
      with false <- o.face_down? or o.kind == :token,
           name when is_binary(name) <- c.name,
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
      keywords: c.keywords |> Enum.map(&keyword/1) |> Enum.uniq() |> Enum.sort(),
      abilities: for(a <- c.abilities, Preme.Characteristics.mana_ability?(a), do: %{kind: :mana})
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

    meta = %{
      version: 2,
      viewer: pid,
      turn: st.turn_number,
      step: st.step,
      active: st.active_player_id,
      phase: st.phase,
      priority: st.priority_player_id,
      passed: Enum.filter(st.turn_order, &MapSet.member?(st.passed_priority, &1)),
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

    zones =
      [:battlefield, :stack, :command, :exile, :entering_battlefield, {:hand, pid}] ++
        Enum.map(st.turn_order, &{:graveyard, &1})

    tops =
      for owner <- st.turn_order,
          top = Preme.Zones.top(st, {:library, owner}),
          Map.get(st.frozen_library_tops, owner, top) == top,
          MapSet.member?(Preme.RuleEffects.top_of_library_viewers(rules, owner), pid),
          do: top

    ids = tops ++ Enum.flat_map(zones, &(st.zones[&1] || []))
    equal!(:nodes, Enum.sort(Map.keys(s.nodes)), Enum.sort(ids))

    for {id, n} <- s.nodes do
      o = st.objects[id]

      want =
        Map.merge(
          Map.from_struct(o),
          Map.take(
            chars[id],
            @object_fields --
              [:kind, :zone, :owner_id, :tapped?, :counters, :damage_marked, :face_down?]
          )
        )

      want =
        Map.put(
          want,
          :zone,
          if(id in tops, do: :library_top, else: Preme.Zones.zone_kind(o.zone))
        )

      want =
        if o.zone == :exile and o.face_down? and o.owner_id == pid and
             o.meta[:face_down_kind] == :foretold do
          {face, _} = Preme.CardDefinition.effective_base(o.base, :exile, o.active_face || 1)

          Map.merge(
            want,
            Map.take(
              face,
              ~w(mana_cost mana_value supertypes types subtypes colors power toughness defense loyalty)a
            )
          )
        else
          want
        end

      for k <- @object_fields, do: equal!(k, Map.fetch!(n, k), Map.fetch!(want, k))
      facts = object_facts(o, chars[id], st, store)
      equal!(:object_fields, Map.take(n, @facts), facts)
      equal!(:unknown_object_fields, Map.drop(n, @facts ++ @object_fields), %{})
    end

    attachments =
      for id <- ids,
          t = st.objects[id].attached_to,
          is_integer(t),
          do: {id, :attached_to, {:object, t}}

    equal!(
      :edges,
      Enum.sort(s.edges),
      Enum.sort(attachments ++ attacks ++ blocks ++ stack_links(st, ids))
    )
  end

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

  defp question_source(_, st) do
    %{options: opts, continuation: {_, _, data}} = st.pending_prompt
    ctx = Map.get(data, :ctx) || %{}

    opts[:spell_id] || opts[:ability_stack_id] || data[:spell_id] ||
      get_in(data, [:cast_ctx, :spell_id]) ||
      data[:stack_oid] || get_in(data, [:act_ctx, :stack_oid]) ||
      get_in(data, [:pay_ctx, :stack_oid]) ||
      ctx[:stack_object_id] || ctx[:source_object_id] || opts[:source_object_id] ||
      data[:source_oid] ||
      Map.get(data[:trigger] || %{}, :source_object_id)
  end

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

    board!(rq.state, st, a.player_id, store)
    equal!(:step_subcount, row.step_subcount, count)
    equal!(:teacher, row.teacher, :local)
    equal!(:source, rq.source, source)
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

  defp labels(kind, pr, answer, st, player, _store) do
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
            combat(kind, st, answer, pairs)

          kind == :pay_optional_cost and Enum.any?(Map.keys(choices), &(not is_boolean(&1))) ->
            []

          kind == :choose_targets and Enum.any?(Map.keys(choices), &(length(&1) != 1)) ->
            []

          kind == :mulligan_bottom ->
            [{kind, nil, [], hd(answer), choices}]

          true ->
            [{kind, question_source(kind, st), %{}, answer, choices}]
        end
    end
  end

  defp combat(kind, st, chosen, pairs) do
    ids = st.pending_prompt.options.candidates
    chars = Preme.Layers.evaluate_all(st)

    key = fn id ->
      o = st.objects[id]

      {Map.take(o, [
         :owner_id,
         :kind,
         :tapped?,
         :damage_marked,
         :counters,
         :face_down?
       ]), Map.take(chars[id], [:abilities | @object_fields])}
    end

    groups =
      ids
      |> Enum.group_by(fn id ->
        attachments =
          for i <- st.zones[:battlefield], st.objects[i].attached_to == id, do: key.(i)

        {key.(id), Enum.sort(attachments)}
      end)
      |> Map.values()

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

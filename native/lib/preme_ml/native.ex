defmodule PremeMl.Native do
  @moduledoc """
  PREME playtest policy. A scorer gets a versioned player graph and an
  ordered list of engine terms and returns one logit per choice. The
  adapter owns selection and sends the original term back to PREME.
  Callbacks never receive the runner context, deck order or card store.
  """
  @behaviour Preme.Playtest.Policy
  alias Preme.Playtest.{Policy, Runner}
  alias Preme.Playtest.Policy.Heuristic
  alias PremeMl.Native.{State, Ranker, Choices, IR, Sickness}

  def seat(scorer, opts \\ []) do
    {__MODULE__,
     %{
       scorer: scorer,
       on_decision: opts[:on_decision],
       on_delegate: opts[:on_delegate],
       on_submit: opts[:on_submit],
       on_submit_meta: opts[:on_submit_meta],
       combat_planner: opts[:combat_planner],
       sickness: Sickness.new(),
       track_sickness?: Keyword.get(opts, :track_sickness?, true)
     }}
  end

  @doc """
  Run with expanded decks (lists of CardDefinition structs) and policies
  keyed by atom seat IDs. The PREME runner handles mana payment, forced
  actions and validation. No transcript or model audit is requested.
  """
  def play(store, decks, policies, opts \\ []) do
    true = MapSet.new(Map.keys(decks)) == MapSet.new(Map.keys(policies))
    opts = Keyword.take(opts, [:seed, :max_steps, :max_turns, :turn_order, :check_invariants?])
    Runner.play_game(%{store: store}, decks, [policies: policies] ++ opts)
  end

  @doc "Collect training rows only for completed games with verified submissions."
  defdelegate record(store, decks, scorers, opts \\ []), to: PremeMl.Native.Record

  @impl true
  def choose_action(view, legal, events, ctx) do
    {view, ctx} = maybe_track_sickness(view, events, Sickness.proven_awake_from_legal(legal), ctx)

    # PaymentPlanner handles simple mana activations. Keep every distinct
    # spell, ability ID, special action, face and alternative cost.
    actions = Enum.reject(legal, &(&1 == :concede or match?({:activate_mana_ability, _, _}, &1)))
    teacher = fn -> elem(Heuristic.choose_action(view, legal, events, ctx), 0) end
    {action, ctx} = decide(view, events, :priority, actions, teacher, ctx)
    emit_submit(ctx, action, :priority, false)
    {action, ctx}
  end

  @impl true
  def answer_prompt(view, prompt, events, ctx) do
    {view, ctx} =
      maybe_track_sickness(view, events, Sickness.proven_awake_from_prompt(prompt), ctx)

    {answer, ctx} = prompt_answer(view, prompt, events, ctx)
    emit_submit(ctx, {:respond, prompt.id, answer}, prompt.kind, prompt[:cancellable?] == true)
    {answer, ctx}
  end

  defp emit_submit(ctx, action, kind, cancellable?) do
    if ctx[:on_submit], do: ctx.on_submit.(action)

    if ctx[:on_submit_meta],
      do: ctx.on_submit_meta.(%{action: action, kind: kind, cancellable?: cancellable?})
  end

  defp maybe_track_sickness(view, events, proven_awake, %{track_sickness?: true} = ctx) do
    # PREME Projection.Facts populates live `:summoning_sick?` on every battlefield
    # permanent; skip the legacy fallback tracker whenever the engine supplied it.
    bf = view[:battlefield]

    if is_list(bf) and Enum.all?(bf, &is_boolean(&1[:summoning_sick?])) do
      {view, ctx}
    else
      tracker = Map.get(ctx, :sickness) || Sickness.new()
      {enriched, next_tracker} = Sickness.update(tracker, view, events, proven_awake)
      {enriched, Map.put(ctx, :sickness, next_tracker)}
    end
  end

  defp maybe_track_sickness(view, _events, _proven_awake, ctx), do: {view, ctx}

  defp prompt_answer(view, prompt, events, ctx) do
    teacher = fn -> elem(Heuristic.answer_prompt(view, prompt, events, ctx), 0) end

    case Choices.choices(prompt) do
      {:sequence, ids, min, max} ->
        expected = if ctx.scorer == :teacher, do: teacher.(), else: []

        request = %{
          state: State.build(view, events, ctx.card_store),
          kind: prompt.kind,
          source: get_in(prompt, [:source, :object_id]),
          assigned: [],
          actions: []
        }

        {sequence(request, ids, min, max, expected, ctx), ctx}

      {:scry_seq, ids, other_key} ->
        expected = if ctx.scorer == :teacher, do: teacher.(), else: %{other_key => [], top: []}

        request = %{
          state: State.build(view, events, ctx.card_store),
          kind: prompt.kind,
          source: get_in(prompt, [:source, :object_id]),
          assigned: %{other_key => [], top: []},
          actions: []
        }

        {scry_sequence(request, ids, other_key, expected, ctx), ctx}

      {:combat, mode} ->
        combat(view, events, prompt, mode, teacher, ctx)

      [_ | _] = answers ->
        decide(view, events, prompt.kind, answers, teacher, ctx)

      other when other in [[], :delegate] ->
        if ctx.on_delegate, do: ctx.on_delegate.(prompt.kind)
        {teacher.(), ctx}
    end
  end

  # Variable-length selection without replacement. nil means done.
  defp sequence(req, ids, min, max, expected, ctx) do
    n = length(req.assigned)

    if n >= max or ids == [] do
      req.assigned
    else
      actions = if n >= min, do: [nil | ids], else: ids

      case select(%{req | actions: actions}, fn -> Enum.at(expected, n) end, ctx) do
        nil ->
          req.assigned

        id ->
          sequence(
            %{req | assigned: req.assigned ++ [id]},
            List.delete(ids, id),
            min,
            max,
            expected,
            ctx
          )
      end
    end
  end

  # Multi-card scry / surveil: decide top vs bottom/graveyard per card sequentially.
  defp scry_sequence(req, ids, other_key, expected, ctx) do
    top_set = MapSet.new(Map.get(expected, :top, []))

    Enum.reduce(ids, %{other_key => [], top: []}, fn oid, acc ->
      step_req = %{req | assigned: acc, actions: [{:top, oid}, {:bury, oid}]}

      teacher_choice = fn ->
        if MapSet.member?(top_set, oid), do: {:top, oid}, else: {:bury, oid}
      end

      case select(step_req, teacher_choice, ctx) do
        {:top, ^oid} -> Map.update!(acc, :top, &(&1 ++ [oid]))
        {:bury, ^oid} -> Map.update!(acc, other_key, &(&1 ++ [oid]))
      end
    end)
  end

  # Build an assignment one participant at a time. The model can see
  # earlier assignments in the same prompt. PREME validates the joint plan.
  defp combat(view, events, prompt, mode, teacher, ctx) do
    opts = prompt.options
    state = State.build(view, events, ctx.card_store)

    if is_function(ctx[:combat_planner], 5) and ctx.scorer != :teacher do
      {ctx.combat_planner.(view, prompt, state, mode, ctx), ctx}
    else
      offer =
        case prompt[:choice_spec] do
          {:combat_assign, %{} = o} -> o
          _ -> prompt[:combat_offer]
        end

      baseline = if ctx.scorer == :teacher, do: teacher.(), else: %{}
      defender_lands = defender_battlefield_lands(state)
      candidates = if offer, do: offer.candidates, else: opts.candidates

      # Buffer on_decision rows during :declare_blockers so any row invalidated
      # by menace fallback is dropped rather than contradicting the committed plan.
      {plan, _offer_partial, buffered_rows} =
        candidates
        |> Enum.with_index()
        |> Enum.reduce({%{}, %{}, []}, fn {id, idx}, {plan, offer_partial, rows_acc} ->
          remaining_blockers =
            if is_nil(offer) and mode == :block,
              do: Enum.drop(candidates, idx + 1) |> Enum.map(&Map.fetch!(state.nodes, &1)),
              else: []

          choices =
            if offer do
              Preme.Combat.legal_next_assignments(offer, offer_partial, id)
              |> Enum.map(fn
                :skip -> nil
                other -> other
              end)
            else
              case mode do
                :attack ->
                  targets = Policy.attack_targets(opts, id)

                  if id in Map.get(opts, :required_attackers, []),
                    do: targets,
                    else: [nil | targets]

                :block ->
                  blocker = Map.fetch!(state.nodes, id)

                  targets =
                    for aid <- opts.attackers,
                        attacker = Map.fetch!(state.nodes, aid),
                        possible_block?(blocker, attacker, defender_lands),
                        menace_feasible?(attacker, aid, plan, remaining_blockers, defender_lands),
                        do: [aid]

                  [nil | targets]
              end
            end

          choices = if choices == [], do: [nil], else: choices

          request = %{
            state: state,
            kind: prompt.kind,
            source: id,
            assigned: plan,
            actions: choices
          }

          teacher_fn = fn ->
            ans = baseline[id]
            if ans in choices, do: ans, else: hd(choices)
          end

          row_ref = make_ref()

          step_ctx =
            if mode == :block and is_function(ctx.on_decision, 1) do
              %{ctx | on_decision: fn row -> Process.put(row_ref, row) end}
            else
              ctx
            end

          chosen = select(request, teacher_fn, step_ctx)
          captured = Process.delete(row_ref)
          next_rows = if captured, do: [{id, captured} | rows_acc], else: rows_acc

          case chosen do
            nil -> {plan, Map.put(offer_partial, id, :skip), next_rows}
            answer -> {Map.put(plan, id, answer), Map.put(offer_partial, id, answer), next_rows}
          end
        end)

      final_plan =
        cond do
          offer != nil ->
            Preme.Combat.repair_partial_plan(offer, plan) || plan

          mode == :block ->
            sanitize_menace(plan, state)

          true ->
            plan
        end

      if mode == :block and is_function(ctx.on_decision, 1) do
        buffered_rows
        |> Enum.reverse()
        |> Enum.each(fn {bid, row} ->
          if Map.get(final_plan, bid) == row.answer do
            ctx.on_decision.(row)
          end
        end)
      end

      {final_plan, ctx}
    end
  end

  @doc """
  Checks all public keyword evasion rules matching `Preme.Combat.validate_blocker_evasion`:
  flying/reach, shadow, fear, intimidate, horsemanship, protection (projected string
  or raw IR), and all 10 landwalk keywords against `defender_lands`.
  """
  def possible_block?(b, a, defender_lands \\ []) do
    a_kws = a[:keywords] || []
    b_kws = b[:keywords] || []
    b_types = b[:types] || []
    b_colors = b[:colors] || []
    a_colors = a[:colors] || []

    flying_ok? = :flying not in a_kws or :flying in b_kws or :reach in b_kws
    shadow_ok? = :shadow in a_kws == :shadow in b_kws
    horsemanship_ok? = :horsemanship not in a_kws or :horsemanship in b_kws
    fear_ok? = :fear not in a_kws or :artifact in b_types or :black in b_colors

    intimidate_ok? =
      :intimidate not in a_kws or :artifact in b_types or
        Enum.any?(a_colors, &(&1 in b_colors))

    prot_ok? = not IR.protected_from_blocker?(a_kws, b)

    landwalk_ok? =
      not Enum.any?(IR.landwalk_keywords(), fn kw ->
        kw in a_kws and Enum.any?(defender_lands, &IR.land_matches_landwalk?(&1, kw))
      end)

    flying_ok? and shadow_ok? and horsemanship_ok? and fear_ok? and intimidate_ok? and
      prot_ok? and landwalk_ok?
  end

  @doc """
  Removes illegal lone blocks assigned to `:menace` attackers (CR 702.110b).
  """
  def sanitize_menace(plan, state) when is_map(plan) do
    counts =
      Enum.reduce(plan, %{}, fn {_bid, aids}, acc ->
        Enum.reduce(List.wrap(aids), acc, fn aid, m -> Map.update(m, aid, 1, &(&1 + 1)) end)
      end)

    illegal_menace =
      for {aid, 1} <- counts,
          node = state.nodes[aid],
          is_map(node) and :menace in (node[:keywords] || []),
          into: MapSet.new(),
          do: aid

    if MapSet.size(illegal_menace) == 0 do
      plan
    else
      Enum.reduce(plan, %{}, fn {bid, aids}, acc ->
        kept = Enum.reject(List.wrap(aids), &MapSet.member?(illegal_menace, &1))
        if kept == [], do: acc, else: Map.put(acc, bid, kept)
      end)
    end
  end

  defp menace_feasible?(attacker, aid, plan, remaining_blockers, defender_lands) do
    if :menace not in (attacker[:keywords] || []) do
      true
    else
      already_assigned =
        Enum.count(plan, fn {_bid, aids} -> aid in List.wrap(aids) end)

      already_assigned >= 1 or
        Enum.any?(remaining_blockers, &possible_block?(&1, attacker, defender_lands))
    end
  end

  defp defender_battlefield_lands(state) do
    me = state.viewer

    for {_id, c} <- state.nodes,
        c[:zone] == :battlefield and c[:controller_id] == me and :land in (c[:types] || []),
        do: c
  end

  defp decide(view, events, kind, actions, teacher, ctx) do
    request = %{
      state: State.build(view, events, ctx.card_store),
      kind: kind,
      source: get_in(view, [:pending_prompt, :source, :object_id]),
      assigned: %{},
      actions: actions
    }

    {select(request, teacher, ctx), ctx}
  end

  defp select(%{actions: [answer]}, _, _), do: answer

  defp select(req, teacher, ctx) do
    {index, probs} =
      case ctx.scorer do
        :teacher ->
          answer = teacher.()
          i = Enum.find_index(req.actions, &(&1 === answer))

          if is_nil(i),
            do: raise(ArgumentError, "teacher answer missing from #{req.kind} candidates")

          {i, List.replace_at(List.duplicate(0.0, length(req.actions)), i, 1.0)}

        scorer ->
          logits = if is_function(scorer, 1), do: scorer.(req), else: Ranker.logits(scorer, req)

          unless is_list(logits) and length(logits) == length(req.actions) and
                   Enum.all?(logits, &is_number/1),
                 do: raise(ArgumentError, "expected one numeric logit per engine choice")

          probs = Ranker.softmax(logits)
          top = Enum.max(probs)
          {Enum.find_index(probs, &(&1 == top)), probs}
      end

    answer = Enum.fetch!(req.actions, index)

    if ctx.on_decision,
      do: ctx.on_decision.(%{request: req, selected: index, answer: answer, probabilities: probs})

    answer
  end
end

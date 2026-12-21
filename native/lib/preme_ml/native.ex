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
  alias PremeMl.Native.{State, Ranker, Choices}

  def seat(scorer, opts \\ []) do
    {__MODULE__,
     %{
       scorer: scorer,
       on_decision: opts[:on_decision],
       on_delegate: opts[:on_delegate],
       on_submit: opts[:on_submit]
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
    # PaymentPlanner handles simple mana activations. Keep every distinct
    # spell, ability ID, special action, face and alternative cost.
    actions = Enum.reject(legal, &(&1 == :concede or match?({:activate_mana_ability, _, _}, &1)))
    teacher = fn -> elem(Heuristic.choose_action(view, legal, events, ctx), 0) end
    {action, _} = result = decide(view, events, :priority, actions, teacher, ctx)
    if ctx.on_submit, do: ctx.on_submit.(action)
    result
  end

  @impl true
  def answer_prompt(view, prompt, events, ctx) do
    {answer, _} = result = prompt_answer(view, prompt, events, ctx)
    if ctx.on_submit, do: ctx.on_submit.({:respond, prompt.id, answer})
    result
  end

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

  # Build an assignment one participant at a time. The model can see
  # earlier assignments in the same prompt. PREME validates the joint plan.
  defp combat(view, events, prompt, mode, teacher, ctx) do
    opts = prompt.options
    baseline = if ctx.scorer == :teacher, do: teacher.(), else: %{}
    state = State.build(view, events, ctx.card_store)

    plan =
      Enum.reduce(opts.candidates, %{}, fn id, plan ->
        choices =
          case mode do
            :attack ->
              targets = Policy.attack_targets(opts, id)
              if id in Map.get(opts, :required_attackers, []), do: targets, else: [nil | targets]

            :block ->
              blocker = Map.fetch!(state.nodes, id)

              targets =
                for aid <- opts.attackers,
                    possible_block?(blocker, Map.fetch!(state.nodes, aid)),
                    do: [aid]

              [nil | targets]
          end

        request = %{state: state, kind: prompt.kind, source: id, assigned: plan, actions: choices}

        case select(request, fn -> baseline[id] end, ctx) do
          nil -> plan
          answer -> Map.put(plan, id, answer)
        end
      end)

    {plan, ctx}
  end

  # Projected candidates do not encode every pairwise rule. PREME
  # remains the authority on the completed assignment.
  defp possible_block?(b, a) do
    :flying not in a.keywords or :flying in b.keywords or :reach in b.keywords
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

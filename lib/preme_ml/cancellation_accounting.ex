defmodule PremeMl.CancellationAccounting do
  @moduledoc """
  Reconciles raw cancellations and decision evidence. Call alongside engine replay,
  which authenticates the rollback sets, prompts and retry links. This does not
  authorize revisions or certify a recording.
  """

  alias Preme.Playtest.{Attempt, Session}
  alias Preme.Prompt.StackContext

  @attempt_fields ~w(attempt_index prompt_kind prompt_id recovery_of step_before step_after outcome)a

  @doc """
  Replay with PREME's own open announcement frames. The callback sees the
  state before each attempt so independent label checks use this same pass.
  """
  def replay!(bundle, store, accounting, initial, visit) do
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

    fields = if accounting.historical?, do: [:outcome], else: @attempt_fields

    start = {state, Session.new(), %{}, initial}

    {final, _, _, acc} =
      Enum.reduce(bundle.attempts, start, fn a, {st, session, inputs, acc} ->
        unless accounting.historical?, do: check_owner!(a, st, session, inputs)
        opts = [card_store: store] ++ Keyword.take(Map.to_list(a), [:manland_exclude_oid])
        {res, rec, session} = Session.run(session, st, a.player_id, a.action, opts)

        unless Map.take(rec, fields) == Map.take(a, fields) do
          raise "attempt diverged at #{a.attempt_index}"
        end

        inputs =
          if a.source in [:policy, :fallback] and rec.outcome == :ok,
            do: Map.put(inputs, rec.attempt_index, a),
            else: inputs

        next =
          case res do
            {:ok, s, _} -> s
            _ -> st
          end

        {next, session, inputs, visit.(a, st, acc)}
      end)

    {final, acc}
  end

  defp check_owner!(%{source: source} = a, st, session, inputs)
       when source in [:auto_cancel, :auto_prompt, :auto_pay] do
    expected =
      with %{player_id: pid} = prompt <- st.pending_prompt,
           true <- pid == a.player_id and StackContext.announcement_open?(prompt),
           [%{action_id: action, ids: ids} | _] when action not in [nil, :none] <- session.frames,
           true <- StackContext.action_id(prompt) == action,
           %{player_id: ^pid, decision_ref: ref} <- Enum.find_value(ids, &inputs[&1]) do
        ref
      else
        _ -> nil
      end

    unless a.decision_ref === expected do
      raise "automatic attempt #{a.attempt_index} expected owner #{inspect(expected)}, got #{inspect(a.decision_ref)}"
    end
  end

  defp check_owner!(_, _, _, _), do: :ok

  def verify(bundle, replay) do
    prov = get_in(bundle, [:meta, :provenance])

    historical =
      is_map(prov) and prov == replay[:provenance] and
        PremeMl.RecordingGate.historical_pair?({prov[:preme_rev], prov[:preme_agents_rev]})

    attempts = bundle.attempts

    events =
      Enum.filter(attempts, &(&1.source == :auto_cancel or match?({:cancelled, _}, &1.outcome)))

    undone =
      for %{outcome: {:cancelled, rb}} <- events,
          i <- rb.rolled_back_attempts,
          into: MapSet.new(),
          do: i

    ds = for %{decision: d} <- replay.beats, is_map(d), do: d
    subs = for d <- ds, d.substituted?, do: d.id

    unless historical do
      check!(attempts, events, ds, subs, replay.result, bundle)
    end

    {:ok,
     %{
       historical?: historical,
       undone: undone,
       cancellations: Enum.map(events, &{&1.attempt_index, &1.decision_ref}),
       rolled_back: for(d <- ds, d[:rolled_back_by], do: {d.id, d.rolled_back_by}),
       substitutions: subs
     }}
  rescue
    e in [KeyError, BadMapError, Protocol.UndefinedError, ArgumentError] ->
      {:error, {:malformed_accounting, Exception.message(e)}}
  catch
    {:invalid, why} -> {:error, why}
  end

  defp ensure!(condition, reason) do
    unless condition, do: throw({:invalid, reason})
  end

  defp check!(attempts, events, ds, subs, result, bundle) do
    by_index =
      Map.new(Enum.with_index(attempts, 1), fn {a, i} ->
        ensure!(a.attempt_index === i, {:attempt_index, i})
        {i, a}
      end)

    # Establish ownership from successful policy input inside the engine's
    # undo set. A newer policy choice in that same announcement takes over.
    rollbacks =
      Enum.reduce(events, %{}, fn a, acc ->
        i = a.attempt_index
        ensure!(a.decision_ref != nil, {:unattributed_cancellation, i})

        ensure!(
          match?({:cancelled, %{rolled_back_attempts: _, root_attempt: _}}, a.outcome),
          {:orphan_auto_cancel, i}
        )

        {:cancelled, rb} = a.outcome
        ids = rb.rolled_back_attempts

        ensure!(
          is_list(ids) and ids != [] and ids == Enum.sort(Enum.uniq(ids)) and
            hd(ids) == rb.root_attempt and List.last(ids) < i,
          {:rollback_membership, i}
        )

        members = Enum.map(ids, &Map.fetch!(by_index, &1))
        ensure!(Enum.all?(members, &(&1.outcome == :ok)), {:rollback_membership, i})
        inputs = Enum.filter(members, &(&1.source in [:policy, :fallback]))
        # Every automatic step inside the same rollback frame must agree
        # with the policy input that owns that portion of the announcement.
        Enum.reduce(members, nil, fn step, active ->
          if step.source in [:policy, :fallback] do
            step
          else
            ensure!(
              active && step.source in [:auto_prompt, :auto_pay] &&
                step.decision_ref == active.decision_ref && step.player_id == active.player_id,
              {:continuation, step.attempt_index}
            )

            active
          end
        end)

        owner = List.last(inputs)

        ensure!(
          owner && owner.decision_ref == a.decision_ref && owner.player_id == a.player_id,
          {:wrong_owner, i, a.decision_ref}
        )

        ensure!(
          a.action == {:respond, a.prompt_id, :cancel} and
            a.source in [:auto_cancel, :auto_prompt],
          {:cancel_action, i}
        )

        Enum.reduce(inputs, acc, fn input, m ->
          ensure!(
            !Map.has_key?(m, input.decision_ref),
            {:duplicate_rollback, i, input.decision_ref}
          )

          Map.put(m, input.decision_ref, i)
        end)
      end)

    check_links!(attempts)
    groups = Enum.group_by(attempts, & &1.decision_ref)

    for a <- Map.get(groups, nil, []) do
      ensure!(
        a.source in [:auto_pass, :auto_prompt, :auto_pay],
        {:unattributed_attempt, a.attempt_index}
      )
    end

    ids = Enum.map(ds, & &1.id)

    ensure!(
      length(ids) == result.decision_count and
        Enum.sort(ids) == Enum.sort(Map.keys(groups) -- [nil]),
      :decision_refs
    )

    for d <- ds do
      group = Map.fetch!(groups, d.id)
      first = hd(group)

      ensure!(
        is_integer(d.id) and d.id > 0 and first.source == :policy and
          Enum.all?(group, &(&1.player_id == d.player_id)) and
          Enum.all?(tl(group), &(&1.source in [:auto_prompt, :auto_pay, :auto_cancel, :fallback])),
        {:decision_attempt, d.id}
      )

      ensure!(
        first.action == d.attempted_action or
          (first.action == :auto_pay_optional and
             d.attempted_action == {:respond, first.prompt_id, true}),
        {:proposal, d.id}
      )

      ensure!(d[:rolled_back_by] === rollbacks[d.id], {:rollback_flag, d.id, rollbacks[d.id]})
      verify_execution!(d, group)
    end

    for summary <- [result, bundle, bundle[:meta] || %{}] do
      ensure!(
        Map.get(summary, :substitutions, length(subs)) === length(subs),
        {:substitution_count, length(subs)}
      )
    end

    ensure!(Map.has_key?(result, :substitutions), :missing_substitutions)
  end

  # A retry link is engine evidence, independent of the replay's recovery.
  defp check_links!(attempts) do
    Enum.reduce(attempts, nil, fn a, previous ->
      failed = match?(%{outcome: {:error, _}}, previous)

      ensure!(
        a.recovery_of === if(failed, do: previous.attempt_index),
        {:retry_link, a.attempt_index}
      )

      if failed do
        ensure!(
          a.decision_ref == previous.decision_ref and a.player_id == previous.player_id and
            a.prompt_id == previous.prompt_id,
          {:retry_owner, a.attempt_index}
        )
      end

      case a.source do
        :fallback ->
          ensure!(failed, {:orphan_fallback, a.attempt_index})

        :auto_pay ->
          ensure!(
            a.prompt_kind == :pay_mana and
              ((a.action == :auto_pay_mana and !failed) or
                 (a.action == :auto_pay_all_sources and failed and
                    previous.action == :auto_pay_mana)),
            {:payment_attempt, a.attempt_index}
          )

        :auto_prompt ->
          ensure!(
            not is_nil(a.prompt_kind) and match?({:respond, _, _}, a.action) and
              elem(a.action, 1) == a.prompt_id,
            {:automatic_prompt, a.attempt_index}
          )

        :auto_pass ->
          ensure!(
            is_nil(a.decision_ref) and a.action == :pass_priority,
            {:automatic_pass, a.attempt_index}
          )

        _ ->
          :ok
      end

      a
    end)
  end

  defp verify_execution!(d, group) do
    cancellations = Enum.filter(group, &match?({:cancelled, _}, &1.outcome))
    retries = Enum.filter(group, &(&1.source == :fallback and &1.outcome == :ok))
    ensure!(length(cancellations) <= 1 and length(retries) <= 1, {:duplicate_recovery, d.id})
    cancel = List.first(cancellations)
    retry = List.first(retries)

    errors =
      for %{outcome: {:error, why}} = a <- group,
          a.source != :auto_pay or
            (not is_nil(cancel) and cancel.prompt_kind == :pay_mana and
               a.prompt_id == cancel.prompt_id),
          do: %{attempt_index: a.attempt_index, attempted: a.action, reason: why}

    applied = cancel || retry || hd(group)

    ensure!(
      d.applied_action == applied.action and (cancel != nil or applied.outcome == :ok),
      {:applied_action, d.id}
    )

    if cancel || retry do
      r = d.recovery

      ensure!(
        d.substituted? == true and is_map(r) and r.applied_action == applied.action and
          Enum.map(r.rejections, &Map.take(&1, [:attempt_index, :attempted, :reason])) == errors,
        {:recovery, d.id}
      )

      valid =
        cond do
          cancel && cancel.prompt_kind == :pay_mana ->
            pay = Enum.take(errors, -2)

            cancel.source == :auto_cancel and cancel.recovery_of != nil and
              r.path == :pay_mana_cancel and
              Enum.map(pay, & &1.attempted) == [:auto_pay_mana, :auto_pay_all_sources] and
              r.reason == hd(pay).reason and cancel == List.last(group)

          cancel ->
            r.path == :auto_prompt_cancel and cancel == List.last(group) and
              case {cancel.source, cancel.prompt_kind} do
                {:auto_cancel, :choose_hybrid} ->
                  r.reason == :no_payable_hybrid

                {:auto_cancel, kind} when kind in [:choose_x, :choose_squad] ->
                  r.reason == :proven_impossible

                {:auto_prompt, _} ->
                  r.reason == :unpayable_prompt

                _ ->
                  false
              end

          true ->
            expected =
              cond do
                retry.action == :pass_priority -> :priority_pass_fallback
                hd(group).action == :auto_pay_optional -> :optional_cost_fallback
                true -> :prompt_fallback
              end

            errors != [] and r.reason == hd(errors).reason and r.path == expected
        end

      ensure!(valid, {:recovery_path, d.id})
    else
      ensure!(
        d.substituted? == false and d.recovery == nil and errors == [],
        {:unexpected_recovery, d.id}
      )
    end
  end
end

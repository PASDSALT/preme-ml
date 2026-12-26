defmodule PremeMl.CancellationAccountingTest do
  use ExUnit.Case, async: true
  alias PremeMl.{CancellationAccounting, RecordingGate, RowCheck}

  defp attempt(i, source, ref, action, outcome, kind \\ nil, retry \\ nil) do
    %{
      attempt_index: i,
      source: source,
      decision_ref: ref,
      player_id: "seat2",
      action: action,
      outcome: outcome,
      prompt_kind: kind,
      prompt_id: if(kind, do: 8),
      recovery_of: retry
    }
  end

  defp decision(id, action, rollback, recovery \\ nil) do
    %{
      decision: %{
        id: id,
        player_id: "seat2",
        attempted_action: action,
        applied_action: if(recovery, do: recovery.applied_action, else: action),
        rolled_back_by: rollback,
        recovery: recovery,
        substituted?: recovery != nil
      }
    }
  end

  defp game(attempts, beats) do
    {%{attempts: attempts},
     %{beats: beats, result: %{substitutions: 1, decision_count: length(beats)}}}
  end

  defp hybrid do
    cancel = {:respond, 8, :cancel}

    recovery = %{
      path: :auto_prompt_cancel,
      reason: :no_payable_hybrid,
      rejections: [],
      applied_action: cancel
    }

    game(
      [
        attempt(1, :policy, 1, :cast, :ok),
        attempt(
          2,
          :auto_cancel,
          1,
          cancel,
          {:cancelled, %{root_attempt: 1, rolled_back_attempts: [1]}},
          :choose_hybrid
        ),
        attempt(3, :policy, 2, :cast, :ok)
      ],
      [decision(1, :cast, 2, recovery), decision(2, :cast, nil)]
    )
  end

  defp refuse(b, r, reason) do
    assert {:error, ^reason} = RecordingGate.check_alignment(b, r, nil)

    assert_raise RuntimeError, ~r/invalid cancellation accounting/, fn ->
      RowCheck.check!(b, r, nil, [])
    end
  end

  test "hybrid cancellation leaves a later identical proposal untouched" do
    {b, r} = hybrid()
    assert {:ok, _} = CancellationAccounting.verify(b, r)

    assert {:ok, %{cancellations: [{2, 1}], substitutions: [1], rolled_back: [{1, 2}]}} =
             CancellationAccounting.verify(b, r)

    [cast, cancel, next] = b.attempts

    for {change, why} <- [
          {%{decision_ref: nil}, {:unattributed_cancellation, 2}},
          {%{decision_ref: 2}, {:wrong_owner, 2, 2}},
          {%{player_id: "seat1"}, {:wrong_owner, 2, 1}},
          {%{outcome: :ok}, {:orphan_auto_cancel, 2}},
          {%{outcome: {:cancelled, %{root_attempt: 1, rolled_back_attempts: []}}},
           {:rollback_membership, 2}},
          {%{action: :pass_priority}, {:cancel_action, 2}}
        ] do
      refuse(%{b | attempts: [cast, Map.merge(cancel, change), next]}, r, why)
    end

    refuse(b, put_in(r.result.substitutions, 0), {:substitution_count, 1})
    refuse(Map.put(b, :substitutions, 2), r, {:substitution_count, 1})
    refuse(b, put_in(r.beats, [decision(1, :cast, 2), List.last(r.beats)]), {:applied_action, 1})

    refuse(
      b,
      put_in(r, [:beats, Access.at(0), :decision, :recovery, :reason], :other),
      {:recovery_path, 1}
    )

    refuse(
      b,
      put_in(r, [:beats, Access.at(1), :decision, :rolled_back_by], 2),
      {:rollback_flag, 2, nil}
    )
  end

  test "S4 empty autonomous undo set never vanishes" do
    {b, r} =
      game(
        [
          attempt(
            1,
            :auto_cancel,
            nil,
            {:respond, 8, :cancel},
            {:cancelled, %{root_attempt: nil, rolled_back_attempts: []}},
            :pay_mana
          )
        ],
        []
      )

    refuse(b, put_in(r.result.substitutions, 0), {:unattributed_cancellation, 1})
  end

  test "a retry and subsequent payment cancellation share one substitution" do
    choice = {:respond, 8, [99]}
    fallback = {:respond, 8, [1]}

    prefix = [
      attempt(1, :policy, 1, :cast, :ok),
      attempt(2, :policy, 2, choice, {:error, :invalid}, :choose_modes),
      attempt(3, :fallback, 2, fallback, :ok, :choose_modes, 2)
    ]

    rejection = %{attempt_index: 2, attempted: choice, reason: :invalid}

    recovery = %{
      path: :prompt_fallback,
      reason: :invalid,
      rejections: [rejection],
      applied_action: fallback
    }

    {b, r} = game(prefix, [decision(1, :cast, nil), decision(2, choice, nil, recovery)])
    assert {:ok, _} = CancellationAccounting.verify(b, r)
    cancel = {:respond, 8, :cancel}

    failures = [
      attempt(5, :auto_pay, 2, :auto_pay_mana, {:error, :short}, :pay_mana),
      attempt(6, :auto_pay, 2, :auto_pay_all_sources, {:error, :short}, :pay_mana, 5)
    ]

    evidence =
      for a <- failures,
          do: %{attempt_index: a.attempt_index, attempted: a.action, reason: :short}

    recovery = %{
      path: :pay_mana_cancel,
      reason: :short,
      rejections: [rejection | evidence],
      applied_action: cancel
    }

    for kind <- [:choose_hybrid, :choose_targets] do
      auto = attempt(4, :auto_prompt, 2, {:respond, 8, 1}, :ok, kind)

      last =
        attempt(
          7,
          :auto_cancel,
          2,
          cancel,
          {:cancelled, %{root_attempt: 1, rolled_back_attempts: [1, 3, 4]}},
          :pay_mana,
          6
        )

      {b, r} =
        game(prefix ++ [auto] ++ failures ++ [last], [
          decision(1, :cast, 7),
          decision(2, choice, 7, recovery)
        ])

      assert {:ok, _} = CancellationAccounting.verify(b, r)

      assert {:ok, %{substitutions: [2], rolled_back: [{1, 7}, {2, 7}]}} =
               CancellationAccounting.verify(b, r)

      refuse(
        b,
        put_in(r, [:beats, Access.at(0), :decision, :rolled_back_by], nil),
        {:rollback_flag, 1, 7}
      )

      refuse(
        b,
        put_in(r, [:beats, Access.at(1), :decision, :recovery, :rejections], evidence),
        {:recovery, 2}
      )

      refuse(put_in(b, [:attempts, Access.at(6), :decision_ref], 1), r, {:wrong_owner, 7, 1})
      refuse(put_in(b, [:attempts, Access.at(3), :decision_ref], nil), r, {:continuation, 4})
      refuse(put_in(b, [:attempts, Access.at(6), :recovery_of], 5), r, {:retry_link, 7})
    end
  end

  test "only matching historical pairs retain legacy alignment" do
    {b, r} = hybrid()
    b = put_in(b, [:attempts, Access.at(1), :decision_ref], nil)
    [p9, p6] = RecordingGate.approved_revision_pairs()

    for {p, d} <- [p9, p6, {elem(p9, 0), elem(p6, 1)}] do
      prov = %{preme_rev: p, preme_agents_rev: d, preme_dirty?: false, preme_agents_dirty?: false}
      bundle = Map.put(b, :meta, %{provenance: prov})
      replay = Map.put(r, :provenance, prov)

      if {p, d} in [p9, p6] do
        assert :ok = RecordingGate.check_alignment(bundle, replay, nil)
        assert {:ok, %{cancellations: [{2, nil}]}} = CancellationAccounting.verify(bundle, replay)
      else
        assert {:error, {:unapproved_revision_pair, ^p, ^d}} =
                 RecordingGate.check_provenance(prov, prov)

        refuse(bundle, replay, {:unattributed_cancellation, 2})
      end
    end
  end
end

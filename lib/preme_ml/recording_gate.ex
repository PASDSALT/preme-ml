defmodule PremeMl.RecordingGate do
  @moduledoc """
  Verify trusted local v4 bundles once, before admitting the paired replay to training.
  The adjacent JSON receipt binds the result to the exact compressed replay bytes
  and records the exact `preme` and `preme-agents` provenance that created it.
  Receipts are local cache entries, not authentication for third-party recordings.

  Approved revision combinations are kept in one place
  (`@approved_revision_pairs`), pairing each reviewed `preme` commit with its
  matched `preme-agents` commit so mixed combinations fail closed while
  preserving verification of historical reviewed receipts. Recordings without a
  provenance stamp, made from a dirty checkout, from an unknown or mismatched
  revision combination, or carrying an older receipt version are refused with an
  explicit reason.
  """
  alias Preme.Playtest.Reproducer
  alias PremeAgents.Replay

  @receipt_version 4
  @approved_store "ef77a58e336043c0a82953f881eaa0c99259bc58cbaa39b76682483c3f279eff"

  # Single source of truth for reviewed (preme, preme_agents) revision combinations
  # admitted to training datasets. Pairs are checked jointly so mixed combinations
  # across releases fail closed while historical P6/D6 receipts remain verifiable.
  @historical_pairs [
    # Reviewed P9 / D7 pair
    {"0066cfe81338ca49f0c827964665d5373c7aa50b", "ebfc7764b54188cdb6f6fc7d543c74e40f80f581"},
    # Historical P6 / D6 pair
    {"3278bf9082d850bebc86ecd7774ebfe9dd800f2e", "6c6f3777160bae4eb7ed0798bef1f12e64463450"}
  ]

  @approved_revision_pairs @historical_pairs
  def historical_pair?(pair), do: pair in @historical_pairs

  @approved_preme_revs Enum.map(@approved_revision_pairs, &elem(&1, 0))
  @approved_preme_agents_revs Enum.map(@approved_revision_pairs, &elem(&1, 1))

  @spec receipt_version() :: pos_integer()
  def receipt_version, do: @receipt_version

  def approved_store, do: @approved_store

  def approved_revision_pairs, do: @approved_revision_pairs

  def production_revisions do
    %{
      preme: @approved_preme_revs,
      preme_agents: @approved_preme_agents_revs
    }
  end

  def certify(path, bundle_path, store, expected \\ nil) do
    certify_as(path, bundle_path, store, expected, :verified)
  end

  @doc false
  def certify_fixture(path, bundle_path, store, expected \\ nil),
    do: certify_as(path, bundle_path, store, expected, :fixture)

  defp certify_as(path, bundle_path, store, expected, mode) do
    bytes = File.read!(path)
    digest = fingerprint(bytes)
    result = verify(bytes, bundle_path, store, expected, mode)

    receipt =
      case result do
        {:ok, store_digest, prov} ->
          %{
            version: @receipt_version,
            sha256: digest,
            status: "verified",
            build_check: prov[:build_check],
            store_digest: store_digest,
            provenance: serialize_provenance(prov)
          }

        {:error, why} ->
          %{
            version: @receipt_version,
            sha256: digest,
            status: "rejected",
            reason: inspect(why, limit: 12)
          }
      end

    File.write!(path <> ".verification.json", Jason.encode!(receipt))
    if match?({:ok, _, _}, result), do: :ok, else: result
  end

  def load(path, store_digest \\ nil) do
    with {:ok, replay, _} <- load_source(path, store_digest), do: {:ok, replay}
  end

  @doc false
  def load_fixture(path, digest \\ nil) do
    with {:ok, replay, _} <- load_fixture_source(path, digest), do: {:ok, replay}
  end

  @doc false
  def load_fixture_source(path, digest), do: read_source(path, digest, :fixture)
  def load_source(path, digest), do: read_source(path, digest, :verified)

  defp read_source(path, store_digest, mode) do
    with {:ok, raw} <- File.read(path <> ".verification.json"),
         {:ok, receipt} <- Jason.decode(raw),
         :ok <- check_receipt_status(receipt),
         :ok <- check_receipt_version(receipt),
         %{
           "sha256" => hash,
           "store_digest" => store
         }
         when is_binary(hash) and is_binary(store) <- receipt,
         :ok <- check_receipt_provenance(Map.get(receipt, "provenance")),
         :ok <- require_match(receipt["build_check"] == Atom.to_string(mode), :unchecked_build),
         :ok <- require_match(mode == :fixture or store == @approved_store, :unapproved_store),
         :ok <- require_match(is_nil(store_digest) or store_digest == store, :store_mismatch),
         {:ok, bytes} <- File.read(path),
         :ok <- require_match(hash == fingerprint(bytes), :changed_replay) do
      with {:ok, replay} <- Replay.decode(bytes),
           :ok <-
             require_match(
               mode == :fixture or
                 (replay.provenance[:build_check] == :verified and
                    serialize_provenance(replay.provenance) == receipt["provenance"]),
               :unchecked_build
             ),
           do:
             {:ok, replay,
              %{provenance: receipt["provenance"], store_digest: store, replay_sha256: hash}}
    else
      {:error, :enoent} -> {:error, :missing_verification}
      {:error, _} = err -> err
      _ -> {:error, :invalid_verification}
    end
  rescue
    e -> {:error, {:unreadable_replay, e.__struct__, Exception.message(e)}}
  end

  @doc false
  def check_provenance(prov, replay_prov \\ nil)

  def check_provenance(
        %{
          preme_rev: preme_rev,
          preme_dirty?: preme_dirty?,
          preme_agents_rev: agents_rev,
          preme_agents_dirty?: agents_dirty?
        } = prov,
        replay_prov
      )
      when is_binary(preme_rev) and is_boolean(preme_dirty?) and
             is_binary(agents_rev) and is_boolean(agents_dirty?) do
    cond do
      not is_nil(replay_prov) and replay_prov != prov ->
        {:error, :provenance_mismatch}

      preme_dirty? ->
        {:error, :dirty_preme}

      agents_dirty? ->
        {:error, :dirty_preme_agents}

      preme_rev not in @approved_preme_revs ->
        {:error, {:unapproved_preme_revision, preme_rev}}

      agents_rev not in @approved_preme_agents_revs ->
        {:error, {:unapproved_preme_agents_revision, agents_rev}}

      {preme_rev, agents_rev} not in @approved_revision_pairs ->
        {:error, {:unapproved_revision_pair, preme_rev, agents_rev}}

      true ->
        :ok
    end
  end

  def check_provenance(_, _), do: {:error, :missing_provenance}

  defp check_receipt_status(%{"status" => "verified"}), do: :ok

  defp check_receipt_status(%{"status" => "rejected", "reason" => why}),
    do: {:error, {:rejected, why}}

  defp check_receipt_status(_), do: {:error, :invalid_verification}

  defp check_receipt_version(%{"version" => @receipt_version}), do: :ok

  defp check_receipt_version(%{"version" => v}) when is_integer(v),
    do: {:error, {:outdated_verification, v}}

  defp check_receipt_version(_), do: {:error, :invalid_verification}

  def check_receipt_provenance(%{
        "preme_rev" => preme_rev,
        "preme_dirty" => preme_dirty?,
        "preme_agents_rev" => agents_rev,
        "preme_agents_dirty" => agents_dirty?
      })
      when is_binary(preme_rev) and is_boolean(preme_dirty?) and
             is_binary(agents_rev) and is_boolean(agents_dirty?) do
    check_provenance(%{
      preme_rev: preme_rev,
      preme_dirty?: preme_dirty?,
      preme_agents_rev: agents_rev,
      preme_agents_dirty?: agents_dirty?
    })
  end

  def check_receipt_provenance(_), do: {:error, :missing_provenance}

  defp serialize_provenance(%{
         preme_rev: preme_rev,
         preme_dirty?: preme_dirty?,
         preme_agents_rev: agents_rev,
         preme_agents_dirty?: agents_dirty?
       }) do
    %{
      "preme_rev" => preme_rev,
      "preme_dirty" => preme_dirty?,
      "preme_agents_rev" => agents_rev,
      "preme_agents_dirty" => agents_dirty?
    }
  end

  def fingerprint(bytes),
    do: :crypto.hash(:sha256, bytes) |> Base.encode16(case: :lower)

  defp require_match(true, _), do: :ok
  defp require_match(false, why), do: {:error, why}

  defp verify(bytes, bundle_path, store, expected, mode) do
    b = bundle_path |> File.read!() |> :erlang.binary_to_term()
    prov = get_in(b, [:meta, :provenance])

    with {:ok, r} <- Replay.decode(bytes),
         :ok <-
           require_match(
             is_nil(expected) or
               Map.delete(r, :file_size_bytes) == Map.delete(expected, :file_size_bytes),
             :roundtrip
           ),
         :ok <-
           require_match(b.version == 4 and is_binary(b.meta.card_store_digest), :unversioned),
         :ok <- check_provenance(prov, Map.get(r, :provenance)),
         :ok <- require_match(r[:provenance] == prov, :missing_provenance),
         :ok <- require_match(prov[:build_check] == mode, :unchecked_build),
         :ok <-
           require_match(
             mode == :fixture or
               (b.meta.card_store_digest == @approved_store and
                  Preme.CardStore.snapshot_digest(store) == @approved_store),
             :unapproved_store
           ),
         :ok <-
           require_match(
             r.id == b.meta.game_id and r.matchup_id == b.meta.matchup_id and r.seed == b.seed,
             :identity
           ),
         :ok <-
           require_match(
             r.result[:scripted?] != true and
               not Enum.any?(
                 r.beats,
                 &(&1.decision && Map.has_key?(&1.decision, :policy_proposal))
               ),
             :scripted
           ),
         :ok <- require_match(b.findings == [] and b.audit_flags == [], :findings),
         :ok <-
           require_match(
             r.result.turn_count == b.turns and List.last(r.beats).seq == b.steps + 1,
             :length
           ),
         :ok <- require_match(b.meta[:replay_sha256] == fingerprint(bytes), :changed_replay),
         :ok <- check_alignment(b, r, store),
         {:clean, steps} when steps == b.steps <- Reproducer.verify_bundle(bundle_path, store) do
      case {b.status, b.outcome, r.result.outcome, r.result.winner_player_id} do
        {:finished, {:win, w}, "win", w} when is_binary(w) ->
          {:ok, b.meta.card_store_digest, prov}

        {_, {:win, _}, _, _} ->
          {:error, :outcome_mismatch}

        {_, _, out, nil} when out != "win" ->
          {:error, :non_decisive}

        _ ->
          {:error, :outcome_mismatch}
      end
    else
      {:error, _} = error -> error
      other -> {:error, {:replay_failed, other}}
    end
  rescue
    e -> {:error, {:invalid_recording, e.__struct__, Exception.message(e)}}
  end

  @doc false
  def check_alignment(b, r, store) do
    with {:ok, accounting} <- PremeMl.CancellationAccounting.verify(b, r) do
      if accounting.historical? do
        align(r, b.attempts)
      else
        PremeMl.CancellationAccounting.replay!(b, store, accounting, nil, fn _, _, _ -> nil end)

        :ok
      end
    end
  end

  defp align(r, attempts) do
    groups = Enum.group_by(attempts, & &1.decision_ref) |> Map.delete(nil)
    ds = for %{decision: d} <- r.beats, is_map(d), do: d
    refs = Enum.map(ds, & &1.id)

    cond do
      length(ds) != r.result.decision_count or length(ds) != map_size(groups) or
          Enum.sort(refs) != Enum.sort(Map.keys(groups)) ->
        {:error, :decision_refs}

      Replay.mark_rollbacks(r, attempts) != r ->
        {:error, :unmarked_rollback}

      true ->
        Enum.reduce_while(ds, :ok, fn d, _ ->
          group = Map.fetch!(groups, d.id)
          first = hd(group)

          proposed =
            first.action == d.attempted_action or
              (first.action == :auto_pay_optional and
                 d.attempted_action == {:respond, first.prompt_id, true})

          accepted =
            Enum.any?(
              group,
              &(&1.player_id == d.player_id and &1.action == d.applied_action and
                  &1.outcome == :ok)
            )

          cond do
            not proposed or first.player_id != d.player_id ->
              {:halt, {:error, {:proposal, d.id}}}

            d.substituted? != (d.recovery != nil) ->
              {:halt, {:error, {:recovery, d.id}}}

            d.substituted? or d[:rolled_back_by] != nil ->
              {:cont, :ok}

            first.outcome != :ok or first.action != d.applied_action or not accepted ->
              {:halt, {:error, {:uncommitted, d.id}}}

            true ->
              {:cont, :ok}
          end
        end)
    end
  end
end

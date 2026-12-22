defmodule PremeMl.RecordingGate do
  @moduledoc """
  Verify trusted local v4 bundles once, before admitting the paired replay to training.
  The adjacent JSON receipt binds the result to the exact compressed replay bytes.
  Receipts are local cache entries, not authentication for third-party recordings.
  """
  alias Preme.Playtest.Reproducer
  alias PremeAgents.Replay
  @receipt_version 2

  def certify(path, bundle_path, store, expected \\ nil) do
    bytes = File.read!(path)
    digest = fingerprint(bytes)
    result = verify(bytes, bundle_path, store, expected)

    receipt =
      case result do
        {:ok, store_digest} ->
          %{
            version: @receipt_version,
            sha256: digest,
            status: "verified",
            store_digest: store_digest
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
    if match?({:ok, _}, result), do: :ok, else: result
  end

  def load(path, store_digest \\ nil) do
    with {:ok, raw} <- File.read(path <> ".verification.json"),
         {:ok, receipt} <- Jason.decode(raw),
         %{
           "version" => @receipt_version,
           "status" => "verified",
           "sha256" => hash,
           "store_digest" => store
         }
         when is_binary(store) <- receipt,
         :ok <- require_match(is_nil(store_digest) or store_digest == store, :store_mismatch),
         {:ok, bytes} <- File.read(path),
         :ok <- require_match(hash == fingerprint(bytes), :changed_replay) do
      Replay.decode(bytes)
    else
      %{"status" => "rejected", "reason" => why} -> {:error, {:rejected, why}}
      {:error, :enoent} -> {:error, :missing_verification}
      {:error, _} = err -> err
      _ -> {:error, :invalid_verification}
    end
  rescue
    e -> {:error, {:unreadable_replay, e.__struct__, Exception.message(e)}}
  end

  defp fingerprint(bytes),
    do: :crypto.hash(:sha256, bytes) |> Base.encode16(case: :lower)

  defp require_match(true, _), do: :ok
  defp require_match(false, why), do: {:error, why}

  defp verify(bytes, bundle_path, store, expected) do
    b = bundle_path |> File.read!() |> :erlang.binary_to_term()

    with {:ok, r} <- Replay.decode(bytes),
         :ok <-
           require_match(
             is_nil(expected) or
               Map.delete(r, :file_size_bytes) == Map.delete(expected, :file_size_bytes),
             :roundtrip
           ),
         :ok <-
           require_match(b.version == 4 and is_binary(b.meta.card_store_digest), :unversioned),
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
             b.status == :finished and r.result.outcome == "win" and
               is_binary(r.result.winner_player_id) and
               b.outcome == {:win, r.result.winner_player_id},
             :non_decisive
           ),
         :ok <-
           require_match(
             r.result.turn_count == b.turns and List.last(r.beats).seq == b.steps + 1,
             :length
           ),
         :ok <- align(r, b.attempts),
         {:clean, steps} when steps == b.steps <- Reproducer.verify_bundle(bundle_path, store),
         :ok <- PremeMl.Native.Verification.check_mana_rollbacks(store, b) do
      {:ok, b.meta.card_store_digest}
    else
      {:error, _} = error -> error
      other -> {:error, {:replay_failed, other}}
    end
  rescue
    e -> {:error, {:invalid_recording, e.__struct__, Exception.message(e)}}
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

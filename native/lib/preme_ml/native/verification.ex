defmodule PremeMl.Native.Verification do
  @moduledoc """
  Replay an in-memory training game through PREME's file-based v4 verifier.
  Rejected callers retain the game and reason for diagnostics.
  """
  alias Preme.Playtest.{Attempt, Reproducer}

  def check(_store, _decks, %{status: status}, _digest) when status != :finished,
    do: {:error, status}

  def check(_store, _decks, %{findings: [_ | _]}, _digest), do: {:error, :findings}
  def check(_store, _decks, %{audit_flags: [_ | _]}, _digest), do: {:error, :audit_flags}

  def check(store, decks, game, digest) do
    dir =
      Path.join(
        System.tmp_dir!(),
        "preme-verify-" <> Base.url_encode64(:crypto.strong_rand_bytes(16))
      )

    File.mkdir!(dir)

    try do
      bundle = Reproducer.save_bundle(dir, decks, game, %{card_store_digest: digest})

      case Reproducer.verify_bundle(bundle, store) do
        {:clean, n} when n == game.steps -> check_mana_rollbacks(store, game, decks)
        other -> {:error, other}
      end
    after
      File.rm_rf!(dir)
    end
  rescue
    e -> {:error, {:verification_exception, e.__struct__, Exception.message(e)}}
  end

  # Session replay can deterministically repeat incorrect rollback attribution.
  # Compare raw event identities only for histories containing explicit mana activations.
  def check_mana_rollbacks(store, game, decks \\ nil) do
    last = Enum.find(Enum.reverse(game.attempts), &match?({:cancelled, _}, &1.outcome))

    if last && Enum.any?(game.attempts, &match?({:activate_mana_ability, _, _}, &1.action)) do
      decks =
        decks ||
          Map.new(game.deck_names, fn {pid, names} ->
            {pid,
             Enum.map(names, fn name ->
               {:ok, card} = Preme.CardStore.fetch_by_name(store, name)
               card
             end)}
          end)

      state =
        case Attempt.new_game(store, decks, game.turn_order, game.seed) do
          {:awaiting_input, _, _, state, _} -> state
          {:ok, state, _} -> state
        end

      check_prefix(
        state,
        store,
        Enum.take_while(game.attempts, &(&1.attempt_index <= last.attempt_index))
      )
    else
      :ok
    end
  end

  @doc false
  def check_prefix(state, store, attempts) do
    actions = Map.new(attempts, &{&1.attempt_index, &1.action})

    Enum.reduce_while(attempts, state, fn rec, current ->
      case Attempt.run(current, rec.player_id, rec.action,
             card_store: store,
             manland_exclude_oid: rec[:manland_exclude_oid]
           ) do
        {:ok, next, events} ->
          mismatch =
            for %Preme.Events.ActionCancelled{action: {:mana_ability, oid, aid}} <- events,
                {:cancelled, rollback} = rec.outcome,
                expected = {:activate_mana_ability, oid, aid},
                actions[rollback.root_attempt] != expected,
                do: {rec.attempt_index, rollback.root_attempt, expected}

          case mismatch do
            [] -> {:cont, next}
            [details | _] -> {:halt, {:error, {:mana_rollback_mismatch, details}}}
          end

        {:error, _} ->
          {:cont, current}

        _ ->
          {:halt, {:error, :rollback_replay_failed}}
      end
    end)
    |> case do
      {:error, _} = error -> error
      _ -> :ok
    end
  end
end

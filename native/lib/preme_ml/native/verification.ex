defmodule PremeMl.Native.Verification do
  @moduledoc """
  Replay an in-memory training game through PREME's file-based v4 verifier.
  `Preme.Playtest.Reproducer.verify_bundle/2` replays every attempt through
  `Preme.Playtest.Session`, checking exact `:outcome` equality (including
  activation-ID-based `root_attempt` and `rolled_back_attempts` on cancellations).
  Rejected callers retain the game and reason for diagnostics.
  """
  alias Preme.Playtest.Reproducer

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
        {:clean, n} when n == game.steps -> :ok
        other -> {:error, other}
      end
    after
      File.rm_rf!(dir)
    end
  rescue
    e -> {:error, {:verification_exception, e.__struct__, Exception.message(e)}}
  end
end

defmodule PremeMl.Native.World do
  @moduledoc """
  Hidden-information-safe determinized world sampler backed by
  `Preme.Determinize.sample/4`. Permutes only unobserved hand/library slots
  with an independent RNG while preserving viewer projections, prompt reveals,
  CR 401.5 `frozen_library_tops`, and rollback checkpoints inside pending prompts.

  Never pass engine states directly to a scorer. When sampling is unsupported
  for the current prompt context (`{:error, reason}`), callers must discard the
  branch rather than falling back to the true hidden state.
  """
  alias Preme.{Determinize, GameState}

  @doc """
  Samples a hidden-information-consistent world for `viewer`, returning
  `{:ok, sampled_state}` or `{:error, reason}` from `Preme.Determinize.sample/4`.
  """
  def sample_safe(%GameState{} = state, viewer, seed, opts \\ []) do
    Determinize.sample(state, viewer, seed, opts)
  end

  @doc """
  Like `sample_safe/4`, but returns the sampled `%Preme.GameState{}` directly
  and raises `ArgumentError` on unsupported determinization contexts.
  """
  def sample(%GameState{} = state, viewer, seed, opts \\ []) do
    case sample_safe(state, viewer, seed, opts) do
      {:ok, sampled} ->
        sampled

      {:error, reason} ->
        raise ArgumentError, "Preme.Determinize.sample/4 failed: #{inspect(reason)}"
    end
  end
end

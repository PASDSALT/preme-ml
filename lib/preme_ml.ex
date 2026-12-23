defmodule PremeMl do
  @moduledoc """
  Native neural game models for PREME with Nx, EXLA and Axon.
  """

  @doc """
  Maps a probability `p` in `[0.0, 1.0]` to `preme-agents`'s 0..4 `"score"` scale (`4.0 * p`).
  """
  @spec prob_to_score(number()) :: float()
  def prob_to_score(p) when is_number(p) do
    clamped = p |> max(0.0) |> min(1.0)
    4.0 * clamped
  end
end

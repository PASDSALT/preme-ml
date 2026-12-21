defmodule PremeMl.Learn.Lesson09 do
  @moduledoc """
  Lesson 09 Exercises — Mirror Pairing, Exact McNemar Test, 17Lands Card Attribution & Host Streaming (`Bench`, `DeckLab`, `EntityBot`).

  Run the checker with:

      mix preme_ml.learn --lesson 9
  """

  @doc """
  Summarizes mirror-paired arena results (`[%{matchup_id, pair_idx, winner_side: "A" | "B" | "D"}]`):

    * `wins_a`, `wins_b`, `draws`: exact game counts
    * `win_pct`: `Float.round(100.0 * wins_a / (wins_a + wins_b), 1)` (or `0.0` if no decisive games)
    * `sweeps_a`, `sweeps_b`: number of `{matchup_id, pair_idx}` groups of length `2`
      where BOTH games were won by `"A"` (or both by `"B"`).
  """
  @spec mirror_sweep_summary([map()]) :: map()
  def mirror_sweep_summary(_results) do
    raise "TODO: implement Lesson09.mirror_sweep_summary/1"
  end

  @doc """
  Computes the exact probability of getting `k` Heads in `n` fair coin flips
  (`choose(n, k) * (0.5)^n`) in log space (`exp(log_choose(n, k) - n * ln(2))`)
  so large `n` (like `n = 200`) never overflows `float64`!
  """
  @spec fair_coin_exact_prob(non_neg_integer(), non_neg_integer()) :: float()
  def fair_coin_exact_prob(_n, _k) do
    raise "TODO: implement Lesson09.fair_coin_exact_prob/2"
  end

  @doc """
  Exact two-sided McNemar binomial p-value for discordant paired flips
  `flips_won` ($b$) vs. `flips_lost` ($c$):

      n = b + c, k = min(b, c)
      p = min(1.0, 2.0 * sum_{i=0..k} exp(log_choose(n, i) - n * ln(2)))

  Must use log-space `log_choose` so large `n` (e.g., `n = 200`) never overflows `float64`!
  Returns `1.0` when `n == 0`.
  """
  @spec mcnemar_exact_p(non_neg_integer(), non_neg_integer()) :: float()
  def mcnemar_exact_p(_flips_won, _flips_lost) do
    raise "TODO: implement Lesson09.mcnemar_exact_p/2"
  end

  @doc """
  Computes 17Lands-style per-card win-rate attribution for `card_names` across
  `games` (each game is `%{outcome: :win | :loss | :draw, oh_cards: MapSet.t(), gih_cards: MapSet.t(), played_turns: %{name => turn}}`):

    * Ignore `:draw` games (use decisive `:win` / `:loss` games only).
    * For each unique card in `card_names`, compute:
      - `oh_n`, `oh_wr` (rounded to 1 decimal, e.g. `62.5`)
      - `gih_n`, `gih_wr`
      - `gnd_n`, `gnd_wr`
      - `iwd` = `Float.round(gih_wr - gnd_wr, 1)` when `gih_n > 0 and gnd_n > 0`, else `0.0`
      - `played_pct` = `% of gih games where card appears in played_turns`
      - `avg_first_turn` = mean of `played_turns[card]` rounded to 1 decimal (or `nil` if never played)
    * Sort output list by `{-row.iwd, -row.gih_wr, row.card}`.
  """
  @spec card_impact_report([String.t()], [map()]) :: [map()]
  def card_impact_report(_card_names, _games) do
    raise "TODO: implement Lesson09.card_impact_report/2"
  end

  @doc """
  Low-RAM host mini-batch row gather using `:binary.part/3` on an `Nx.BinaryBackend`
  tensor of arbitrary rank `{N, d1, d2, ...}` and any numeric type (`:f32`, `:s32`, `:u8`):

    * Computes `row_bytes = product(tail_dims) * div(bit_width, 8)`
    * Extracts each row `i` in `idx_list` via `:binary.part(bin, i * row_bytes, row_bytes)`
    * Returns a new `Nx.BinaryBackend` tensor of shape `{length(idx_list), d1, d2, ...}`
      with identical `Nx.type(tensor)`.
  """
  @spec gather_host_rows(Nx.Tensor.t(), [non_neg_integer()]) :: Nx.Tensor.t()
  def gather_host_rows(_tensor, _idx_list) do
    raise "TODO: implement Lesson09.gather_host_rows/2"
  end
end

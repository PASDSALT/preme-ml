defmodule PremeMl.Learn.Lesson09 do
  @moduledoc """
  Reference solution for Lesson 09 — Mirror Pairing, Exact McNemar Test, 17Lands Card Attribution & Host Streaming.
  """

  @spec mirror_sweep_summary([map()]) :: map()
  def mirror_sweep_summary(results) do
    wa = Enum.count(results, &(&1.winner_side == "A"))
    wb = Enum.count(results, &(&1.winner_side == "B"))
    dr = Enum.count(results, &(&1.winner_side == "D"))

    pairs = Enum.group_by(results, &{&1.matchup_id, &1.pair_idx})

    swp_a =
      Enum.count(pairs, fn {_, gs} ->
        length(gs) == 2 and Enum.all?(gs, &(&1.winner_side == "A"))
      end)

    swp_b =
      Enum.count(pairs, fn {_, gs} ->
        length(gs) == 2 and Enum.all?(gs, &(&1.winner_side == "B"))
      end)

    pct = if wa + wb > 0, do: Float.round(100.0 * wa / (wa + wb), 1), else: 0.0

    %{
      wins_a: wa,
      wins_b: wb,
      draws: dr,
      win_pct: pct,
      sweeps_a: swp_a,
      sweeps_b: swp_b
    }
  end

  @spec fair_coin_exact_prob(non_neg_integer(), non_neg_integer()) :: float()
  def fair_coin_exact_prob(n, k) when k < 0 or k > n, do: 0.0

  def fair_coin_exact_prob(n, k) do
    :math.exp(log_choose(n, k) - n * :math.log(2.0))
  end

  @spec mcnemar_exact_p(non_neg_integer(), non_neg_integer()) :: float()
  def mcnemar_exact_p(flips_won, flips_lost) do
    n = flips_won + flips_lost

    if n == 0 do
      1.0
    else
      k = min(flips_won, flips_lost)
      log_half_n = -n * :math.log(2.0)

      tail =
        Enum.reduce(0..k, 0.0, fn i, acc ->
          acc + :math.exp(log_choose(n, i) + log_half_n)
        end)

      min(1.0, 2.0 * tail)
    end
  end

  @spec card_impact_report([String.t()], [map()]) :: [map()]
  def card_impact_report(card_names, games) do
    decisive = Enum.filter(games, &(&1.outcome in [:win, :loss]))

    card_names
    |> Enum.uniq()
    |> Enum.map(fn card_name ->
      {oh_w, oh_n, gih_w, gih_n, gnd_w, gnd_n, pl_n, turn_sum, turn_n} =
        Enum.reduce(decisive, {0, 0, 0, 0, 0, 0, 0, 0, 0}, fn g,
                                                              {ow, on, gw, gn, nw, nn, pn, ts, tn} ->
          won = if g.outcome == :win, do: 1, else: 0
          in_oh = MapSet.member?(g.oh_cards, card_name)
          in_gih = MapSet.member?(g.gih_cards, card_name)
          played_turn = Map.get(g.played_turns, card_name)

          {
            ow + if(in_oh, do: won, else: 0),
            on + if(in_oh, do: 1, else: 0),
            gw + if(in_gih, do: won, else: 0),
            gn + if(in_gih, do: 1, else: 0),
            nw + if(not in_gih, do: won, else: 0),
            nn + if(not in_gih, do: 1, else: 0),
            pn + if(played_turn != nil, do: 1, else: 0),
            ts + (played_turn || 0),
            tn + if(played_turn != nil, do: 1, else: 0)
          }
        end)

      gih_wr = pct(gih_w, gih_n)
      gnd_wr = pct(gnd_w, gnd_n)
      oh_wr = pct(oh_w, oh_n)
      iwd = if gih_n > 0 and gnd_n > 0, do: Float.round(gih_wr - gnd_wr, 1), else: 0.0

      %{
        card: card_name,
        oh_n: oh_n,
        oh_wr: oh_wr,
        gih_n: gih_n,
        gih_wr: gih_wr,
        gnd_n: gnd_n,
        gnd_wr: gnd_wr,
        iwd: iwd,
        played_pct: pct(pl_n, gih_n),
        avg_first_turn: if(turn_n > 0, do: Float.round(turn_sum / turn_n, 1), else: nil)
      }
    end)
    |> Enum.sort_by(fn row -> {-row.iwd, -row.gih_wr, row.card} end)
  end

  @spec gather_host_rows(Nx.Tensor.t(), [non_neg_integer()]) :: Nx.Tensor.t()
  def gather_host_rows(tensor, idx_list) do
    bin = Nx.to_binary(tensor)
    type = Nx.type(tensor)
    elem_bytes = div(elem(type, 1), 8)
    tail_dims = tensor |> Nx.shape() |> Tuple.to_list() |> tl()
    row_elems = Enum.reduce(tail_dims, 1, &(&1 * &2))
    row_bytes = row_elems * elem_bytes

    out_bin =
      idx_list
      |> Enum.map(fn i -> :binary.part(bin, i * row_bytes, row_bytes) end)
      |> IO.iodata_to_binary()

    Nx.from_binary(out_bin, type, backend: Nx.BinaryBackend)
    |> Nx.reshape(List.to_tuple([length(idx_list) | tail_dims]))
  end

  defp pct(_num, 0), do: 0.0
  defp pct(num, den), do: Float.round(100.0 * num / den, 1)

  defp log_choose(n, k) when k < 0 or k > n, do: -1.0e9
  defp log_choose(_n, 0), do: 0.0
  defp log_choose(n, n), do: 0.0

  defp log_choose(n, k) do
    k = min(k, n - k)

    Enum.reduce(1..k, 0.0, fn i, acc ->
      acc + :math.log(n - k + i) - :math.log(i)
    end)
  end
end

defmodule PremeMl.Learn.Lesson00 do
  @moduledoc """
  Reference solution for Lesson 00 — Foundations, Features, Leakage Prevention & Linear Algebra.
  """

  @spec dot_and_cosine([number()], [number()]) :: map()
  def dot_and_cosine(a, b) do
    d = dot(a, b)
    na = l2_norm(a)
    nb = l2_norm(b)
    %{dot: d, norm_a: na, norm_b: nb, cosine: d / max(na * nb, 1.0e-12)}
  end

  @spec matmul_from_dots([[number()]], [[number()]]) :: [[float()]]
  def matmul_from_dots(a, b) do
    b_cols = transpose(b)

    Enum.map(a, fn row ->
      Enum.map(b_cols, fn col -> dot(row, col) end)
    end)
  end

  @spec safe_state_summary(map(), String.t()) :: [float()]
  def safe_state_summary(proj, viewer_id) when is_map(proj) and is_binary(viewer_id) do
    players = Map.get(proj, :players, %{})
    opp_id = players |> Map.keys() |> Enum.find(&(&1 != viewer_id))
    me = Map.get(players, viewer_id, %{})
    opp = Map.get(players, opp_id, %{})

    my_life = to_f(Map.get(me, :life, 20))
    opp_life = to_f(Map.get(opp, :life, 20))

    bf = Map.get(proj, :battlefield, []) || []

    {my_creats, opp_creats} =
      Enum.reduce(bf, {0, 0}, fn obj, {mc, oc} ->
        if :creature in (Map.get(obj, :types, []) || []) do
          if Map.get(obj, :controller_id) == viewer_id, do: {mc + 1, oc}, else: {mc, oc + 1}
        else
          {mc, oc}
        end
      end)

    my_hand_n = hand_count(me)
    opp_hand_n = hand_count(opp)
    is_my_turn = if Map.get(proj, :active_player_id) == viewer_id, do: 1.0, else: 0.0

    [
      clamp(my_life / 20.0, -0.5, 2.5),
      clamp(opp_life / 20.0, -0.5, 2.5),
      clamp((my_life - opp_life) / 20.0, -2.0, 2.0),
      clamp(my_creats / 8.0, 0.0, 2.5),
      clamp(opp_creats / 8.0, 0.0, 2.5),
      clamp(my_hand_n / 7.0, 0.0, 2.0),
      clamp(opp_hand_n / 7.0, 0.0, 2.0),
      is_my_turn
    ]
  end

  @spec relative_option_features([[float()]]) :: [[float()]]
  def relative_option_features([]), do: []

  def relative_option_features([first | _] = opt_vecs) do
    n = length(opt_vecs) * 1.0
    d = length(first)

    sums =
      Enum.reduce(opt_vecs, List.duplicate(0.0, d), fn row, acc ->
        Enum.zip_with(acc, row, &(&1 + &2))
      end)

    means = Enum.map(sums, &(&1 / n))

    Enum.map(opt_vecs, fn row ->
      deltas = Enum.zip_with(row, means, &(&1 - &2))
      row ++ deltas
    end)
  end

  @spec split_by_game([map()], pos_integer()) :: %{train: [map()], val: [map()]}
  def split_by_game(examples, val_mod \\ 10) when is_list(examples) and val_mod >= 1 do
    {val, train} =
      Enum.split_with(examples, fn ex ->
        :erlang.phash2(Map.fetch!(ex, :game_id), val_mod) == 0
      end)

    %{train: train, val: val}
  end

  @spec extract_pre_decision_pairs(map(), [map()]) :: [{map(), map()}]
  def extract_pre_decision_pairs(initial_proj, beats) when is_list(beats) do
    {_last_proj, acc} =
      Enum.reduce(beats, {initial_proj, []}, fn beat, {prev_proj, pairs} ->
        dec = Map.get(beat, :decision)

        pairs2 =
          if is_map(dec) and is_map(prev_proj) do
            [{prev_proj, dec} | pairs]
          else
            pairs
          end

        next_proj = Map.get(beat, :projection) || prev_proj
        {next_proj, pairs2}
      end)

    Enum.reverse(acc)
  end

  @spec pack_f32_matrix([[number()]]) :: Nx.Tensor.t()
  def pack_f32_matrix([first | _] = rows) do
    n = length(rows)
    d = length(first)

    bin =
      rows
      |> Enum.map(fn row -> for v <- row, into: <<>>, do: <<v * 1.0::float-native-32>> end)
      |> IO.iodata_to_binary()

    Nx.from_binary(bin, :f32) |> Nx.reshape({n, d})
  end

  defp hand_count(player) do
    case Map.get(player, :hand) do
      list when is_list(list) -> length(list)
      %{count: c} when is_integer(c) -> c
      _ -> 0
    end
  end

  defp to_f(v) when is_integer(v), do: v * 1.0
  defp to_f(v) when is_float(v), do: v
  defp to_f(_), do: 0.0

  defp dot(a, b), do: Enum.zip_with(a, b, fn x, y -> x * y * 1.0 end) |> Enum.sum()

  defp l2_norm(v), do: v |> Enum.reduce(0.0, fn x, acc -> acc + x * x end) |> :math.sqrt()

  defp transpose([]), do: []
  defp transpose(rows), do: rows |> Enum.zip() |> Enum.map(&Tuple.to_list/1)

  defp clamp(v, lo, hi), do: v |> max(lo) |> min(hi)
end

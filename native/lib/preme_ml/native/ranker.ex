defmodule PremeMl.Native.Ranker do
  @moduledoc """
  Small CPU reference policy for the native interface. Sparse softmax
  regression trained on structured choices. The scorer never consumes
  a card name, numeric object ID, presentation order or rendered rule.
  """
  defstruct version: 1, weights: %{}

  def softmax(xs) do
    max = Enum.max(xs)
    e = Enum.map(xs, &:math.exp(&1 - max))
    z = Enum.sum(e)
    Enum.map(e, &(&1 / z))
  end

  def logits(%__MODULE__{version: 1, weights: w}, req), do: scores(w, features(req))

  defp scores(w, rows),
    do: for(row <- rows, do: Enum.sum_by(row, fn {k, x} -> Map.get(w, k, 0.0) * x end))

  def fit(traces, opts \\ []) do
    rows =
      Enum.map(traces, fn %{request: r, answer: a, selected: i, probabilities: p} ->
        true = is_integer(i) and i >= 0 and Enum.fetch!(r.actions, i) === a

        true =
          length(p) == length(r.actions) and Enum.all?(p, &(is_number(&1) and &1 >= 0)) and
            abs(Enum.sum(p) - 1.0) < 1.0e-6

        {features(r), p}
      end)

    if rows == [], do: raise(ArgumentError, "no native examples")
    rate = Keyword.get(opts, :rate, 0.03)
    epochs = Keyword.get(opts, :epochs, 4)
    true = is_integer(epochs) and epochs > 0 and is_number(rate) and rate > 0

    weights =
      Enum.reduce(1..epochs, %{}, fn _, w ->
        Enum.reduce(rows, w, fn {xs, y}, w ->
          probs = softmax(scores(w, xs))

          Enum.reduce(Enum.zip([xs, y, probs]), w, fn {row, t, p}, acc ->
            Enum.reduce(row, acc, fn {k, x}, acc ->
              Map.put(acc, k, Map.get(acc, k, 0.0) + rate * (t - p) * x)
            end)
          end)
        end)
      end)

    %__MODULE__{weights: weights}
  end

  def features(%{state: %{version: 1} = s} = r) do
    me = s.viewer
    mine = s.players[me]
    hand_lands = Enum.count(s.nodes, fn {_, n} -> n.zone == :hand and :land in n.types end)

    common = [
      :bias,
      {:phase, s.phase},
      {:step, s.step},
      {:active, s.active == me},
      {:land_count, min(6, hand_lands)},
      {:low_life, mine.life <= 5},
      {:stack, Enum.any?(s.nodes, fn {_, n} -> n.zone == :stack end)}
    ]

    for action <- r.actions do
      {verb, source, target} = roles(r, action)
      key = {r.kind, verb}
      base = for f <- common, into: %{}, do: {{key, f}, 1.0}

      base
      |> object({key, :source}, s.nodes[source], me)
      |> target_features(target, s)
      |> ability(action, s)
    end
  end

  defp ability(row, {:activate_ability, oid, id}, s) do
    node = s.nodes[oid] || %{}

    case Enum.find(node[:printed] || [], &(&1[:id] == id)) do
      nil ->
        row

      a ->
        row =
          case a[:effect] do
            t when is_tuple(t) and tuple_size(t) > 0 and is_atom(elem(t, 0)) ->
              Map.put(row, {:activate, elem(t, 0)}, 1.0)

            _ ->
              row
          end

        costs = for {:mana, c} <- List.wrap(a[:cost]), is_map(c), do: Preme.ManaCost.mana_value(c)
        Map.put(row, :activation_cost, Enum.sum(costs) / 6)
    end
  end

  defp ability(row, _, _), do: row

  defp roles(%{kind: :priority}, a) when is_tuple(a) do
    variant =
      case a do
        {:cast_spell, _, %{using: mode}} -> mode
        {:special_action, _, kind, _} -> kind
        _ -> nil
      end

    {{elem(a, 0), variant}, elem(a, 1), nil}
  end

  defp roles(%{kind: :declare_blockers, source: id}, [aid]), do: {:block, id, {:object, aid}}
  defp roles(%{kind: :choose_targets, source: id}, [t]), do: {:target, id, t}

  defp roles(%{kind: k, source: id}, p) when k in [:choose_player, :choose_starting_player],
    do: {:choose, id, {:player, p}}

  defp roles(%{source: id}, {:cast, oid}), do: {:cast, id, {:object, oid}}

  defp roles(%{kind: k, source: id}, oid) when is_integer(oid) and k != :choose_x,
    do: {:select, id, {:object, oid}}

  defp roles(%{source: id}, %{top: [oid]}), do: {:top, id, {:object, oid}}
  defp roles(%{source: id}, %{top: []}), do: {:bury, id, nil}
  defp roles(%{source: id}, nil), do: {:hold, id, nil}
  defp roles(%{source: id}, t) when is_tuple(t), do: {:select, id, t}
  defp roles(%{source: id}, a), do: {a, id, nil}

  defp target_features(row, {:object, id}, s), do: object(row, :target, s.nodes[id], s.viewer)
  defp target_features(row, {:player, id}, s), do: Map.put(row, {:player, id == s.viewer}, 1.0)
  defp target_features(row, _, _), do: row
  defp object(row, _, nil, _), do: row

  defp object(row, role, c, me) do
    tags =
      [{:mine, c[:controller_id] == me}, {:zone, c.zone}, {:tapped, c[:tapped?]}] ++
        (c[:types] || []) ++
        Enum.filter(c[:keywords] || [], &is_atom/1) ++
        Enum.map(c.abilities, & &1.kind) ++
        for %{effect: e} <- c.printed,
            is_tuple(e),
            tuple_size(e) > 0,
            is_atom(elem(e, 0)),
            do: {:effect, elem(e, 0)}

    row = Enum.reduce(tags, row, fn t, r -> Map.put(r, {role, t}, 1.0) end)

    Enum.reduce([:power, :toughness, :mana_value, :damage_marked], row, fn k, r ->
      if is_number(c[k]), do: Map.put(r, {role, k}, min(c[k], 12) / 6), else: r
    end)
  end
end

defmodule PremeMl.Native.GraphPolicy do
  @moduledoc """
  One-hop graph convolution with a shared nonlinear card/player encoder,
  pooled state and action-conditioned source and destination gates.
  Pure Elixir SGD on cross-entropy. Use scorer/1 with Native.seat/2.
  """
  alias PremeMl.Native.{Graph, Ranker}
  defstruct version: 1, weights: %{}, width: 16

  def scorer(%__MODULE__{} = model), do: fn req -> logits(model, req) end

  def logits(%__MODULE__{version: 1} = m, req) do
    {scores, _, _} = forward(m, Graph.encode(req))
    scores
  end

  def fit(rows, opts \\ []) do
    width = Keyword.get(opts, :width, 16)
    epochs = Keyword.get(opts, :epochs, 6)
    rate = Keyword.get(opts, :rate, 0.025)
    seed = Keyword.get(opts, :seed, 111)

    unless is_integer(width) and width > 0 and is_integer(epochs) and epochs > 0 and
             is_number(rate) and rate > 0 and rows != [],
           do: raise(ArgumentError, "expected training rows and positive width, rate and epochs")

    data =
      Enum.map(rows, fn %{request: r, answer: a, selected: i, probabilities: p} ->
        unless is_integer(i) and i >= 0 and Enum.fetch!(r.actions, i) === a and
                 length(r.actions) == length(p) and Enum.all?(p, &(is_number(&1) and &1 >= 0)) and
                 abs(Enum.sum(p) - 1) < 1.0e-6,
               do: raise(ArgumentError, "invalid native training example")

        {Graph.encode(r), p}
      end)

    keys =
      for {{nodes, ctx, actions}, _} <- data, reduce: MapSet.new([:readout]) do
        set ->
          set = Enum.reduce(nodes, set, fn {_, f}, acc -> remember(acc, f) end)

          Enum.reduce(actions, remember(set, ctx), fn {f, _, _}, acc ->
            acc |> remember(f) |> MapSet.put(gate(f, :source)) |> MapSet.put(gate(f, :target))
          end)
      end

    {weights, rng} =
      Enum.map_reduce(Enum.sort(keys), :rand.seed_s(:exsss, seed), fn k, rng ->
        scale = if match?({:gate, _, _}, k), do: 0.8, else: 0.22

        {v, rng} =
          Enum.map_reduce(1..width, rng, fn _, rng ->
            {x, rng} = :rand.uniform_s(rng)
            {scale * (2 * x - 1), rng}
          end)

        {{k, v}, rng}
      end)

    m = %__MODULE__{width: width, weights: Map.new(weights)}

    {trained, _} =
      Enum.reduce(1..epochs, {m, rng}, fn ep, {m, rng} ->
        {batch, rng} =
          Enum.map_reduce(data, rng, fn pair, rng ->
            {key, rng} = :rand.uniform_s(rng)
            {{key, pair}, rng}
          end)

        step = rate / :math.sqrt(ep)

        next =
          Enum.reduce(Enum.sort_by(batch, &elem(&1, 0)), m, fn {_, {graph, y}}, acc ->
            train(acc, graph, y, step)
          end)

        {next, rng}
      end)

    trained
  end

  defp remember(set, features),
    do: Enum.reduce(features, set, fn {k, _}, s -> MapSet.put(s, k) end)

  # Look up {:verb, _} explicitly rather than assuming head position,
  # preserving the exact {:gate, role, {:verb, verb}} weight key shape.
  defp gate(features, role) do
    verb_key =
      Enum.find_value(features, fn
        {{:verb, _} = vk, _} -> vk
        _ -> nil
      end) || elem(hd(features), 0)

    {:gate, role, verb_key}
  end

  defp pool(n), do: 0.35 / :math.sqrt(max(1, n))

  defp forward(%{weights: w, width: width}, {nodes, ctx, actions}) do
    zero = List.duplicate(0.0, width)
    hidden = Map.new(nodes, fn {id, f} -> {id, activate(embed(f, w, zero))} end)

    # Canonical value-based reduction order removes object-ID dependence
    # across fresh BEAM instances and ID permutations.
    context =
      Enum.reduce(Enum.sort_by(hidden, &elem(&1, 1)), embed(ctx, w, zero), fn {_, h}, acc ->
        add(acc, h, pool(map_size(nodes)))
      end)

    cache =
      Enum.map(actions, fn {f, src, dst} ->
        z = embed(f, w, context)
        z = gated(z, hidden[src], w[gate(f, :source)])
        z = gated(z, hidden[dst], w[gate(f, :target)])
        activate(z)
      end)

    {Enum.map(cache, &dot(&1, w.readout, 0.0)), hidden, cache}
  end

  # Gradients use only the pre-update weights, including for shared features.
  defp train(%{weights: w, width: width} = m, {nodes, ctx, actions} = graph, y, rate) do
    {scores, hidden, cache} = forward(m, graph)
    zero = List.duplicate(0.0, width)

    {updated, common, local} =
      Enum.zip([actions, cache, y, Ranker.softmax(scores)])
      |> Enum.reduce({w, zero, %{}}, fn {{f, s, t}, h, target, p}, {u, c, l} ->
        delta = rate * (target - p)
        g = back(h, w.readout, delta)
        u = update(u, f, g) |> Map.update!(:readout, &add(&1, h, delta))
        {u, l} = route({u, l}, s, gate(f, :source), g, w, hidden, zero)
        {u, l} = route({u, l}, t, gate(f, :target), g, w, hidden, zero)
        {u, add(c, g, 1.0), l}
      end)

    shared = add(zero, common, pool(map_size(nodes)))

    updated =
      Enum.reduce(Enum.sort(nodes), update(updated, ctx, common), fn {id, f}, u ->
        g = back(hidden[id], add(shared, Map.get(local, id, zero), 1.0), 1.0)
        update(u, f, g)
      end)

    %{m | weights: updated}
  end

  defp route({u, l}, id, k, g, w, h, zero) when is_map_key(h, id) do
    {Map.put(u, k, gated(u[k], g, h[id])), Map.put(l, id, gated(Map.get(l, id, zero), g, w[k]))}
  end

  defp route(pair, _, _, _, _, _, _), do: pair

  defp embed(f, w, z),
    do: Enum.reduce(f, z, fn {k, x}, a -> if Map.has_key?(w, k), do: add(a, w[k], x), else: a end)

  defp update(w, f, g), do: Enum.reduce(f, w, fn {k, x}, a -> Map.put(a, k, add(a[k], g, x)) end)
  defp activate(z), do: Enum.map(z, &:math.tanh/1)
  defp dot([], [], v), do: v
  defp dot([a | as], [b | bs], v), do: dot(as, bs, v + a * b)
  defp add([], [], _), do: []
  defp add([a | as], [b | bs], x), do: [a + b * x | add(as, bs, x)]
  defp gated(z, nil, _), do: z
  defp gated(z, _, nil), do: z
  defp gated([], [], []), do: []
  defp gated([a | as], [b | bs], [c | cs]), do: [a + b * c | gated(as, bs, cs)]
  defp back([], [], _), do: []
  defp back([a | as], [b | bs], d), do: [(1 - a * a) * b * d | back(as, bs, d)]
end

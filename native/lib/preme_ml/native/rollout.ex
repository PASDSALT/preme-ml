defmodule PremeMl.Native.Rollout do
  @moduledoc """
  Offline policy targets from paired terminal continuations. Replay a
  verified native recording with its original decks and store. Only
  player requests and aggregate outcomes leave the simulator.
  """
  alias PremeMl.Native
  alias PremeMl.Native.{Playout, Ranker, State, World}
  alias Preme.{Engine, Projection, CardStore}

  @doc """
  Sample up to :positions decisions (default six, or :all) and simulate every alternative in
  each of :worlds common worlds. Returns rows in original order and
  diagnostics keyed by zero-based row index. :seed is a separate world
  sampling seed. Pass :indices to restrict sampling to selected row indices.
  Pass :policies to override the continuation policy (default `:heuristic`).
  A tie or any incomplete branch preserves the old row.
  """
  def label(store, decks, %{game: game, rows: rows, steps: steps}, opts \\ []) do
    worlds = Keyword.get(opts, :worlds, 3)

    positions =
      case Keyword.get(opts, :positions, 6) do
        :all -> max(1, length(rows))
        n -> n
      end

    indices = if Keyword.has_key?(opts, :indices), do: MapSet.new(opts[:indices])
    budget = Keyword.get(opts, :max_steps, 800)
    temp = Keyword.get(opts, :temperature, 0.25)
    seed = Keyword.get(opts, :seed, 913)
    policies = Keyword.get(opts, :policies, :heuristic)

    true =
      Enum.all?([worlds, positions, budget], &(is_integer(&1) and &1 > 0)) and is_number(temp) and
        temp > 0

    true = length(rows) == length(steps)
    order = Keyword.get_lazy(opts, :turn_order, fn -> Enum.sort(Map.keys(decks)) end)

    spec = %{
      turn_order: order,
      decks: decks,
      seed: game.seed,
      player_names: Map.new(order, &{&1, String.upcase(Atom.to_string(&1))}),
      predefined_tokens: CardStore.predefined_tokens(store)
    }

    initial =
      case Engine.new_game(spec) do
        {:awaiting_input, _, _, state, _} -> state
        {:ok, state, _} -> state
      end

    selected = select(rows, steps, positions, seed, indices)

    {final, results} =
      game.action_log
      |> Enum.with_index()
      |> Enum.reduce({initial, %{}}, fn {{pid, action}, i}, {gs, results} ->
        results =
          case selected[i] do
            nil ->
              results

            {row, index} ->
              req = row.request
              true = pid == req.state.viewer
              expected_state = State.strip_derived_sickness(%{req.state | events: []})
              true = projection(gs, pid, store) == expected_state
              actions = Enum.map(req.actions, &candidate(action, req, &1))

              if req.kind in [:priority, :declare_attackers, :declare_blockers] or
                   (req.kind == :choose_targets and is_list(row.answer)) do
                ^action = Enum.fetch!(actions, row.selected)
              end

              samples =
                for w <- 1..worlds do
                  world = World.sample(gs, pid, {seed, i, w})
                  true = projection(world, pid, store) == expected_state

                  for a <- actions,
                      do: Playout.points(world, pid, a, store, budget, policies: policies)
                end

              Map.put(results, index, summarize(samples, temp))
          end

        {:ok, next, _events} = Playout.replay_step(gs, pid, action, store)
        {next, results}
      end)

    true =
      final.status == :finished and final.outcome == game.outcome and
        map_size(selected) == map_size(results)

    labeled =
      Enum.with_index(rows, fn row, i ->
        case results[i] do
          %{status: :changed, probabilities: p} ->
            top = Enum.max(p)
            k = Enum.find_index(p, &(&1 == top))
            %{row | selected: k, answer: Enum.fetch!(row.request.actions, k), probabilities: p}

          _ ->
            row
        end
      end)

    {labeled, results}
  end

  defp projection(g, p, store) do
    State.build(Projection.for_player(g, p), [], store)
    |> State.strip_derived_sickness()
  end

  # At most one participant per joint plan. Hold the other assignments
  # fixed and let PREME validate the resulting complete action.
  defp select(rows, steps, n, seed, indices) do
    Enum.zip(steps, rows)
    |> Enum.with_index()
    |> Enum.filter(fn {{_, row}, i} ->
      (is_nil(indices) or MapSet.member?(indices, i)) and
        row.request.kind in [:priority, :choose_targets, :declare_attackers, :declare_blockers] and
        row.request.state.turn >= 3 and
        not (row.request.kind == :choose_targets and not is_list(row.answer))
    end)
    |> Enum.sort_by(fn {_, i} -> :erlang.phash2({seed, i}) end)
    |> Enum.uniq_by(fn {{step, _}, _} -> step end)
    |> Enum.group_by(fn {{_, row}, _} -> row.request.kind end)
    |> Enum.flat_map(fn {_, xs} -> Enum.with_index(xs) end)
    |> Enum.sort_by(fn {{{_, _}, i}, rank} -> {rank, :erlang.phash2({seed, i})} end)
    |> Enum.take(n)
    |> Map.new(fn {{{step, row}, i}, _} -> {step, {row, i}} end)
  end

  defp candidate(_, %{kind: :priority}, a), do: a
  defp candidate({:respond, id, _}, %{kind: :choose_targets}, a), do: {:respond, id, a}

  defp candidate({:respond, id, plan}, %{kind: :declare_blockers, source: src, state: state}, a) do
    next_plan = if(is_nil(a), do: Map.delete(plan, src), else: Map.put(plan, src, a))
    {:respond, id, Native.sanitize_menace(next_plan, state)}
  end

  defp candidate({:respond, id, plan}, %{source: src}, a) do
    {:respond, id, if(is_nil(a), do: Map.delete(plan, src), else: Map.put(plan, src, a))}
  end

  @doc false
  def summarize(samples, temp) do
    outcomes = List.flatten(samples)
    errors = for {:error, reason} <- outcomes, do: reason
    count = length(outcomes)

    if errors != [] do
      %{status: :incomplete, branches: count, errors: Enum.frequencies(errors)}
    else
      means =
        Enum.zip_with(samples, fn column -> Enum.sum_by(column, &elem(&1, 1)) / length(column) end)

      probs = Ranker.softmax(Enum.map(means, &(&1 / temp)))

      %{
        status: if(Enum.min(means) == Enum.max(means), do: :tie, else: :changed),
        points: means,
        probabilities: probs,
        branches: count
      }
    end
  end
end

defmodule PremeMl.Native.GraphPolicyTest do
  use ExUnit.Case, async: true
  alias PremeMl.Native.{GraphPolicy, Ranker}

  defp example(offset \\ 0) do
    card = fn n ->
      %{
        zone: :battlefield,
        types: [:creature],
        controller_id: :b,
        owner_id: :b,
        power: n,
        abilities: [],
        printed: [],
        keywords: []
      }
    end

    [a, b, c] = Enum.map(1..3, &(&1 + offset))
    p = %{life: 20, hand_size: 3, library_size: 40, mana_pool: %{}}

    state = %{
      version: 1,
      viewer: :a,
      players: %{a: p, b: p},
      active: :a,
      phase: :combat,
      turn: 7,
      step: :declare_blockers,
      events: [],
      nodes: %{a => card.(1), b => card.(1), c => card.(5)},
      edges: [{c, :blocks, {:object, b}}]
    }

    req = %{
      state: state,
      source: c,
      kind: :choose_targets,
      assigned: %{},
      actions: [[{:object, a}], [{:object, b}]]
    }

    %{request: req, selected: 1, answer: [{:object, b}], probabilities: [0.0, 1.0]}
  end

  test "learns a target only distinguishable via an incoming relation" do
    row = example()
    model = GraphPolicy.fit(List.duplicate(row, 12))
    score = GraphPolicy.scorer(model)
    [l, h] = score.(row.request)
    assert h > l
    assert [^h, ^l] = score.(%{row.request | actions: Enum.reverse(row.request.actions)})
    [x, y] = score.(example(999).request)
    assert_in_delta x, l, 1.0e-10
    assert_in_delta y, h, 1.0e-10
    [x, y] = score.(put_in(row.request.state.edges, []).request)
    assert x == y
    assert length(score.(%{row.request | actions: List.duplicate(row.answer, 40)})) == 40
    assert model == :erlang.binary_to_term(:erlang.term_to_binary(model), [:safe])
  end

  test "one SGD update matches finite differences through pooling, messages and gates" do
    row = example()
    # One step is affine in the learning rate. Recover the shared initial
    # weights without exposing a second training API just for tests.
    first = GraphPolicy.fit([row], epochs: 1, width: 3, rate: 0.1)
    second = GraphPolicy.fit([row], epochs: 1, width: 3, rate: 0.2)

    initial =
      Map.new(first.weights, fn {k, w} ->
        {k, Enum.zip_with(w, second.weights[k], &(2 * &1 - &2))}
      end)

    for key <- [
          :readout,
          {:gate, :target, {:verb, :target}},
          {:gate, :source, {:verb, :target}},
          {{:in, :blocks}, :power},
          :power,
          {:phase, :combat}
        ] do
      loss = fn delta ->
        params = Map.update!(initial, key, &List.update_at(&1, 0, fn x -> x + delta end))
        p = GraphPolicy.logits(%{first | weights: params}, row.request) |> Ranker.softmax()
        -:math.log(Enum.at(p, 1))
      end

      grad = (loss.(1.0e-5) - loss.(-1.0e-5)) / 2.0e-5
      assert_in_delta grad, (hd(initial[key]) - hd(first.weights[key])) / 0.1, 1.0e-8
    end
  end

  test "invalid demonstrations are rejected" do
    row = example()
    assert_raise ArgumentError, fn -> GraphPolicy.fit([%{row | selected: 0}]) end
    assert_raise ArgumentError, fn -> GraphPolicy.fit([%{row | probabilities: [0.2, 0.2]}]) end
  end
end

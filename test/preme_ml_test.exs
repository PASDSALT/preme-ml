defmodule PremeMlTest do
  use ExUnit.Case, async: true

  test "Nx + EXLA + Scholar + Axon end-to-end smoke test" do
    x = Nx.tensor([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0]])
    y = Nx.tensor([0, 1, 0, 1])

    # Scholar LogisticRegression on EXLA
    model = Scholar.Linear.LogisticRegression.fit(x, y, num_classes: 2, max_iterations: 20)
    preds = Scholar.Linear.LogisticRegression.predict_probability(model, x)
    assert Nx.shape(preds) == {4, 2}

    # Axon MLP forward pass on EXLA
    net =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(8, activation: :silu)
      |> Axon.dense(1, activation: :sigmoid)

    {init_fn, pred_fn} = Axon.build(net)
    params = init_fn.(x, Axon.ModelState.empty())
    out = pred_fn.(params, x)
    assert Nx.shape(out) == {4, 1}
  end
end

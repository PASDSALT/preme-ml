defmodule PremeMl.Learn.Lesson02Test do
  use ExUnit.Case, async: true

  alias PremeMl.Learn.Lesson02

  test "numerical_derivative matches Nx.Defn.grad and gradient_descent_1d finds the bowl minimum" do
    f_elixir = fn x -> x * x * x - 2.0 * x + 1.0 end

    grad_nx =
      Nx.Defn.grad(fn x -> Nx.add(Nx.subtract(Nx.pow(x, 3), Nx.multiply(2.0, x)), 1.0) end)

    for x <- [-2.0, 0.5, 3.0] do
      num_d = Lesson02.numerical_derivative(f_elixir, x)
      exact_d = grad_nx.(Nx.tensor(x, type: :f32)) |> Nx.to_number()
      assert_in_delta num_d, exact_d, 1.0e-3
    end

    bowl = fn w -> (w - 3.0) * (w - 3.0) end
    assert_in_delta Lesson02.gradient_descent_1d(bowl, -5.0, 0.1, 50), 3.0, 1.0e-3
  end

  test "bce_with_logits is numerically stable on extreme logits" do
    logits = Nx.tensor([0.0, 100.0, -100.0, 2.0], type: :f32)
    targets = Nx.tensor([1.0, 1.0, 0.0, 0.0], type: :f32)
    loss = Lesson02.bce_with_logits(logits, targets) |> Nx.to_number()

    # Expected: mean([ln(2), 0, 0, 2 + ln(1 + e^-2)]) = (0.693147 + 2.126928) / 4 = 0.705019
    assert_in_delta loss, 0.705019, 1.0e-4
  end

  test "masked_soft_ce ignores padded slots completely and weights decisions" do
    logits = Nx.tensor([[2.0, 0.0, 999.0], [0.0, 0.0, 999.0]], type: :f32)
    mask = Nx.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], type: :f32)
    targets = Nx.tensor([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]], type: :f32)
    weights = Nx.tensor([3.0, 1.0], type: :f32)

    # Decision 0: log_softmax([2, 0])[0] = -log(1 + e^-2) = -0.126928 -> ce = 0.126928
    # Decision 1: uniform -> ce = ln(2) = 0.693147
    # Weighted mean: (3 * 0.126928 + 1 * 0.693147) / 4 = 0.268483
    loss = Lesson02.masked_soft_ce(logits, mask, targets, weights) |> Nx.to_number()
    assert_in_delta loss, 0.268483, 1.0e-4
  end

  test "set_context_concat masks negative activations properly (padding never wins max!)" do
    # Two valid options with NEGATIVE values [-2.0, -4.0], plus a padded 0.0 slot!
    h = Nx.tensor([[[-2.0, -1.0], [-4.0, -3.0], [0.0, 0.0]]], type: :f32)
    mask = Nx.tensor([[1.0, 1.0, 0.0]], type: :f32)

    out = Lesson02.set_context_concat(h, mask)
    assert Nx.shape(out) == {1, 3, 6}

    # Mean of valid options is [-3.0, -2.0]; Max of valid options MUST be [-2.0, -1.0], NOT [0.0, 0.0]!
    slot0 = Nx.to_flat_list(out[[0, 0, ..]])
    expected_slot0 = [-2.0, -1.0, 1.0, 1.0, -2.0, -1.0]

    for {a, e} <- Enum.zip(slot0, expected_slot0) do
      assert_in_delta a, e, 1.0e-5
    end
  end

  test "build_tiny_res_value and train_one_step reduce loss on a synthetic batch" do
    model = Lesson02.build_tiny_res_value(6)
    {init_fn, pred_fn} = Axon.build(model)

    xb =
      Nx.tensor(
        [
          [1.0, 1.0, 0.5, 0.0, 0.0, 1.0],
          [1.0, 0.8, 0.6, -0.2, 0.1, 1.0],
          [-1.0, -1.0, -0.5, 0.0, 0.0, -1.0],
          [-0.8, -1.0, -0.6, 0.2, -0.1, -1.0]
        ],
        type: :f32
      )

    yb = Nx.tensor([[1.0], [1.0], [0.0], [0.0]], type: :f32)

    params = init_fn.(xb, Axon.ModelState.empty())
    assert Nx.shape(pred_fn.(params, xb)) == {4, 1}

    {opt_init, opt_update} = Polaris.Optimizers.adamw(learning_rate: 1.0e-2, decay: 1.0e-3)
    opt_state = opt_init.(params)

    {params, opt_state, loss0} =
      Lesson02.train_one_step(pred_fn, params, opt_state, opt_update, {xb, yb})

    {_params, _opt_state, loss_last} =
      Enum.reduce(1..8, {params, opt_state, loss0}, fn _, {p, o, _l} ->
        Lesson02.train_one_step(pred_fn, p, o, opt_update, {xb, yb})
      end)

    assert Nx.to_number(loss_last) < Nx.to_number(loss0)
  end
end

defmodule PremeMl.Learn.Lesson01Test do
  use ExUnit.Case, async: true

  alias PremeMl.Learn.Lesson01

  test "fit_scaler and transform_scaler standardize columns and guard constant features" do
    x = Nx.tensor([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]], type: :f32)
    scaler = Lesson01.fit_scaler(x)

    assert_in_delta Enum.at(scaler.mean, 0), 3.0, 1.0e-5
    assert_in_delta Enum.at(scaler.mean, 1), 5.0, 1.0e-5
    assert_in_delta Enum.at(scaler.std, 1), 1.0, 1.0e-5

    xs = Lesson01.transform_scaler(x, scaler)
    assert Nx.shape(xs) == {3, 2}
    # Standardized training column 0 has mean ~0, constant column 1 becomes all 0.0 (no NaN!)
    assert_in_delta Nx.to_number(Nx.mean(xs[[.., 0]])), 0.0, 1.0e-5
    assert Enum.all?(Nx.to_flat_list(xs[[.., 1]]), &(abs(&1) < 1.0e-5))
  end

  test "prob_to_logit, sigmoid, log_product, and binary_metrics handle extreme values cleanly" do
    assert_in_delta Lesson01.prob_to_logit(0.5), 0.0, 1.0e-6
    assert_in_delta Lesson01.sigmoid(0.0), 0.5, 1.0e-6
    assert Lesson01.sigmoid(100.0) > 0.99999
    assert Lesson01.sigmoid(-100.0) < 0.00001

    for p <- [0.05, 0.25, 0.75, 0.95] do
      assert_in_delta Lesson01.sigmoid(Lesson01.prob_to_logit(p)), p, 1.0e-6
    end

    # 500 copies of 0.1 would underflow float64 with naive multiply, but stays exact in log space!
    assert_in_delta Lesson01.log_product(List.duplicate(0.1, 500)), 500.0 * :math.log(0.1), 1.0e-4

    good = Lesson01.binary_metrics([{0.7, 1.0}, {0.7, 1.0}, {0.7, 0.0}])
    overconfident = Lesson01.binary_metrics([{0.99, 1.0}, {0.99, 1.0}, {0.99, 0.0}])

    assert_in_delta good.acc, overconfident.acc, 1.0e-6
    assert good.brier < overconfident.brier
    assert good.logloss < overconfident.logloss
    assert good.n == 3
  end

  test "solve_weighted_ridge recovers true linear weights and handles collinearity" do
    # True relationship: y = 2.0 * x1 - 3.0 * x2 + 1.5
    rows = for i <- -10..10, j <- [-2, -1, 1, 2], do: [i * 0.5, j * 1.0]
    x = Nx.tensor(rows, type: :f32)
    y = Nx.tensor(Enum.map(rows, fn [a, b] -> 2.0 * a - 3.0 * b + 1.5 end), type: :f32)
    sw = Nx.broadcast(1.0, {length(rows)}) |> Nx.as_type(:f32)

    {w, b} = Lesson01.solve_weighted_ridge(x, y, sw, 1.0e-3)
    assert_in_delta Enum.at(w, 0), 2.0, 1.0e-2
    assert_in_delta Enum.at(w, 1), -3.0, 1.0e-2
    assert_in_delta b, 1.5, 1.0e-2

    # Collinear columns MUST NOT crash when alpha > 0
    x_col = Nx.tensor([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]], type: :f32)
    y_col = Nx.tensor([1.0, 2.0, 3.0], type: :f32)
    sw_col = Nx.tensor([1.0, 1.0, 1.0], type: :f32)
    {w_col, _b_col} = Lesson01.solve_weighted_ridge(x_col, y_col, sw_col, 1.0)
    assert length(w_col) == 2
    assert Enum.all?(w_col, &is_float/1)
  end

  test "centered_log_odds, softmax temperature scaling, and kl_divergence work accurately" do
    targets = Lesson01.centered_log_odds([0.7, 0.2, 0.1], 0.01)
    assert_in_delta Enum.sum(targets), 0.0, 1.0e-6
    assert Enum.at(targets, 0) > Enum.at(targets, 1)
    assert Enum.at(targets, 1) > Enum.at(targets, 2)

    # Overflow-safe softmax on huge logits
    ps = Lesson01.softmax([1000.0, 1001.0, 999.0], 1.0)
    assert_in_delta Enum.sum(ps), 1.0, 1.0e-6
    assert Enum.at(ps, 1) > Enum.at(ps, 0) and Enum.at(ps, 0) > Enum.at(ps, 2)

    # Lower temperature sharpens distribution
    sharp = Lesson01.softmax([2.0, 1.0], 0.5)
    soft = Lesson01.softmax([2.0, 1.0], 2.0)
    assert hd(sharp) > hd(soft)

    # KL divergence is 0 for identical distributions and satisfies CE = H + KL
    assert_in_delta Lesson01.kl_divergence([0.7, 0.3], [0.7, 0.3]), 0.0, 1.0e-6
    assert Lesson01.kl_divergence([0.7, 0.3], [0.5, 0.5]) > 0.08

    m_same = Lesson01.info_metrics([0.5, 0.5], [0.5, 0.5])
    assert_in_delta m_same.entropy, :math.log(2.0), 1.0e-6
    assert_in_delta m_same.kl, 0.0, 1.0e-6

    m_diff = Lesson01.info_metrics([0.5, 0.5], [0.9, 0.1])
    assert_in_delta m_diff.cross_entropy, m_diff.entropy + m_diff.kl, 1.0e-6
    assert_in_delta m_diff.kl, Lesson01.kl_divergence([0.5, 0.5], [0.9, 0.1]), 1.0e-6
  end
end

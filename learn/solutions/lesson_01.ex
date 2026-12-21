defmodule PremeMl.Learn.Lesson01 do
  @moduledoc """
  Reference solution for Lesson 01 — Classical Linear Models (`ScholarBot`).
  """

  @spec fit_scaler(Nx.Tensor.t()) :: %{mean: [float()], std: [float()]}
  def fit_scaler(x_tr) do
    x_f = Nx.as_type(x_tr, :f32)
    mean = Nx.mean(x_f, axes: [0])
    std = Nx.standard_deviation(x_f, axes: [0])

    %{
      mean: Nx.to_flat_list(mean),
      std: Nx.to_flat_list(std) |> Enum.map(&safe_std/1)
    }
  end

  @spec transform_scaler(Nx.Tensor.t(), %{mean: [float()], std: [float()]}) :: Nx.Tensor.t()
  def transform_scaler(x, %{mean: mean, std: std}) do
    m = Nx.tensor(mean, type: :f32)
    s = Nx.tensor(std, type: :f32)
    Nx.divide(Nx.subtract(Nx.as_type(x, :f32), m), s)
  end

  @spec prob_to_logit(number()) :: float()
  def prob_to_logit(p) do
    pc = (p * 1.0) |> max(1.0e-7) |> min(1.0 - 1.0e-7)
    :math.log(pc / (1.0 - pc))
  end

  @spec sigmoid(number()) :: float()
  def sigmoid(z) do
    zc = (z * 1.0) |> max(-25.0) |> min(25.0)
    1.0 / (1.0 + :math.exp(-zc))
  end

  @spec log_product([number()]) :: float()
  def log_product(probs) do
    Enum.reduce(probs, 0.0, fn p, acc -> acc + :math.log(max(p * 1.0, 1.0e-300)) end)
  end

  @spec binary_metrics([{float(), float()}]) :: map()
  def binary_metrics([]), do: %{acc: 0.0, brier: 0.0, logloss: 0.0, n: 0}

  def binary_metrics(pairs) do
    n = length(pairs)

    {acc_s, brier_s, ll_s} =
      Enum.reduce(pairs, {0, 0.0, 0.0}, fn {p, y}, {a, b, l} ->
        pc = (p * 1.0) |> max(1.0e-6) |> min(1.0 - 1.0e-6)
        hit = if (pc >= 0.5 and y >= 0.5) or (pc < 0.5 and y < 0.5), do: 1, else: 0
        ll = -(y * :math.log(pc) + (1.0 - y) * :math.log(1.0 - pc))
        {a + hit, b + (pc - y) * (pc - y), l + ll}
      end)

    %{acc: acc_s / n, brier: brier_s / n, logloss: ll_s / n, n: n}
  end

  @spec solve_weighted_ridge(Nx.Tensor.t(), Nx.Tensor.t(), Nx.Tensor.t(), number()) ::
          {[float()], float()}
  def solve_weighted_ridge(x, y, sw, alpha) do
    x = Nx.as_type(x, :f32)
    y = Nx.as_type(y, :f32)
    sw = Nx.as_type(sw, :f32)
    d = elem(Nx.shape(x), 1)

    y_mean = Nx.divide(Nx.sum(Nx.multiply(sw, y)), Nx.sum(sw))
    y_c = Nx.subtract(y, y_mean)
    xw = Nx.multiply(x, Nx.new_axis(sw, 1))
    xtx = Nx.dot(Nx.transpose(x), xw)
    reg = Nx.multiply(Nx.eye(d, type: :f32), alpha * 1.0)
    xty = Nx.dot(Nx.transpose(xw), y_c)
    w_t = Nx.LinAlg.solve(Nx.add(xtx, reg), xty)

    {Nx.to_flat_list(w_t), Nx.to_number(y_mean)}
  end

  @spec centered_log_odds([float()], float()) :: [float()]
  def centered_log_odds(probs, eps \\ 0.01) do
    log_ps = Enum.map(probs, &:math.log(&1 + eps))
    mean_lp = Enum.sum(log_ps) / length(log_ps)
    Enum.map(log_ps, &(&1 - mean_lp))
  end

  @spec softmax([number()], number()) :: [float()]
  def softmax(logits, temp \\ 1.0) do
    scaled = Enum.map(logits, &(&1 / temp))
    m = Enum.max(scaled)
    exps = Enum.map(scaled, &:math.exp(max(&1 - m, -30.0)))
    s = Enum.sum(exps)
    Enum.map(exps, &(&1 / s))
  end

  @spec info_metrics([float()], [float()]) :: map()
  def info_metrics(p, q) do
    {ent, ce} =
      Enum.zip(p, q)
      |> Enum.reduce({0.0, 0.0}, fn {pi, qi}, {e_acc, c_acc} ->
        if pi > 1.0e-12 do
          {e_acc - pi * :math.log(pi), c_acc - pi * :math.log(max(qi, 1.0e-12))}
        else
          {e_acc, c_acc}
        end
      end)

    %{entropy: ent, cross_entropy: ce, kl: max(ce - ent, 0.0)}
  end

  @spec kl_divergence([float()], [float()]) :: float()
  def kl_divergence(target_probs, pred_probs) do
    Enum.zip(target_probs, pred_probs)
    |> Enum.reduce(0.0, fn {tp, pp}, acc ->
      if tp > 1.0e-7, do: acc + tp * :math.log(tp / max(pp, 1.0e-7)), else: acc
    end)
  end

  defp safe_std(s) when is_number(s) and abs(s) > 1.0e-6, do: s * 1.0
  defp safe_std(_), do: 1.0
end

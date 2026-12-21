defmodule PremeMl.Learn.Lesson01 do
  @moduledoc """
  Lesson 01 Exercises — Classical Linear Models (`ScholarBot`).

  Run the checker with:

      mix preme_ml.learn --lesson 1
  """

  @doc """
  Fits column-wise mean and standard deviation on `{N, D}` tensor `x_tr`.
  Any column with `std <= 1.0e-6` must have its `std` replaced by `1.0` so
  constant features never produce `NaN`.

  Returns `%{mean: [float()], std: [float()]}`.
  """
  @spec fit_scaler(Nx.Tensor.t()) :: %{mean: [float()], std: [float()]}
  def fit_scaler(_x_tr) do
    raise "TODO: implement Lesson01.fit_scaler/1"
  end

  @doc """
  Standardizes `{N, D}` tensor `x` using a fitted `%{mean: ..., std: ...}` scaler:
  `(x - mean) / std`.
  """
  @spec transform_scaler(Nx.Tensor.t(), %{mean: [float()], std: [float()]}) :: Nx.Tensor.t()
  def transform_scaler(_x, _scaler) do
    raise "TODO: implement Lesson01.transform_scaler/2"
  end

  @doc """
  Converts a probability `p` in `(0, 1)` to its log-odds (logit):
  `ln(p / (1 - p))`, clamping `p` safely to `[1.0e-7, 1.0 - 1.0e-7]`.
  """
  @spec prob_to_logit(number()) :: float()
  def prob_to_logit(_p) do
    raise "TODO: implement Lesson01.prob_to_logit/1"
  end

  @doc """
  Numerically stable scalar sigmoid `1 / (1 + exp(-z))` (clamp `z` to `[-25.0, 25.0]`),
  exact inverse of `prob_to_logit/1`.
  """
  @spec sigmoid(number()) :: float()
  def sigmoid(_z) do
    raise "TODO: implement Lesson01.sigmoid/1"
  end

  @doc """
  Computes `ln(p_1 * p_2 * ... * p_n)` safely in log space via `sum(ln(p_i))`
  so multiplying hundreds of small probabilities never underflows `float64` to `0.0`.
  """
  @spec log_product([number()]) :: float()
  def log_product(_probs) do
    raise "TODO: implement Lesson01.log_product/1"
  end

  @doc """
  Computes `%{acc: float(), brier: float(), logloss: float(), n: non_neg_integer()}`
  over a list of `{pred_prob, target_y}` pairs (clamping `p` to `[1.0e-6, 1.0 - 1.0e-6]`
  for numerical safety).
  """
  @spec binary_metrics([{float(), float()}]) :: map()
  def binary_metrics(_pairs) do
    raise "TODO: implement Lesson01.binary_metrics/1"
  end

  @doc """
  Solves the primal `D x D` weighted Ridge Regression normal equations in `Nx`:

      (X^T W X + alpha * I) w = X^T W (y - y_mean)

  where `x` has shape `{N, D}` (`:f32`), `y` has shape `{N}` (`:f32`), `sw`
  (sample weights) has shape `{N}` (`:f32`), `y_mean = sum(sw * y) / sum(sw)`,
  and `alpha >= 0.0`.

  Returns `{w_list, intercept_float}` where `w_list` has length `D` and
  `intercept_float = y_mean`.
  """
  @spec solve_weighted_ridge(Nx.Tensor.t(), Nx.Tensor.t(), Nx.Tensor.t(), number()) ::
          {[float()], float()}
  def solve_weighted_ridge(_x, _y, _sw, _alpha) do
    raise "TODO: implement Lesson01.solve_weighted_ridge/4"
  end

  @doc """
  Converts teacher probability list `probs` into centered log-odds targets:
  `log(p_i + eps) - mean_j(log(p_j + eps))` (default `eps = 0.01`).
  """
  @spec centered_log_odds([float()], float()) :: [float()]
  def centered_log_odds(_probs, _eps \\ 0.01) do
    raise "TODO: implement Lesson01.centered_log_odds/2"
  end

  @doc """
  Overflow-safe temperature-scaled softmax over `logits`:
  `exp((z_i / temp) - max_j(z_j / temp))`, normalized to sum to `1.0`.
  """
  @spec softmax([number()], number()) :: [float()]
  def softmax(_logits, _temp \\ 1.0) do
    raise "TODO: implement Lesson01.softmax/2"
  end

  @doc """
  Computes Shannon Entropy `H(P)`, Cross-Entropy `H(P, Q)`, and KL Divergence
  `D_KL(P || Q) = H(P, Q) - H(P)` in nats for discrete distributions `p` and `q`:

    * `entropy = -sum_{p_i > 1e-12} p_i * ln(p_i)`
    * `cross_entropy = -sum_{p_i > 1e-12} p_i * ln(max(q_i, 1e-12))`
    * `kl = max(cross_entropy - entropy, 0.0)`

  Returns `%{entropy: float(), cross_entropy: float(), kl: float()}`.
  """
  @spec info_metrics([float()], [float()]) :: map()
  def info_metrics(_p, _q) do
    raise "TODO: implement Lesson01.info_metrics/2"
  end

  @doc """
  Computes KL divergence `D_KL(target_probs || pred_probs)`:
  `sum_{p_i > 1e-7} p_i * log(p_i / max(q_i, 1e-7))`.
  """
  @spec kl_divergence([float()], [float()]) :: float()
  def kl_divergence(_target_probs, _pred_probs) do
    raise "TODO: implement Lesson01.kl_divergence/2"
  end
end

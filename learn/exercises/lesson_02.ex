defmodule PremeMl.Learn.Lesson02 do
  @moduledoc """
  Lesson 02 Exercises — Deep Neural Networks, Residual Blocks, Masking & Set-Context (`AxonBot`).

  Run the checker with:

      mix preme_ml.learn --lesson 2

  Tip: Feel free to switch any `Nx` stub from `def` to `defn` (and `import Nx.Defn`)
  as you implement it!
  """

  @doc """
  Estimates the derivative `f'(x)` of any 1D scalar function `f.(float) -> float`
  using central finite differences:

      (f.(x + h) - f.(x - h)) / (2.0 * h)

  Default `h = 1.0e-4`.
  """
  @spec numerical_derivative((float() -> float()), number(), float()) :: float()
  def numerical_derivative(_f, _x, _h \\ 1.0e-4) do
    raise "TODO: implement Lesson02.numerical_derivative/3"
  end

  @doc """
  Runs `steps` iterations of 1D gradient descent minimizing `f` starting from `x0`:

      x_{t+1} = x_t - lr * numerical_derivative(f, x_t)

  Returns the final `x` float.
  """
  @spec gradient_descent_1d((float() -> float()), number(), number(), non_neg_integer()) ::
          float()
  def gradient_descent_1d(_f, _x0, _lr, _steps) do
    raise "TODO: implement Lesson02.gradient_descent_1d/4"
  end

  @doc """
  Numerically stable Binary Cross-Entropy with logits:

      mean(max(z, 0) - z * y + log(1 + exp(-|z|)))

  Must handle extreme logits (e.g., `+100.0` and `-100.0`) without `NaN` or `Inf`.
  Returns a scalar `:f32` `Nx.Tensor`.
  """
  @spec bce_with_logits(Nx.Tensor.t(), Nx.Tensor.t()) :: Nx.Tensor.t()
  def bce_with_logits(_logits, _targets) do
    raise "TODO: implement Lesson02.bce_with_logits/2 (hint: use defn)"
  end

  @doc """
  Weighted masked soft cross-entropy over `{B, K}` `logits`, `{B, K}` binary
  `mask` (`1.0` valid, `0.0` padded), `{B, K}` `target_probs`, and `{B}` `weights`:

    1. Mask invalid slots in `logits` with `-1.0e9`
    2. Compute overflow-safe `log_softmax` over valid slots along axis `-1`
    3. Compute `ce_per_dec = -sum(mask * target_probs * log_probs, axis: -1)`
    4. Return `sum(ce_per_dec * weights) / max(sum(weights), 1.0)`
  """
  @spec masked_soft_ce(Nx.Tensor.t(), Nx.Tensor.t(), Nx.Tensor.t(), Nx.Tensor.t()) ::
          Nx.Tensor.t()
  def masked_soft_ce(_logits, _mask, _target_probs, _weights) do
    raise "TODO: implement Lesson02.masked_soft_ce/4 (hint: use defn)"
  end

  @doc """
  Set-Context cross-option pooling (`{B, K, D}` + `{B, K}` mask -> `{B, K, 3 * D}`):

    * `mean_h`: masked mean of `h` across axis `1` (denominator clamped by `max(..., 1.0)`)
    * `max_h`: masked max of `h` across axis `1` (masking invalid slots to `-1.0e9`!)
    * Return `Nx.concatenate([h, h - mean_h, max_h], axis: -1)`
  """
  @spec set_context_concat(Nx.Tensor.t(), Nx.Tensor.t()) :: Nx.Tensor.t()
  def set_context_concat(_h, _mask) do
    raise "TODO: implement Lesson02.set_context_concat/2 (hint: use defn)"
  end

  @doc """
  Builds a small Residual Value MLP in `Axon`:

      Axon.input("x", shape: {nil, in_dim})
      -> dense(32) -> layer_norm -> activation(:silu)    [= h0]
      -> dense(32) -> layer_norm -> activation(:silu) -> dense(32) -> layer_norm  [= h1]
      -> Axon.add(h0, h1) -> activation(:silu) -> dense(1)
  """
  @spec build_tiny_res_value(pos_integer()) :: Axon.t()
  def build_tiny_res_value(_in_dim) do
    raise "TODO: implement Lesson02.build_tiny_res_value/1"
  end

  @doc """
  Performs one gradient-descent update step using `Nx.Defn.jit/1`,
  `Nx.Defn.value_and_grad/2`, and `Polaris.Updates.apply_updates/2`:

    * Wrap the step in `Nx.Defn.jit(fn p, ost, x, y -> ... end)` so `x` and `y`
      are traced `Nx.Defn.Expr` arguments (not concrete backend closures inside
      `value_and_grad`!).
    * Compute `{loss, grads}` of `bce_with_logits(pred_fn.(weights, x), y)` w.r.t. `p`
    * Call `{updates, new_opt_state} = opt_update.(grads, ost, p)`
    * Return `{Polaris.Updates.apply_updates(updates, p), new_opt_state, loss}`
  """
  @spec train_one_step(
          function(),
          Axon.ModelState.t(),
          term(),
          function(),
          {Nx.Tensor.t(), Nx.Tensor.t()}
        ) :: {Axon.ModelState.t(), term(), Nx.Tensor.t()}
  def train_one_step(_pred_fn, _params, _opt_state, _opt_update, {_xb, _yb}) do
    raise "TODO: implement Lesson02.train_one_step/5"
  end
end

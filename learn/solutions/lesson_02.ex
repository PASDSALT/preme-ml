defmodule PremeMl.Learn.Lesson02 do
  @moduledoc """
  Reference solution for Lesson 02 — Deep Neural Networks, Residual Blocks, Masking & Set-Context (`AxonBot`).
  """

  import Nx.Defn

  @spec numerical_derivative((float() -> float()), number(), float()) :: float()
  def numerical_derivative(f, x, h \\ 1.0e-4) do
    xf = x * 1.0
    (f.(xf + h) - f.(xf - h)) / (2.0 * h)
  end

  @spec gradient_descent_1d((float() -> float()), number(), number(), non_neg_integer()) ::
          float()
  def gradient_descent_1d(_f, x0, _lr, 0), do: x0 * 1.0

  def gradient_descent_1d(f, x0, lr, steps) when steps > 0 do
    Enum.reduce(1..steps, x0 * 1.0, fn _, x ->
      x - lr * numerical_derivative(f, x)
    end)
  end

  @spec bce_with_logits(Nx.Tensor.t(), Nx.Tensor.t()) :: Nx.Tensor.t()
  defn bce_with_logits(logits, targets) do
    pos = Nx.max(logits, 0.0)
    loss = pos - logits * targets + Nx.log1p(Nx.exp(-Nx.abs(logits)))
    Nx.mean(loss)
  end

  @spec masked_soft_ce(Nx.Tensor.t(), Nx.Tensor.t(), Nx.Tensor.t(), Nx.Tensor.t()) ::
          Nx.Tensor.t()
  defn masked_soft_ce(logits, mask, target_probs, weights) do
    valid = mask > 0.5
    masked_logits = Nx.select(valid, logits, -1.0e9)
    max_l = Nx.reduce_max(masked_logits, axes: [-1], keep_axes: true)
    shifted = masked_logits - max_l
    log_z = Nx.log(Nx.sum(Nx.select(valid, Nx.exp(shifted), 0.0), axes: [-1], keep_axes: true))
    log_probs = shifted - log_z

    ce_per_dec = -Nx.sum(Nx.select(valid, target_probs * log_probs, 0.0), axes: [-1])
    Nx.sum(ce_per_dec * weights) / Nx.max(Nx.sum(weights), 1.0)
  end

  @spec set_context_concat(Nx.Tensor.t(), Nx.Tensor.t()) :: Nx.Tensor.t()
  defn set_context_concat(h, mask) do
    m3 = Nx.new_axis(mask, -1)
    denom = Nx.max(Nx.sum(m3, axes: [1], keep_axes: true), 1.0)
    mean_h = Nx.sum(h * m3, axes: [1], keep_axes: true) / denom

    neg_inf = Nx.broadcast(-1.0e9, Nx.shape(h))
    masked_for_max = Nx.select(Nx.broadcast(m3 > 0.5, Nx.shape(h)), h, neg_inf)
    max_h = Nx.reduce_max(masked_for_max, axes: [1], keep_axes: true)

    diff_mean = h - Nx.broadcast(mean_h, Nx.shape(h))
    b_max = Nx.broadcast(max_h, Nx.shape(h))
    Nx.concatenate([h, diff_mean, b_max], axis: -1)
  end

  @spec build_tiny_res_value(pos_integer()) :: Axon.t()
  def build_tiny_res_value(in_dim) do
    inp = Axon.input("x", shape: {nil, in_dim})

    h0 =
      inp
      |> Axon.dense(32)
      |> Axon.layer_norm()
      |> Axon.activation(:silu)

    h1 =
      h0
      |> Axon.dense(32)
      |> Axon.layer_norm()
      |> Axon.activation(:silu)
      |> Axon.dense(32)
      |> Axon.layer_norm()

    Axon.add(h0, h1)
    |> Axon.activation(:silu)
    |> Axon.dense(1)
  end

  @spec train_one_step(
          function(),
          Axon.ModelState.t(),
          term(),
          function(),
          {Nx.Tensor.t(), Nx.Tensor.t()}
        ) :: {Axon.ModelState.t(), term(), Nx.Tensor.t()}
  def train_one_step(pred_fn, params, opt_state, opt_update, {xb, yb}) do
    step_fn =
      Nx.Defn.jit(fn p, ost, x, y ->
        {loss, grads} =
          Nx.Defn.value_and_grad(p, fn weights ->
            logits = pred_fn.(weights, x)
            bce_with_logits(logits, y)
          end)

        {updates, new_ost} = opt_update.(grads, ost, p)
        {Polaris.Updates.apply_updates(updates, p), new_ost, loss}
      end)

    step_fn.(params, opt_state, xb, yb)
  end
end

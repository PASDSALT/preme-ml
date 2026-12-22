defmodule PremeMl.ScholarBot do
  @moduledoc """
  Rung 1 — Classical Machine Learning bot powered by `Scholar` + `Nx`:

    * **Value model:** `Scholar.Linear.LogisticRegression` +
      `Scholar.Preprocessing.StandardScaler` predicting `P(win | state)`
    * **Policy ranking model:** `Scholar.Linear.RidgeRegression` +
      `Scholar.Preprocessing.StandardScaler` trained via centered log-odds
      distillation on Jev/Gemini teacher probability distributions
    * **Binary (`noul`) model:** `Scholar.Linear.RidgeRegression` predicting
      log-odds for mulligan / may / buyback / kicker decisions
  """

  alias PremeMl.Features
  alias Scholar.Linear.LogisticRegression
  alias Scholar.Linear.RidgeRegression
  alias Scholar.Preprocessing.StandardScaler

  @eps 0.01

  @doc """
  Trains the Value, Policy, and Binary (`noul`) Scholar models from an extracted
  `PremeMl.Dataset` map and returns a serializable bundle with validation metrics.
  """
  def train(ds, opts \\ []) do
    ridge_alpha = Keyword.get(opts, :ridge_alpha, 50.0)
    value_max_iter = Keyword.get(opts, :value_max_iter, 200)
    max_policy_decisions = Keyword.get(opts, :max_policy_decisions, 45_000)

    IO.puts("\n[Scholar] Training Value model (LogisticRegression)...")
    {val_model, val_metrics} = train_value(ds.value_train, ds.value_val, value_max_iter)

    IO.puts(
      "  Value val: acc=#{Float.round(val_metrics.acc * 100, 2)}% | brier=#{Float.round(val_metrics.brier, 4)} | logloss=#{Float.round(val_metrics.logloss, 4)} (N=#{val_metrics.n})"
    )

    IO.puts("[Scholar] Training Policy ranking model (RidgeRegression centered log-odds)...")
    pol_train = Enum.take(ds.policy_train, max_policy_decisions)
    {pol_model, pol_metrics} = train_policy(pol_train, ds.policy_val, ridge_alpha)

    IO.puts(
      "  Policy val: top1_match=#{Float.round(pol_metrics.top1 * 100, 2)}% | kl=#{Float.round(pol_metrics.kl, 4)} | temp=#{pol_metrics.temp} (N=#{pol_metrics.n} decisions)"
    )

    IO.puts("[Scholar] Training Binary (noul) model (RidgeRegression)...")
    {noul_model, noul_metrics} = train_noul(ds.noul_train, ds.noul_val, ridge_alpha)

    IO.puts(
      "  Noul val: acc=#{Float.round(noul_metrics.acc * 100, 2)}% | brier=#{Float.round(noul_metrics.brier, 4)} (N=#{noul_metrics.n})"
    )

    %{
      kind: :scholar_v1,
      value: val_model,
      policy: pol_model,
      noul: noul_model,
      metrics: %{value: val_metrics, policy: pol_metrics, noul: noul_metrics}
    }
  end

  def save!(bundle, path) do
    File.mkdir_p!(Path.dirname(path))
    File.write!(path, :erlang.term_to_binary(bundle, [:compressed]))
    :ok
  end

  def load!(path) do
    path |> File.read!() |> :erlang.binary_to_term()
  end

  @doc """
  Predicts win probability `P(win | proj, viewer_id)` in `(0, 1)` using the
  fitted Scholar LogisticRegression value model.
  """
  @spec predict_value(map(), map(), String.t()) :: float()
  def predict_value(%{value: vm}, proj, viewer_id) do
    vec = Features.state_features(proj, viewer_id)
    logit = linear_dot(vec, vm.mean, vm.std, vm.weights, vm.bias)
    sigmoid(logit)
  end

  @doc """
  Returns a `PremeAgents` `:local_scorer` function backed by the trained Scholar bundle.
  """
  def scorer(bundle) do
    fn req ->
      proj = req.proj || %{}
      viewer_id = Map.get(proj, :viewer_id, "seat1")
      kind = req.kind || :priority

      answers =
        Map.new(req.questions, fn {qk, q} ->
          case q["type"] do
            "choice" ->
              crit = q["criteria"] || %{}
              pairs = crit |> Enum.sort_by(&elem(&1, 0))
              keys = Enum.map(pairs, &elem(&1, 0))
              texts = Enum.map(pairs, &elem(&1, 1))
              probs = score_choice(bundle, proj, viewer_id, kind, texts)
              {qk, %{"probabilities" => Enum.zip(keys, probs) |> Map.new()}}

            "noul" ->
              q_text = Map.get(q, "instructions", "")
              p = score_noul(bundle, proj, viewer_id, kind, q_text)
              {qk, %{"noul" => p}}

            "score" ->
              q_text = Map.get(q, "instructions", "")
              p = score_noul(bundle, proj, viewer_id, kind, q_text)
              {qk, %{"score" => PremeMl.prob_to_score(p)}}
          end
        end)

      {:ok, answers}
    end
  end

  @doc "Scores candidate option strings and returns calibrated probabilities summing to 1."
  def score_choice(%{policy: pm}, proj, viewer_id, kind, opt_texts) do
    {_s_vec, rows} = Features.featurize_options(proj, viewer_id, kind, opt_texts)

    logits =
      Enum.map(rows, fn row ->
        linear_dot(row, pm.mean, pm.std, pm.weights, pm.bias) / pm.temp
      end)

    softmax(logits)
  end

  def score_noul(%{noul: nm}, proj, viewer_id, kind, q_text) do
    vec = Features.noul_features(proj, viewer_id, kind, q_text)
    logit = linear_dot(vec, nm.mean, nm.std, nm.weights, nm.bias)
    sigmoid(logit)
  end

  # --- Training Routines ---

  defp train_value(train_pairs, val_pairs, max_iter) do
    x_tr = train_pairs |> Enum.map(&elem(&1, 0)) |> Nx.tensor(type: :f32)

    y_tr =
      train_pairs |> Enum.map(&if elem(&1, 1) >= 0.5, do: 1, else: 0) |> Nx.tensor(type: :s32)

    scaler = StandardScaler.fit(x_tr, axes: [0])
    x_tr_s = StandardScaler.transform(scaler, x_tr)

    model = LogisticRegression.fit(x_tr_s, y_tr, num_classes: 2, max_iterations: max_iter)

    # Extract binary logit weights: w_1 - w_0, b_1 - b_0
    coeffs = model.coefficients
    biases = model.bias
    w = Nx.subtract(coeffs[[.., 1]], coeffs[[.., 0]]) |> Nx.to_flat_list()
    b = Nx.subtract(biases[1], biases[0]) |> Nx.to_number()

    mean = Nx.to_flat_list(scaler.mean)
    std = Nx.to_flat_list(scaler.standard_deviation) |> Enum.map(&safe_std/1)

    packed = %{mean: mean, std: std, weights: w, bias: b}

    # Evaluate on held-out validation games
    val_preds =
      Enum.map(val_pairs, fn {vec, y} ->
        p = sigmoid(linear_dot(vec, mean, std, w, b))
        {p, y}
      end)

    metrics = binary_metrics(val_preds)
    {packed, metrics}
  end

  defp train_policy(train_decs, val_decs, ridge_alpha) do
    # Flatten decisions into (X_rows, y_centered_log_odds, winner_weights)
    {rows_acc, ys_acc, ws_acc} =
      Enum.reduce(train_decs, {[], [], []}, fn dec, {r_acc, y_acc, w_acc} ->
        log_ps = Enum.map(dec.probs, &:math.log(&1 + @eps))
        mean_lp = Enum.sum(log_ps) / length(log_ps)
        targets = Enum.map(log_ps, &(&1 - mean_lp))
        w = if dec.won?, do: 1.25, else: 0.85
        weights = List.duplicate(w, length(targets))

        {
          Enum.reverse(dec.rows, r_acc),
          Enum.reverse(targets, y_acc),
          Enum.reverse(weights, w_acc)
        }
      end)

    x_tr = rows_acc |> Enum.reverse() |> Nx.tensor(type: :f32)
    y_tr = ys_acc |> Enum.reverse() |> Nx.tensor(type: :f32)
    sw = ws_acc |> Enum.reverse() |> Nx.tensor(type: :f32)

    scaler = StandardScaler.fit(x_tr, axes: [0])
    x_tr_s = StandardScaler.transform(scaler, x_tr)

    # Primal D x D weighted Ridge normal equations: (X^T W X + alpha*I) w = X^T W y
    # Exact closed-form Ridge solution in O(N * D^2) instead of O(N^2) dual kernel!
    d = elem(Nx.shape(x_tr_s), 1)
    y_mean = Nx.divide(Nx.sum(Nx.multiply(sw, y_tr)), Nx.sum(sw))
    y_c = Nx.subtract(y_tr, y_mean)
    xw = Nx.multiply(x_tr_s, Nx.new_axis(sw, 1))
    xtx = Nx.dot(Nx.transpose(x_tr_s), xw)
    reg = Nx.multiply(Nx.eye(d, type: :f32), ridge_alpha * 1.0)
    xty = Nx.dot(Nx.transpose(xw), y_c)
    w_t = Nx.LinAlg.solve(Nx.add(xtx, reg), xty)

    w = Nx.to_flat_list(w_t)
    b = Nx.to_number(y_mean)
    mean = Nx.to_flat_list(scaler.mean)
    std = Nx.to_flat_list(scaler.standard_deviation) |> Enum.map(&safe_std/1)

    # Tune softmax temperature on validation KL divergence
    raw_val_logits =
      Enum.map(val_decs, fn dec ->
        ls = Enum.map(dec.rows, &linear_dot(&1, mean, std, w, b))
        {ls, dec.probs}
      end)

    {best_temp, best_kl, top1} =
      Enum.map([0.5, 0.75, 1.0, 1.25, 1.5, 2.0], fn temp ->
        {kl, t1} = eval_policy_logits(raw_val_logits, temp)
        {temp, kl, t1}
      end)
      |> Enum.min_by(&elem(&1, 1))

    packed = %{mean: mean, std: std, weights: w, bias: b, temp: best_temp}
    {packed, %{top1: top1, kl: best_kl, temp: best_temp, n: length(val_decs)}}
  end

  defp train_noul(train_ns, val_ns, ridge_alpha) do
    x_tr = train_ns |> Enum.map(& &1.vec) |> Nx.tensor(type: :f32)

    y_tr =
      train_ns
      |> Enum.map(fn n ->
        p = n.prob |> max(0.02) |> min(0.98)
        :math.log(p / (1.0 - p))
      end)
      |> Nx.tensor(type: :f32)

    scaler = StandardScaler.fit(x_tr, axes: [0])
    x_tr_s = StandardScaler.transform(scaler, x_tr)

    model = RidgeRegression.fit(x_tr_s, y_tr, alpha: ridge_alpha, solver: :cholesky)
    w = Nx.to_flat_list(model.coefficients)
    b = Nx.to_number(model.intercept)
    mean = Nx.to_flat_list(scaler.mean)
    std = Nx.to_flat_list(scaler.standard_deviation) |> Enum.map(&safe_std/1)

    packed = %{mean: mean, std: std, weights: w, bias: b}

    val_preds =
      Enum.map(val_ns, fn n ->
        p = sigmoid(linear_dot(n.vec, mean, std, w, b))
        {p, if(n.prob >= 0.5, do: 1.0, else: 0.0)}
      end)

    {packed, binary_metrics(val_preds)}
  end

  defp eval_policy_logits(raw_val_logits, temp) do
    {kl_sum, hit_sum, n} =
      Enum.reduce(raw_val_logits, {0.0, 0, 0}, fn {logits, target_ps}, {kl_a, h_a, cnt} ->
        pred_ps = softmax(Enum.map(logits, &(&1 / temp)))

        kl =
          Enum.zip(target_ps, pred_ps)
          |> Enum.reduce(0.0, fn {tp, pp}, acc ->
            if tp > 1.0e-7, do: acc + tp * :math.log(tp / max(pp, 1.0e-7)), else: acc
          end)

        hit = if argmax_idx(pred_ps) == argmax_idx(target_ps), do: 1, else: 0
        {kl_a + kl, h_a + hit, cnt + 1}
      end)

    if n > 0, do: {kl_sum / n, hit_sum / n}, else: {0.0, 0.0}
  end

  defp binary_metrics(pairs) do
    n = length(pairs)

    if n == 0 do
      %{acc: 0.0, brier: 0.0, logloss: 0.0, n: 0}
    else
      {acc_s, brier_s, ll_s} =
        Enum.reduce(pairs, {0, 0.0, 0.0}, fn {p, y}, {a, b, l} ->
          pc = p |> max(1.0e-6) |> min(1.0 - 1.0e-6)
          hit = if (pc >= 0.5 and y >= 0.5) or (pc < 0.5 and y < 0.5), do: 1, else: 0
          ll = -(y * :math.log(pc) + (1.0 - y) * :math.log(1.0 - pc))
          {a + hit, b + (pc - y) * (pc - y), l + ll}
        end)

      %{acc: acc_s / n, brier: brier_s / n, logloss: ll_s / n, n: n}
    end
  end

  # --- Fast Pure-Elixir Inference Helpers (zero-contention across 16 BEAM cores) ---

  defp linear_dot(xs, means, stds, weights, bias) do
    dot_loop(xs, means, stds, weights, bias)
  end

  defp dot_loop([], _, _, _, acc), do: acc

  defp dot_loop([x | xr], [m | mr], [s | sr], [w | wr], acc) do
    dot_loop(xr, mr, sr, wr, acc + (x - m) / s * w)
  end

  defp safe_std(s) when is_number(s) and abs(s) > 1.0e-6, do: s * 1.0
  defp safe_std(_), do: 1.0

  defp sigmoid(z) do
    zc = z |> max(-25.0) |> min(25.0)
    1.0 / (1.0 + :math.exp(-zc))
  end

  defp softmax(logits) do
    m = Enum.max(logits)
    exps = Enum.map(logits, &:math.exp(max(&1 - m, -30.0)))
    s = Enum.sum(exps)
    Enum.map(exps, &(&1 / s))
  end

  defp argmax_idx(list) do
    list
    |> Enum.with_index()
    |> Enum.max_by(&elem(&1, 0))
    |> elem(1)
  end
end

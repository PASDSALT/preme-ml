defmodule PremeMl.NativeNN.Trainer do
  @moduledoc """
  Joint Policy + Value GPU/CPU trainer for `PremeMl.NativeNN.Model`.

  Key safeguards:
    * Uses `Polaris.Updates.compose(clip_by_global_norm(1.0), adamw(...))` +
      cosine learning rate decay.
    * Stores packed datasets on `Nx.BinaryBackend` (host RAM) with periodic
      `:erlang.garbage_collect()` to stay safely inside 8GB RTX 3070 VRAM.
    * Applies optional AWR weights ONLY to non-searched Policy loss (never to
      Value loss, preventing win-probability calibration bias!).
    * Weights Value loss by `1 / step_subcount` (and respects `value_weight: 0.0`
      on e.g. Heuristic-opponent games) + optional `label_smoothing`.
    * Reports per-prompt-kind validation accuracy & NLL alongside Value accuracy
      and LogLoss.
  """

  import Nx.Defn
  alias PremeMl.NativeNN.{Model, Tensorizer}

  @doc """
  Initializes a fresh random `NativeNN` bundle (`%{version: 2, cfg, params, metrics}`).
  """
  def init_bundle(opts \\ []) do
    cfg = Model.config(opts)
    compiler = Keyword.get(opts, :compiler, EXLA)
    seed = Keyword.get(opts, :seed, 42)
    model = Model.build_policy_value_model(preset: cfg)
    mode = if (cfg[:dropout] || 0.0) > 0.0, do: :train, else: :inference
    {init_fn, _predict_fn} = Axon.build(model, mode: mode, compiler: compiler)

    dummy_inputs = dummy_batch(1, 32, 16)
    # Seed Erlang PRNG deterministically before Axon initialization
    _ = :rand.seed(:exsss, {seed, seed + 1, seed + 2})
    params = init_fn.(dummy_inputs, Axon.ModelState.empty())

    %{
      version: 2,
      kind: :native_graph_transformer,
      cfg: cfg,
      params: to_binary_backend(params),
      value_temp: 1.0,
      metrics: %{}
    }
  end

  @doc """
  Trains (or fine-tunes if `:init_bundle` is given) a `NativeNN` bundle on
  `train_rows` and validates on `val_rows`.

  Each row is a map containing:
    * `:request` — `PremeMl.Native` request
    * `:probabilities` — target probability list matching `request.actions`
    * `:selected` — integer index of target top action
    * `:value_target` — optional float in `[0.0, 1.0]` (default `0.5` with `val_w = 0.0` if omitted)
    * `:step_subcount` — optional positive int (default `1`)
    * `:policy_weight` — optional float AWR/importance weight for policy loss (default `1.0`)
    * `:value_weight` — optional float weight for value loss (default `1.0` if `:value_target` present, else `0.0`)

  Optional `:extra_value_rows` accepts `%{state: state, value_target: z, value_weight: w}`
  (e.g. non-acting player perspectives to eliminate Search leaf perspective OOD).
  """
  def train(train_rows, val_rows \\ [], opts \\ [])
      when is_list(train_rows) and train_rows != [] do
    compiler = Keyword.get(opts, :compiler, EXLA)
    epochs = Keyword.get(opts, :epochs, 10)
    batch_size = Keyword.get(opts, :batch_size, 64)
    lr = Keyword.get(opts, :lr, 1.0e-3)
    weight_decay = Keyword.get(opts, :weight_decay, 1.0e-4)
    value_loss_coef = Keyword.get(opts, :value_loss_coef, 0.5)
    entropy_coef = Keyword.get(opts, :entropy_coef, 0.0)
    label_smoothing = Keyword.get(opts, :label_smoothing, 0.04)
    selection_metric = Keyword.get(opts, :selection_metric, :policy_nll)
    seed = Keyword.get(opts, :seed, 111)
    log_fn = Keyword.get(opts, :log_fn, fn _ -> :ok end)

    bundle0 = Keyword.get_lazy(opts, :init_bundle, fn -> init_bundle(opts) end)

    cfg =
      case Keyword.fetch(opts, :dropout) do
        {:ok, dr} -> Map.put(bundle0.cfg, :dropout, dr * 1.0)
        :error -> Map.put_new(bundle0.cfg, :dropout, 0.0)
      end

    train_mode? = (cfg[:dropout] || 0.0) > 0.0

    # Encode all rows into bucketed host-RAM examples (keeping max_a = 64 for training)
    extra_val_rows = Keyword.get(opts, :extra_value_rows, [])
    train_encoded = encode_rows(train_rows) ++ encode_extra_value_rows(extra_val_rows)
    val_encoded = encode_rows(val_rows)

    if train_encoded == [] do
      raise ArgumentError, "Trainer.train/3 received zero valid training rows"
    end

    # Group training examples by (n_bucket, a_bucket) so XLA compiles at most a handful of shapes
    train_buckets = Enum.group_by(train_encoded, &{&1.enc.n_bucket, &1.enc.a_bucket})

    total_steps =
      max(
        1,
        epochs *
          Enum.sum_by(train_buckets, fn {_k, list} ->
            max(1, div(length(list) + batch_size - 1, batch_size))
          end)
      )

    schedule = Polaris.Schedules.cosine_decay(lr, decay_steps: total_steps, alpha: 0.1)

    optimizer =
      Polaris.Updates.compose(
        Polaris.Updates.clip_by_global_norm(max_norm: 1.0),
        Polaris.Optimizers.adamw(learning_rate: schedule, decay: weight_decay)
      )

    {opt_init, opt_update} = optimizer
    pv_model = Model.build_policy_value_model(preset: cfg)

    {pv_init, pv_train_predict} =
      if train_mode?,
        do: Axon.build(pv_model, mode: :train, compiler: compiler),
        else: Axon.build(pv_model, compiler: compiler)

    {_pv_eval_init, pv_predict} =
      if train_mode?,
        do: Axon.build(pv_model, mode: :inference, compiler: compiler),
        else: {pv_init, pv_train_predict}

    params0 =
      ensure_model_state(bundle0.params, pv_init, dummy_batch(1, 32, 16), seed, train_mode?)

    opt_state0 = opt_init.(Axon.ModelState.trainable_parameters(params0))

    # Compile one step_fn using defn (XLA specializes cleanly per {N, A} bucket)
    step_fn =
      Nx.Defn.jit(
        fn params, opt_state, inputs, targets ->
          train_step(
            pv_train_predict,
            opt_update,
            params,
            opt_state,
            inputs,
            targets,
            value_loss_coef,
            entropy_coef,
            label_smoothing,
            train_mode?
          )
        end,
        compiler: compiler
      )

    rng0 = :rand.seed_s(:exsss, seed)

    # Thread opt_state directly through the accumulator (never retain old GPU opt_states in history!)
    # and store best_params on host BinaryBackend to avoid pinning extra VRAM copies.
    {final_params, _final_opt_state, best_params, best_score, history, _rng} =
      Enum.reduce(
        1..epochs,
        {params0, opt_state0, to_binary_backend(params0), 1.0e9, [], rng0},
        fn ep, {params, opt_state, best_p, best_s, hist, rng} ->
          {batches, rng} = make_epoch_batches(train_buckets, batch_size, rng)

          {params, next_opt_state, loss_sum, n_steps} =
            batches
            |> Enum.with_index(1)
            |> Enum.reduce({params, opt_state, 0.0, 0}, fn {{inputs, targets}, step_i},
                                                           {p, os, ls, cnt} ->
              {next_p, next_os, loss_t} = step_fn.(p, os, inputs, targets)
              loss_val = loss_t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_number()
              if rem(step_i, 20) == 0, do: :erlang.garbage_collect()
              {next_p, next_os, ls + loss_val, cnt + 1}
            end)

          train_loss = loss_sum / max(1, n_steps)

          {eval_metrics, score} =
            if val_encoded != [] do
              raw_eval =
                evaluate_encoded(
                  pv_predict,
                  params,
                  val_encoded,
                  batch_size,
                  Map.get(bundle0, :value_temp, 1.0)
                )

              s =
                case selection_metric do
                  :combined ->
                    p_nll = raw_eval[:policy_nll_raw] || train_loss
                    v_ll = raw_eval[:value_logloss_raw] || 0.0
                    p_nll + value_loss_coef * v_ll

                  _ ->
                    raw_eval[:policy_nll_raw] || train_loss
                end

              {Map.drop(raw_eval, [:policy_nll_raw, :value_logloss_raw]), s}
            else
              {%{val_score: train_loss}, train_loss}
            end

          {next_best_p, next_best_s} =
            if score < best_s, do: {to_binary_backend(params), score}, else: {best_p, best_s}

          ep_rec = Map.merge(%{epoch: ep, train_loss: Float.round(train_loss, 5)}, eval_metrics)

          log_fn.(ep_rec)
          :erlang.garbage_collect()
          {params, next_opt_state, next_best_p, next_best_s, [ep_rec | hist], rng}
        end
      )

    chosen_params = if val_encoded != [], do: best_params, else: to_binary_backend(final_params)
    clean_history = Enum.reverse(history)

    {val_temp, cal_metrics} =
      if val_encoded != [] do
        calibrate_value_temp_encoded(pv_predict, chosen_params, val_encoded, batch_size)
      else
        {Map.get(bundle0, :value_temp, 1.0), %{}}
      end

    bundle0
    |> Map.put(:cfg, cfg)
    |> Map.put(:params, chosen_params)
    |> Map.put(:value_temp, val_temp)
    |> Map.put(:metrics, %{
      best_score: Float.round(best_score * 1.0, 6),
      epochs: epochs,
      train_examples: length(train_encoded),
      val_examples: length(val_encoded),
      history: clean_history,
      final_val: Map.drop(cal_metrics, [:policy_nll_raw, :value_logloss_raw])
    })
  end

  @doc """
  Fits a 1-parameter post-hoc temperature scalar `value_temp` on `val_rows` to
  calibrate the Value head's LogLoss (eliminating multi-epoch shared-trunk
  overconfidence before running Value-Bootstrapped Search).
  """
  def calibrate_value_temp(bundle, val_rows, opts \\ []) when is_list(val_rows) do
    compiler = Keyword.get(opts, :compiler, EXLA)
    batch_size = Keyword.get(opts, :batch_size, 64)
    pv_model = Model.build_policy_value_model(preset: bundle.cfg)
    {_init, pv_predict} = Axon.build(pv_model, compiler: compiler)
    val_encoded = encode_rows(val_rows)

    {vt, metrics} =
      calibrate_value_temp_encoded(pv_predict, bundle.params, val_encoded, batch_size)

    bundle
    |> Map.put(:value_temp, vt)
    |> Map.put(
      :metrics,
      Map.put(
        bundle[:metrics] || %{},
        :calibrated_val,
        Map.drop(metrics, [:policy_nll_raw, :value_logloss_raw])
      )
    )
  end

  @doc """
  Initializes a fresh standalone Value-only `NativeNN` bundle
  (`%{version: 2, kind: :native_value_transformer, cfg, params, value_temp, metrics}`)
  using `Model.build_value_model/1` for decoupled, high-volume Value training.
  """
  def init_value_bundle(opts \\ []) do
    cfg = Model.config(opts)
    compiler = Keyword.get(opts, :compiler, EXLA)
    seed = Keyword.get(opts, :seed, 42)
    model = Model.build_value_model(preset: cfg)
    mode = if (cfg[:dropout] || 0.0) > 0.0, do: :train, else: :inference
    {init_fn, _predict_fn} = Axon.build(model, mode: mode, compiler: compiler)

    dummy_inputs = dummy_value_batch(1, 32)
    _ = :rand.seed(:exsss, {seed, seed + 1, seed + 2})
    params = init_fn.(dummy_inputs, Axon.ModelState.empty())

    %{
      version: 2,
      kind: :native_value_transformer,
      cfg: cfg,
      params: to_binary_backend(params),
      value_temp: 1.0,
      metrics: %{}
    }
  end

  @doc """
  Trains (or fine-tunes if `:init_bundle` is given) a dedicated Value-only
  `NativeNN` bundle on `train_rows` and validates on `val_rows`.

  Each row may be EITHER:
    * `%{state: state, value_target: z}` (with optional `:kind`, `:value_weight`, `:step_subcount`)
    * OR a standard policy row `%{request: %{state: state, kind: kind}, value_target: z, ...}`

  Selects the best epoch strictly by exact weighted Value LogLoss on `val_rows`
  and applies weighted post-hoc `value_temp` calibration—eliminating shared-trunk
  Policy-vs-Value overfitting and compiling only 3 XLA shapes (`N in [32, 64, 128]`).
  """
  def train_value(train_rows, val_rows \\ [], opts \\ [])
      when is_list(train_rows) and train_rows != [] do
    compiler = Keyword.get(opts, :compiler, EXLA)
    epochs = Keyword.get(opts, :epochs, 8)
    batch_size = Keyword.get(opts, :batch_size, 128)
    lr = Keyword.get(opts, :lr, 1.0e-3)
    weight_decay = Keyword.get(opts, :weight_decay, 1.0e-3)
    label_smoothing = Keyword.get(opts, :label_smoothing, 0.04)
    seed = Keyword.get(opts, :seed, 211)
    log_fn = Keyword.get(opts, :log_fn, fn _ -> :ok end)

    bundle0 = Keyword.get_lazy(opts, :init_bundle, fn -> init_value_bundle(opts) end)

    cfg =
      case Keyword.fetch(opts, :dropout) do
        {:ok, dr} -> Map.put(bundle0.cfg, :dropout, dr * 1.0)
        :error -> Map.put_new(bundle0.cfg, :dropout, 0.0)
      end

    train_mode? = (cfg[:dropout] || 0.0) > 0.0

    train_encoded = encode_value_only_rows(train_rows)
    val_encoded = encode_value_only_rows(val_rows)

    if train_encoded == [] do
      raise ArgumentError, "Trainer.train_value/3 received zero valid value rows"
    end

    train_buckets = Enum.group_by(train_encoded, & &1.enc.n_bucket)

    total_steps =
      max(
        1,
        epochs *
          Enum.sum_by(train_buckets, fn {_nb, list} ->
            max(1, div(length(list) + batch_size - 1, batch_size))
          end)
      )

    schedule = Polaris.Schedules.cosine_decay(lr, decay_steps: total_steps, alpha: 0.1)

    optimizer =
      Polaris.Updates.compose(
        Polaris.Updates.clip_by_global_norm(max_norm: 1.0),
        Polaris.Optimizers.adamw(learning_rate: schedule, decay: weight_decay)
      )

    {opt_init, opt_update} = optimizer
    val_model = Model.build_value_model(preset: cfg)

    {val_init, val_train_predict} =
      if train_mode?,
        do: Axon.build(val_model, mode: :train, compiler: compiler),
        else: Axon.build(val_model, compiler: compiler)

    {_val_eval_init, val_predict} =
      if train_mode?,
        do: Axon.build(val_model, mode: :inference, compiler: compiler),
        else: {val_init, val_train_predict}

    params0 =
      ensure_model_state(bundle0.params, val_init, dummy_value_batch(1, 32), seed, train_mode?)

    opt_state0 = opt_init.(Axon.ModelState.trainable_parameters(params0))

    step_fn =
      Nx.Defn.jit(
        fn params, opt_state, inputs, targets ->
          value_train_step(
            val_train_predict,
            opt_update,
            params,
            opt_state,
            inputs,
            targets,
            label_smoothing,
            train_mode?
          )
        end,
        compiler: compiler
      )

    rng0 = :rand.seed_s(:exsss, seed)

    {final_params, _final_os, best_params, best_score, history, _rng} =
      Enum.reduce(
        1..epochs,
        {params0, opt_state0, to_binary_backend(params0), 1.0e9, [], rng0},
        fn ep, {params, opt_state, best_p, best_s, hist, rng} ->
          {batches, rng} = make_value_epoch_batches(train_buckets, batch_size, rng)

          {params, next_os, loss_sum, n_steps} =
            batches
            |> Enum.with_index(1)
            |> Enum.reduce({params, opt_state, 0.0, 0}, fn {{inputs, targets}, step_i},
                                                           {p, os, ls, cnt} ->
              {next_p, next_os, loss_t} = step_fn.(p, os, inputs, targets)
              loss_val = loss_t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_number()
              if rem(step_i, 20) == 0, do: :erlang.garbage_collect()
              {next_p, next_os, ls + loss_val, cnt + 1}
            end)

          train_loss = loss_sum / max(1, n_steps)

          {eval_metrics, score} =
            if val_encoded != [] do
              raw =
                evaluate_value_encoded(
                  val_predict,
                  params,
                  val_encoded,
                  batch_size,
                  Map.get(bundle0, :value_temp, 1.0)
                )

              {Map.delete(raw, :value_logloss_raw), raw[:value_logloss_raw] || train_loss}
            else
              {%{val_score: train_loss}, train_loss}
            end

          {next_best_p, next_best_s} =
            if score < best_s, do: {to_binary_backend(params), score}, else: {best_p, best_s}

          ep_rec = Map.merge(%{epoch: ep, train_loss: Float.round(train_loss, 5)}, eval_metrics)
          log_fn.(ep_rec)
          :erlang.garbage_collect()
          {params, next_os, next_best_p, next_best_s, [ep_rec | hist], rng}
        end
      )

    chosen_params = if val_encoded != [], do: best_params, else: to_binary_backend(final_params)

    {val_temp, cal_metrics} =
      if val_encoded != [] do
        calibrate_value_only_encoded(val_predict, chosen_params, val_encoded, batch_size)
      else
        {Map.get(bundle0, :value_temp, 1.0), %{}}
      end

    bundle0
    |> Map.put(:cfg, cfg)
    |> Map.put(:params, chosen_params)
    |> Map.put(:value_temp, val_temp)
    |> Map.put(:metrics, %{
      best_score: Float.round(best_score * 1.0, 6),
      epochs: epochs,
      train_examples: length(train_encoded),
      val_examples: length(val_encoded),
      history: Enum.reverse(history),
      final_val: Map.delete(cal_metrics, :value_logloss_raw)
    })
  end

  @doc """
  Evaluates a Value-only OR joint `NativeNN` bundle on `val_rows` using
  `Model.build_value_model/1`, returning weighted LogLoss, accuracy, Brier score,
  and per-turn-bucket (`:early`, `:mid`, `:late`) breakdown.
  """
  def evaluate_value(bundle, val_rows, opts \\ []) when is_list(val_rows) do
    compiler = Keyword.get(opts, :compiler, EXLA)
    batch_size = Keyword.get(opts, :batch_size, 128)
    val_model = Model.build_value_model(preset: bundle.cfg)
    {_init, val_predict} = Axon.build(val_model, compiler: compiler)
    val_encoded = encode_value_only_rows(val_rows)

    evaluate_value_encoded(
      val_predict,
      bundle.params,
      val_encoded,
      batch_size,
      Map.get(bundle, :value_temp, 1.0)
    )
    |> Map.delete(:value_logloss_raw)
  end

  @doc """
  Evaluates a trained `bundle` on a list of validation rows, returning overall
  Policy top-1 accuracy, Policy NLL, per-prompt-kind Policy metrics, and Value
  accuracy & LogLoss.
  """
  def evaluate(bundle, val_rows, opts \\ []) when is_list(val_rows) do
    compiler = Keyword.get(opts, :compiler, EXLA)
    batch_size = Keyword.get(opts, :batch_size, 64)
    pv_model = Model.build_policy_value_model(preset: bundle.cfg)
    {_init, pv_predict} = Axon.build(pv_model, compiler: compiler)
    val_encoded = encode_rows(val_rows)

    evaluate_encoded(
      pv_predict,
      bundle.params,
      val_encoded,
      batch_size,
      Map.get(bundle, :value_temp, 1.0)
    )
    |> Map.drop([:policy_nll_raw, :value_logloss_raw])
  end

  def save!(bundle, path) do
    File.mkdir_p!(Path.dirname(path))
    clean = %{bundle | params: to_binary_backend(bundle.params)}
    File.write!(path, :erlang.term_to_binary(clean, [:compressed]))
    :ok
  end

  def load!(path) do
    path |> File.read!() |> :erlang.binary_to_term()
  end

  # --- Private Defn Loss & Step ---

  defnp value_train_step(
          val_predict,
          opt_update,
          params,
          opt_state,
          inputs,
          targets,
          label_smoothing,
          train_mode?
        ) do
    trainable = Axon.ModelState.trainable_parameters(params)

    {loss, grads} =
      value_and_grad(trainable, fn tp ->
        full_p = Axon.ModelState.update(params, tp)
        v_logit = unwrap_prediction(val_predict.(full_p, inputs), train_mode?)
        val_y = targets["val_y"]
        val_w = targets["val_w"]
        y_smooth = val_y * (1.0 - label_smoothing) + 0.5 * label_smoothing
        abs_v = Nx.abs(v_logit)
        bce = Nx.max(v_logit, 0.0) - v_logit * y_smooth + Nx.log(1.0 + Nx.exp(-abs_v))
        denom = Nx.max(Nx.sum(val_w), 1.0e-6)
        Nx.sum(bce * val_w) / denom
      end)

    {updates, next_opt_state} = opt_update.(grads, opt_state, trainable)
    next_trainable = Polaris.Updates.apply_updates(trainable, updates)
    next_params = Axon.ModelState.update(params, next_trainable, advance_dropout_state(params))
    {next_params, next_opt_state, loss}
  end

  defnp train_step(
          pv_predict,
          opt_update,
          params,
          opt_state,
          inputs,
          targets,
          value_loss_coef,
          entropy_coef,
          label_smoothing,
          train_mode?
        ) do
    trainable = Axon.ModelState.trainable_parameters(params)

    {loss, grads} =
      value_and_grad(trainable, fn tp ->
        full_p = Axon.ModelState.update(params, tp)

        compute_loss(
          pv_predict,
          full_p,
          inputs,
          targets,
          value_loss_coef,
          entropy_coef,
          label_smoothing,
          train_mode?
        )
      end)

    {updates, next_opt_state} = opt_update.(grads, opt_state, trainable)
    next_trainable = Polaris.Updates.apply_updates(trainable, updates)
    next_params = Axon.ModelState.update(params, next_trainable, advance_dropout_state(params))
    {next_params, next_opt_state, loss}
  end

  defnp compute_loss(
          pv_predict,
          params,
          inputs,
          targets,
          value_loss_coef,
          entropy_coef,
          label_smoothing,
          train_mode?
        ) do
    %{policy_logits: logits, value_logit: v_logit} =
      unwrap_prediction(pv_predict.(params, inputs), train_mode?)

    act_mask = inputs["act_mask"]
    target_probs = targets["probs"]
    pol_w = targets["pol_w"]
    val_y = targets["val_y"]
    val_w = targets["val_w"]

    # NaN-safe masked log-softmax over valid legal actions
    masked_logits = Nx.select(act_mask > 0.5, logits, -1.0e9)
    max_l = stop_grad(Nx.reduce_max(masked_logits, axes: [-1], keep_axes: true))
    shifted = masked_logits - max_l
    exps = Nx.exp(shifted) * act_mask
    sum_exp = Nx.max(Nx.sum(exps, axes: [-1], keep_axes: true), 1.0e-9)
    log_probs = shifted - Nx.log(sum_exp)
    probs = exps / sum_exp

    # Cross-entropy masked to valid actions (avoiding 0 * -inf via Nx.select)
    safe_lp = Nx.select(act_mask > 0.5, log_probs, 0.0)
    ce_per_ex = -Nx.sum(target_probs * safe_lp, axes: [-1])

    # Optional small entropy bonus to prevent premature self-play collapse
    ent_per_ex = -Nx.sum(probs * safe_lp, axes: [-1])

    pol_denom = Nx.max(Nx.sum(pol_w), 1.0e-6)
    pol_loss = Nx.sum((ce_per_ex - entropy_coef * ent_per_ex) * pol_w) / pol_denom

    # Numerically stable binary cross-entropy with optional label smoothing on Value head
    # BCE(logit, y) = max(logit, 0) - logit * y + log(1 + exp(-|logit|))
    y_smooth = val_y * (1.0 - label_smoothing) + 0.5 * label_smoothing
    abs_v = Nx.abs(v_logit)
    bce_per_ex = Nx.max(v_logit, 0.0) - v_logit * y_smooth + Nx.log(1.0 + Nx.exp(-abs_v))
    val_denom = Nx.max(Nx.sum(val_w), 1.0e-6)
    has_val = Nx.sum(val_w) > 1.0e-5
    val_loss = Nx.select(has_val, Nx.sum(bce_per_ex * val_w) / val_denom, 0.0)

    pol_loss + value_loss_coef * val_loss
  end

  # --- Encoding & Batching ---

  defp encode_rows(rows) do
    max_a = List.last(Tensorizer.action_buckets())

    rows
    |> Enum.filter(fn row ->
      is_map(row[:request]) and is_list(row.request[:actions]) and
        length(row.request.actions) >= 2 and length(row.request.actions) <= max_a and
        is_list(row[:probabilities]) and length(row.probabilities) == length(row.request.actions)
    end)
    |> Enum.map(fn row ->
      enc = Tensorizer.encode_request(row.request)
      probs = Tensorizer.pad_probs(row.probabilities, enc.a_bucket)
      subcount = max(1, row[:step_subcount] || 1)
      has_vt? = is_number(row[:value_target])
      val_y = if has_vt?, do: row.value_target * 1.0, else: 0.5
      base_vw = Map.get(row, :value_weight, if(has_vt?, do: 1.0, else: 0.0))
      val_w = base_vw / subcount
      pol_w = Map.get(row, :policy_weight, 1.0) * 1.0

      %{
        enc: enc,
        probs: probs,
        selected: row.selected,
        kind: row.request.kind,
        val_y: val_y,
        val_w: val_w,
        pol_w: pol_w
      }
    end)
  end

  defp encode_extra_value_rows(extra_rows) when is_list(extra_rows) do
    Enum.map(extra_rows, fn %{state: s, value_target: vt} = row ->
      req = %{
        state: s,
        kind: Map.get(row, :kind, :priority),
        source: nil,
        assigned: %{},
        actions: [:pass_priority]
      }

      enc = Tensorizer.encode_request(req, a_bucket: 16)

      %{
        enc: enc,
        probs: Tensorizer.pad_probs([1.0], enc.a_bucket),
        selected: 0,
        kind: req.kind,
        val_y: vt * 1.0,
        val_w: Map.get(row, :value_weight, 1.0) * 1.0,
        pol_w: 0.0
      }
    end)
  end

  defp encode_extra_value_rows(_), do: []

  defp make_epoch_batches(buckets, batch_size, rng) do
    {all_batches, rng} =
      Enum.reduce(Enum.sort(buckets), {[], rng}, fn {{_nb, _ab}, list}, {acc, r} ->
        {shuffled, r} = shuffle(list, r)

        chunks =
          shuffled
          |> Enum.chunk_every(batch_size)
          |> Enum.map(&pack_training_batch(&1, batch_size))

        {chunks ++ acc, r}
      end)

    shuffle(all_batches, rng)
  end

  defp pack_training_batch(chunk, batch_size) do
    real_b = length(chunk)
    pad_b = max(real_b, batch_size)
    pad_n = pad_b - real_b
    a_bucket = hd(chunk).enc.a_bucket

    inputs = Tensorizer.batch_policy_examples(Enum.map(chunk, & &1.enc), pad_to: pad_b)

    probs =
      Enum.map(chunk, & &1.probs) ++ List.duplicate(List.duplicate(0.0, a_bucket), pad_n)

    pol_w = Enum.map(chunk, & &1.pol_w) ++ List.duplicate(0.0, pad_n)
    val_y = Enum.map(chunk, & &1.val_y) ++ List.duplicate(0.5, pad_n)
    val_w = Enum.map(chunk, & &1.val_w) ++ List.duplicate(0.0, pad_n)

    targets = %{
      "probs" => pack_f32_flat(probs, {pad_b, a_bucket}),
      "pol_w" => pack_f32_flat(pol_w, {pad_b}),
      "val_y" => pack_f32_flat(val_y, {pad_b}),
      "val_w" => pack_f32_flat(val_w, {pad_b})
    }

    {inputs, targets}
  end

  defp evaluate_encoded(_pv_predict, _params, [], _batch_size, _val_temp), do: %{}

  defp evaluate_encoded(pv_predict, params, val_encoded, batch_size, val_temp) do
    rows = collect_eval_rows(pv_predict, params, val_encoded, batch_size)
    summarize_eval_rows(rows, val_temp)
  end

  defp calibrate_value_temp_encoded(_pv_predict, _params, [], _batch_size), do: {1.0, %{}}

  defp calibrate_value_temp_encoded(pv_predict, params, val_encoded, batch_size) do
    rows = collect_eval_rows(pv_predict, params, val_encoded, batch_size)
    v_pairs = for r <- rows, r.val_w > 0.0, do: {r.v_logit, r.val_y, r.val_w}

    best_t =
      if v_pairs == [] do
        1.0
      else
        candidates = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]

        Enum.min_by(candidates, fn t ->
          Enum.sum_by(v_pairs, fn {vl, y, w} ->
            p = sigmoid(vl / t)

            w *
              -(y * :math.log(max(1.0e-15, p)) + (1.0 - y) * :math.log(max(1.0e-15, 1.0 - p)))
          end)
        end)
      end

    {best_t, summarize_eval_rows(rows, best_t) |> Map.put(:value_temp, best_t)}
  end

  defp collect_eval_rows(pv_predict, params, val_encoded, batch_size) do
    val_encoded
    |> Enum.group_by(&{&1.enc.n_bucket, &1.enc.a_bucket})
    |> Enum.flat_map(fn {_key, list} ->
      list
      |> Enum.chunk_every(batch_size)
      |> Enum.flat_map(fn chunk ->
        real_b = length(chunk)
        pad_b = max(real_b, batch_size)
        inputs = Tensorizer.batch_policy_examples(Enum.map(chunk, & &1.enc), pad_to: pad_b)
        %{policy_logits: p_t, value_logit: v_t} = pv_predict.(params, inputs)

        p_lists =
          p_t
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.slice([0, 0], [real_b, hd(chunk).enc.a_bucket])
          |> Nx.to_list()

        v_list =
          v_t
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.to_flat_list()
          |> Enum.take(real_b)

        Enum.zip([chunk, p_lists, v_list])
        |> Enum.map(fn {item, logits_row, v_logit} ->
          n_acts = item.enc.num_actions
          valid_logits = Enum.take(logits_row, n_acts)
          probs = softmax(valid_logits)
          top_p = Enum.max(probs)
          pred_idx = Enum.find_index(probs, &(&1 == top_p))
          p_sel = Enum.at(probs, item.selected, 1.0e-15)
          nll = -:math.log(max(1.0e-15, p_sel))

          %{
            kind: item.kind,
            hit: pred_idx == item.selected,
            nll: nll,
            v_logit: v_logit,
            val_y: item.val_y,
            val_w: item.val_w
          }
        end)
      end)
    end)
  end

  defp summarize_eval_rows(rows, val_temp) do
    n = length(rows)
    hits = Enum.count(rows, & &1.hit)
    nll = Enum.sum_by(rows, & &1.nll) / max(1, n)

    by_kind =
      rows
      |> Enum.group_by(& &1.kind)
      |> Map.new(fn {k, xs} ->
        kn = length(xs)
        kh = Enum.count(xs, & &1.hit)
        knll = Enum.sum_by(xs, & &1.nll) / max(1, kn)
        {k, %{n: kn, acc: Float.round(kh / kn, 4), nll: Float.round(knll, 4)}}
      end)

    v_scored =
      for r <- rows, r.val_w > 0.0 do
        p = sigmoid(r.v_logit / val_temp)
        y = r.val_y
        ll = -(y * :math.log(max(1.0e-15, p)) + (1.0 - y) * :math.log(max(1.0e-15, 1.0 - p)))
        hit = if y != 0.5, do: p >= 0.5 == y > 0.5, else: nil
        {ll, hit, r.val_w}
      end

    v_weight_sum = Enum.sum_by(v_scored, &elem(&1, 2))

    v_ll_raw =
      if v_weight_sum > 0.0,
        do: Enum.sum_by(v_scored, fn {ll, _, w} -> ll * w end) / v_weight_sum,
        else: nil

    v_hits = Enum.filter(v_scored, &(elem(&1, 1) != nil))
    v_hit_w_sum = Enum.sum_by(v_hits, &elem(&1, 2))

    v_acc_val =
      if v_hit_w_sum > 0.0 do
        Enum.sum_by(v_hits, fn {_, h, w} -> if(h, do: w, else: 0.0) end) / v_hit_w_sum
      else
        nil
      end

    %{
      policy_acc: Float.round(hits / max(1, n), 4),
      policy_nll: Float.round(nll, 4),
      policy_nll_raw: nll,
      value_logloss: if(v_ll_raw != nil, do: Float.round(v_ll_raw, 4), else: nil),
      value_logloss_raw: v_ll_raw,
      value_acc: if(v_acc_val != nil, do: Float.round(v_acc_val, 4), else: nil),
      by_kind: by_kind
    }
  end

  defp encode_value_only_rows(rows) when is_list(rows) do
    rows
    |> Enum.flat_map(fn row ->
      {state, kind} =
        cond do
          is_map(row[:state]) ->
            {row.state, Map.get(row, :kind, :priority)}

          is_map(row[:request]) and is_map(row.request[:state]) ->
            {row.request.state, Map.get(row.request, :kind, :priority)}

          true ->
            {nil, nil}
        end

      vt = row[:value_target]
      subcount = max(1, row[:step_subcount] || 1)
      base_w = Map.get(row, :value_weight, 1.0)
      val_w = base_w / subcount

      if is_map(state) and is_number(vt) and val_w > 0.0 do
        enc = Tensorizer.encode_state(state, kind: kind)
        [%{enc: enc, val_y: vt * 1.0, val_w: val_w, turn: state[:turn] || 1}]
      else
        []
      end
    end)
  end

  defp make_value_epoch_batches(buckets, batch_size, rng) do
    {all_batches, rng} =
      Enum.reduce(Enum.sort(buckets), {[], rng}, fn {_nb, list}, {acc, r} ->
        {shuffled, r} = shuffle(list, r)

        chunks =
          shuffled
          |> Enum.chunk_every(batch_size)
          |> Enum.map(&pack_value_batch(&1, batch_size))

        {chunks ++ acc, r}
      end)

    shuffle(all_batches, rng)
  end

  defp pack_value_batch(chunk, batch_size) do
    real_b = length(chunk)
    pad_b = max(real_b, batch_size)
    pad_n = pad_b - real_b

    inputs = Tensorizer.batch_value_examples(Enum.map(chunk, & &1.enc), pad_to: pad_b)
    val_y = Enum.map(chunk, & &1.val_y) ++ List.duplicate(0.5, pad_n)
    val_w = Enum.map(chunk, & &1.val_w) ++ List.duplicate(0.0, pad_n)

    targets = %{
      "val_y" => pack_f32_flat(val_y, {pad_b}),
      "val_w" => pack_f32_flat(val_w, {pad_b})
    }

    {inputs, targets}
  end

  defp evaluate_value_encoded(_val_predict, _params, [], _batch_size, _vt), do: %{}

  defp evaluate_value_encoded(val_predict, params, val_encoded, batch_size, val_temp) do
    rows = collect_value_eval_rows(val_predict, params, val_encoded, batch_size)
    summarize_value_eval_rows(rows, val_temp)
  end

  defp calibrate_value_only_encoded(val_predict, params, val_encoded, batch_size) do
    rows = collect_value_eval_rows(val_predict, params, val_encoded, batch_size)
    candidates = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]

    best_t =
      Enum.min_by(candidates, fn t ->
        Enum.sum_by(rows, fn r ->
          p = sigmoid(r.v_logit / t)
          y = r.val_y

          r.val_w *
            -(y * :math.log(max(1.0e-15, p)) + (1.0 - y) * :math.log(max(1.0e-15, 1.0 - p)))
        end)
      end)

    {best_t, summarize_value_eval_rows(rows, best_t) |> Map.put(:value_temp, best_t)}
  end

  defp collect_value_eval_rows(val_predict, params, val_encoded, batch_size) do
    val_encoded
    |> Enum.group_by(& &1.enc.n_bucket)
    |> Enum.flat_map(fn {_nb, list} ->
      list
      |> Enum.chunk_every(batch_size)
      |> Enum.flat_map(fn chunk ->
        real_b = length(chunk)
        pad_b = max(real_b, batch_size)
        inputs = Tensorizer.batch_value_examples(Enum.map(chunk, & &1.enc), pad_to: pad_b)
        v_t = val_predict.(params, inputs)

        v_list =
          v_t
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.to_flat_list()
          |> Enum.take(real_b)

        Enum.zip(chunk, v_list)
        |> Enum.map(fn {item, v_logit} ->
          %{v_logit: v_logit, val_y: item.val_y, val_w: item.val_w, turn: item.turn}
        end)
      end)
    end)
  end

  defp summarize_value_eval_rows(rows, val_temp) do
    scored =
      Enum.map(rows, fn r ->
        p = sigmoid(r.v_logit / val_temp)
        y = r.val_y
        ll = -(y * :math.log(max(1.0e-15, p)) + (1.0 - y) * :math.log(max(1.0e-15, 1.0 - p)))
        brier = (p - y) * (p - y)
        hit = if y != 0.5, do: p >= 0.5 == y > 0.5, else: nil

        bucket =
          cond do
            r.turn <= 3 -> :early
            r.turn <= 7 -> :mid
            true -> :late
          end

        {ll, brier, hit, r.val_w, bucket}
      end)

    w_sum = Enum.sum_by(scored, &elem(&1, 3))

    ll_raw =
      if w_sum > 0, do: Enum.sum_by(scored, fn {ll, _, _, w, _} -> ll * w end) / w_sum, else: nil

    brier =
      if w_sum > 0, do: Enum.sum_by(scored, fn {_, b, _, w, _} -> b * w end) / w_sum, else: nil

    hits = Enum.filter(scored, &(elem(&1, 2) != nil))
    hw_sum = Enum.sum_by(hits, &elem(&1, 3))

    acc =
      if hw_sum > 0,
        do: Enum.sum_by(hits, fn {_, _, h, w, _} -> if(h, do: w, else: 0.0) end) / hw_sum,
        else: nil

    by_turn =
      scored
      |> Enum.group_by(&elem(&1, 4))
      |> Map.new(fn {bk, xs} ->
        bw = Enum.sum_by(xs, &elem(&1, 3))
        bll = Enum.sum_by(xs, fn {ll, _, _, w, _} -> ll * w end) / max(bw, 1.0e-9)
        bh = Enum.filter(xs, &(elem(&1, 2) != nil))
        bhw = Enum.sum_by(bh, &elem(&1, 3))

        bacc =
          if bhw > 0,
            do: Enum.sum_by(bh, fn {_, _, h, w, _} -> if(h, do: w, else: 0.0) end) / bhw,
            else: nil

        {bk,
         %{
           n: length(xs),
           logloss: Float.round(bll, 4),
           acc: if(bacc, do: Float.round(bacc, 4), else: nil)
         }}
      end)

    %{
      n: length(rows),
      value_logloss: if(ll_raw, do: Float.round(ll_raw, 4), else: nil),
      value_logloss_raw: ll_raw,
      value_brier: if(brier, do: Float.round(brier, 4), else: nil),
      value_acc: if(acc, do: Float.round(acc, 4), else: nil),
      by_turn: by_turn
    }
  end

  defp dummy_value_batch(b, n) do
    %{
      "global_x" => Nx.broadcast(0.0, {b, Tensorizer.global_dim()}) |> Nx.as_type(:f32),
      "node_x" => Nx.broadcast(0.0, {b, n, Tensorizer.node_dim()}) |> Nx.as_type(:f32),
      "node_mask" => Nx.broadcast(1.0, {b, n}) |> Nx.as_type(:f32),
      "active_mask" => Nx.broadcast(1.0, {b, n}) |> Nx.as_type(:f32),
      "hand_mask" => Nx.broadcast(0.0, {b, n}) |> Nx.as_type(:f32),
      "gy_mask" => Nx.broadcast(0.0, {b, n}) |> Nx.as_type(:f32),
      "edge_u16" => Nx.broadcast(0, {b, n, n}) |> Nx.as_type(:u16)
    }
  end

  defp dummy_batch(b, n, a) do
    %{
      "global_x" => Nx.broadcast(0.0, {b, Tensorizer.global_dim()}) |> Nx.as_type(:f32),
      "node_x" => Nx.broadcast(0.0, {b, n, Tensorizer.node_dim()}) |> Nx.as_type(:f32),
      "node_mask" => Nx.broadcast(1.0, {b, n}) |> Nx.as_type(:f32),
      "active_mask" => Nx.broadcast(1.0, {b, n}) |> Nx.as_type(:f32),
      "hand_mask" => Nx.broadcast(0.0, {b, n}) |> Nx.as_type(:f32),
      "gy_mask" => Nx.broadcast(0.0, {b, n}) |> Nx.as_type(:f32),
      "edge_u16" => Nx.broadcast(0, {b, n, n}) |> Nx.as_type(:u16),
      "act_x" => Nx.broadcast(0.0, {b, a, Tensorizer.act_dim()}) |> Nx.as_type(:f32),
      "act_mask" => Nx.broadcast(1.0, {b, a}) |> Nx.as_type(:f32),
      "src_idx" => Nx.broadcast(0, {b, a}) |> Nx.as_type(:s32),
      "src_valid" => Nx.broadcast(0.0, {b, a}) |> Nx.as_type(:f32),
      "dst_idx" => Nx.broadcast(0, {b, a}) |> Nx.as_type(:s32),
      "dst_valid" => Nx.broadcast(0.0, {b, a}) |> Nx.as_type(:f32)
    }
  end

  defp pack_f32_flat(nested, shape) do
    bin =
      nested
      |> List.flatten()
      |> Enum.map(&<<&1::float-32-native>>)
      |> IO.iodata_to_binary()

    Nx.from_binary(bin, :f32, backend: Nx.BinaryBackend) |> Nx.reshape(shape)
  end

  deftransformp(unwrap_prediction(out, true), do: out.prediction)
  deftransformp(unwrap_prediction(out, false), do: out)

  deftransformp advance_dropout_state(%Axon.ModelState{data: data, state: state})
                when is_map(state) and map_size(state) > 0 do
    Map.new(state, fn {layer, keys} ->
      layer_map = Map.fetch!(data, layer)

      updated_layer =
        Map.new(keys, fn
          "key" ->
            split = Nx.Random.split(Map.fetch!(layer_map, "key"))
            {"key", split[1]}

          other_k ->
            {other_k, Map.fetch!(layer_map, other_k)}
        end)

      {layer, updated_layer}
    end)
  end

  deftransformp(advance_dropout_state(_ms), do: %{})

  defp ensure_model_state(params, init_fn, dummy_inputs, seed, true) do
    if map_size(params.state || %{}) == 0 do
      _ = :rand.seed(:exsss, {seed, seed + 17, seed + 31})
      init_fn.(dummy_inputs, params) |> to_binary_backend()
    else
      params
    end
  end

  defp ensure_model_state(params, _init_fn, _dummy_inputs, _seed, false), do: params

  defp to_binary_backend(%Axon.ModelState{data: data} = ms),
    do: %{ms | data: to_binary_backend(data)}

  defp to_binary_backend(%Nx.Tensor{} = t), do: Nx.backend_copy(t, Nx.BinaryBackend)

  defp to_binary_backend(map) when is_map(map),
    do: Map.new(map, fn {k, v} -> {k, to_binary_backend(v)} end)

  defp to_binary_backend(other), do: other

  defp shuffle(list, rng) do
    {keyed, rng} =
      Enum.map_reduce(list, rng, fn x, r ->
        {k, r} = :rand.uniform_s(r)
        {{k, x}, r}
      end)

    {keyed |> Enum.sort_by(&elem(&1, 0)) |> Enum.map(&elem(&1, 1)), rng}
  end

  defp softmax(xs) do
    m = Enum.max(xs)
    es = Enum.map(xs, &:math.exp(&1 - m))
    s = Enum.sum(es)
    Enum.map(es, &(&1 / s))
  end

  defp sigmoid(x) do
    cx = max(-20.0, min(20.0, x))
    1.0 / (1.0 + :math.exp(-cx))
  end
end

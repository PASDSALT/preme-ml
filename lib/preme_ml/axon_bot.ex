defmodule PremeMl.AxonBot do
  @moduledoc """
  Rung 2 — Deep Neural Policy + Value Network built with `Axon`, `Polaris`, and `EXLA`:

    * **Value Network (`V(s)`):** Deep Residual MLP (`58 -> 192 -> ResBlock(192) -> 96 -> 1`)
      predicting win probability from public board + own hand state.
    * **Set-Context Policy Network (`pi(a_1..a_K | s)`):** Encodes all `K` candidate
      options simultaneously, applies masked mean+max Set-Context pooling so every
      option compares directly against competing options in the same decision, and
      trains via winner-weighted soft cross-entropy (KL distillation) from Jev/Gemini.
    * **Binary (`noul`) MLP:** 2-layer neural head for mulligan/may/buyback/kicker.
  """

  import Nx.Defn
  alias PremeMl.Features

  @max_k 16

  # --- Model Definitions ---

  def build_value_model(in_dim \\ Features.state_dim()) do
    inp = Axon.input("x", shape: {nil, in_dim})

    h0 =
      inp
      |> Axon.dense(192)
      |> Axon.layer_norm()
      |> Axon.activation(:silu)

    h1 =
      h0
      |> Axon.dense(192)
      |> Axon.layer_norm()
      |> Axon.activation(:silu)
      |> Axon.dense(192)
      |> Axon.layer_norm()

    Axon.add(h0, h1)
    |> Axon.activation(:silu)
    |> Axon.dense(96)
    |> Axon.layer_norm()
    |> Axon.activation(:silu)
    |> Axon.dense(1)
  end

  def build_policy_model(in_dim \\ Features.combined_dim(), max_k \\ @max_k) do
    x = Axon.input("x", shape: {nil, max_k, in_dim})
    mask = Axon.input("mask", shape: {nil, max_k})

    h =
      x
      |> Axon.dense(160)
      |> Axon.layer_norm()
      |> Axon.activation(:silu)
      |> Axon.dense(128)
      |> Axon.layer_norm()
      |> Axon.activation(:silu)

    # Set-Context layer: each option attends to masked mean & max across competing options
    ctx =
      Axon.layer(
        &set_context_concat/3,
        [h, mask],
        name: "set_context"
      )

    ctx
    |> Axon.dense(128)
    |> Axon.layer_norm()
    |> Axon.activation(:silu)
    |> Axon.dense(64)
    |> Axon.layer_norm()
    |> Axon.activation(:silu)
    |> Axon.dense(1)
    |> Axon.nx(fn t -> Nx.squeeze(t, axes: [-1]) end)
  end

  def build_noul_model(in_dim \\ Features.state_dim() + 8) do
    Axon.input("x", shape: {nil, in_dim})
    |> Axon.dense(64)
    |> Axon.layer_norm()
    |> Axon.activation(:silu)
    |> Axon.dense(32)
    |> Axon.activation(:silu)
    |> Axon.dense(1)
  end

  defnp set_context_concat(h, mask, _opts) do
    # h: {B, K, D}, mask: {B, K}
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

  # --- Training ---

  def train(ds, opts \\ []) do
    val_epochs = Keyword.get(opts, :value_epochs, 12)
    pol_epochs = Keyword.get(opts, :policy_epochs, 14)
    noul_epochs = Keyword.get(opts, :noul_epochs, 12)
    batch_size = Keyword.get(opts, :batch_size, 256)
    max_policy = Keyword.get(opts, :max_policy_decisions, 55_000)

    IO.puts("\n[Axon] Training Deep Residual Value Network (#{val_epochs} epochs)...")

    {val_params, val_scaler, val_metrics} =
      train_value(ds.value_train, ds.value_val, val_epochs, batch_size)

    IO.puts(
      "  Axon Value val: acc=#{Float.round(val_metrics.acc * 100, 2)}% | brier=#{Float.round(val_metrics.brier, 4)} | logloss=#{Float.round(val_metrics.logloss, 4)} (N=#{val_metrics.n})"
    )

    IO.puts("[Axon] Training Set-Context Policy Network (#{pol_epochs} epochs)...")
    pol_train = Enum.take(ds.policy_train, max_policy)

    {pol_params, pol_scaler, pol_metrics} =
      train_policy(pol_train, ds.policy_val, pol_epochs, batch_size)

    IO.puts(
      "  Axon Policy val: top1_match=#{Float.round(pol_metrics.top1 * 100, 2)}% | kl=#{Float.round(pol_metrics.kl, 4)} (N=#{pol_metrics.n} decisions)"
    )

    IO.puts("[Axon] Training Binary (noul) MLP (#{noul_epochs} epochs)...")

    {noul_params, noul_scaler, noul_metrics} =
      train_noul(ds.noul_train, ds.noul_val, noul_epochs, 128)

    IO.puts(
      "  Axon Noul val: acc=#{Float.round(noul_metrics.acc * 100, 2)}% | brier=#{Float.round(noul_metrics.brier, 4)} (N=#{noul_metrics.n})"
    )

    %{
      kind: :axon_v1,
      max_k: @max_k,
      value: %{params: val_params, scaler: val_scaler},
      policy: %{params: pol_params, scaler: pol_scaler},
      noul: %{params: noul_params, scaler: noul_scaler},
      metrics: %{value: val_metrics, policy: pol_metrics, noul: noul_metrics}
    }
  end

  def save!(bundle, path) do
    File.mkdir_p!(Path.dirname(path))
    portable = to_binary_backend(bundle)
    File.write!(path, :erlang.term_to_binary(portable, [:compressed]))
    :ok
  end

  def load!(path) do
    path |> File.read!() |> :erlang.binary_to_term() |> to_default_backend()
  end

  defp to_binary_backend(%Nx.Tensor{} = t), do: Nx.backend_copy(t, Nx.BinaryBackend)

  defp to_binary_backend(%Axon.ModelState{} = ms),
    do: %{ms | data: to_binary_backend(ms.data), state: to_binary_backend(ms.state)}

  defp to_binary_backend(m) when is_map(m),
    do: Map.new(m, fn {k, v} -> {k, to_binary_backend(v)} end)

  defp to_binary_backend(l) when is_list(l), do: Enum.map(l, &to_binary_backend/1)
  defp to_binary_backend(other), do: other

  defp to_default_backend(%Nx.Tensor{} = t), do: Nx.backend_transfer(t)

  defp to_default_backend(%Axon.ModelState{} = ms),
    do: %{ms | data: to_default_backend(ms.data), state: to_default_backend(ms.state)}

  defp to_default_backend(m) when is_map(m),
    do: Map.new(m, fn {k, v} -> {k, to_default_backend(v)} end)

  defp to_default_backend(l) when is_list(l), do: Enum.map(l, &to_default_backend/1)
  defp to_default_backend(other), do: other

  @doc """
  Compiles the three EXLA prediction functions once so live inference across
  games runs in <1ms per decision with zero recompilation.
  """
  def compile_runtime(bundle) do
    {_vi, val_pred} = Axon.build(build_value_model(), compiler: EXLA)

    {_pi, pol_pred} =
      Axon.build(build_policy_model(Features.combined_dim(), bundle.max_k), compiler: EXLA)

    {_ni, noul_pred} = Axon.build(build_noul_model(), compiler: EXLA)

    %{
      bundle: bundle,
      val_pred: val_pred,
      pol_pred: pol_pred,
      noul_pred: noul_pred
    }
  end

  @doc "Predicts win probability `P(win | proj, viewer_id)` in `(0, 1)`."
  def predict_value(%{bundle: %{value: v}, val_pred: pred_fn}, proj, viewer_id) do
    vec = Features.state_features(proj, viewer_id)

    x =
      standardize_vec(vec, v.scaler)
      |> Nx.tensor(type: :f32)
      |> Nx.reshape({1, Features.state_dim()})

    logit = pred_fn.(v.params, x) |> Nx.squeeze() |> Nx.to_number()
    sigmoid(logit)
  end

  @doc "Batched value evaluation for ISMCTS / Lookahead (static-padded to 16 for 1 EXLA compile!)."
  def predict_value_batch(%{bundle: %{value: v}, val_pred: pred_fn}, state_vecs)
      when is_list(state_vecs) do
    pad_to = 16
    zero = List.duplicate(0.0, Features.state_dim())

    state_vecs
    |> Enum.chunk_every(pad_to)
    |> Enum.flat_map(fn chunk ->
      k = length(chunk)
      xs = Enum.map(chunk, &standardize_vec(&1, v.scaler)) ++ List.duplicate(zero, pad_to - k)
      t = pack_2d_f32(xs, pad_to, Features.state_dim())

      pred_fn.(v.params, t)
      |> Nx.squeeze(axes: [-1])
      |> Nx.to_flat_list()
      |> Enum.take(k)
      |> Enum.map(&sigmoid/1)
    end)
  end

  @doc "Returns a `PremeAgents` `:local_scorer` function backed by the compiled Axon runtime."
  def scorer(runtime) do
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
              probs = score_choice(runtime, proj, viewer_id, kind, texts)
              {qk, %{"probabilities" => Enum.zip(keys, probs) |> Map.new()}}

            "noul" ->
              q_text = Map.get(q, "instructions", "")
              p = score_noul(runtime, proj, viewer_id, kind, q_text)
              {qk, %{"noul" => p}}

            "score" ->
              q_text = Map.get(q, "instructions", "")
              p = score_noul(runtime, proj, viewer_id, kind, q_text)
              {qk, %{"score" => PremeMl.prob_to_score(p)}}
          end
        end)

      {:ok, answers}
    end
  end

  def score_choice(
        %{bundle: %{policy: pm, max_k: max_k}, pol_pred: pred_fn},
        proj,
        viewer_id,
        kind,
        opt_texts
      ) do
    {_s_vec, rows} = Features.featurize_options(proj, viewer_id, kind, opt_texts)
    k = length(rows)

    if k <= max_k do
      {x_pad, m_pad} = pad_single_decision(rows, pm.scaler, max_k)

      logits =
        pred_fn.(pm.params, %{"x" => x_pad, "mask" => m_pad})
        |> Nx.squeeze(axes: [0])
        |> Nx.to_flat_list()
        |> Enum.take(k)

      softmax(logits)
    else
      # Chunked fallback if > max_k options (rare)
      logits =
        rows
        |> Enum.chunk_every(max_k)
        |> Enum.flat_map(fn chunk ->
          ck = length(chunk)
          {x_pad, m_pad} = pad_single_decision(chunk, pm.scaler, max_k)

          pred_fn.(pm.params, %{"x" => x_pad, "mask" => m_pad})
          |> Nx.squeeze(axes: [0])
          |> Nx.to_flat_list()
          |> Enum.take(ck)
        end)

      softmax(logits)
    end
  end

  def score_noul(%{bundle: %{noul: nm}, noul_pred: pred_fn}, proj, viewer_id, kind, q_text) do
    vec = Features.noul_features(proj, viewer_id, kind, q_text)
    x = standardize_vec(vec, nm.scaler) |> Nx.tensor(type: :f32) |> Nx.reshape({1, length(vec)})
    logit = pred_fn.(nm.params, x) |> Nx.squeeze() |> Nx.to_number()
    sigmoid(logit)
  end

  # --- Internal Training Loops (EXLA JIT-compiled) ---

  defp train_value(train_pairs, val_pairs, epochs, batch_size) do
    dim = Features.state_dim()
    n = length(train_pairs)
    nv = length(val_pairs)
    x_tr_raw = pack_2d_f32(Enum.map(train_pairs, &elem(&1, 0)), n, dim)
    y_tr = pack_2d_f32(Enum.map(train_pairs, &[elem(&1, 1)]), n, 1)
    x_va_raw = pack_2d_f32(Enum.map(val_pairs, &elem(&1, 0)), nv, dim)
    y_va = Enum.map(val_pairs, &elem(&1, 1))

    scaler = fit_scaler(x_tr_raw)
    x_tr = apply_scaler(x_tr_raw, scaler)
    x_va = apply_scaler(x_va_raw, scaler)

    model = build_value_model(dim)
    {init_fn, pred_fn} = Axon.build(model, compiler: EXLA)

    {opt_init, opt_update} = Polaris.Optimizers.adamw(learning_rate: 1.5e-3, decay: 3.0e-3)

    bs = min(batch_size, n)
    init_params = init_fn.(Nx.slice_along_axis(x_tr, 0, bs, axis: 0), Axon.ModelState.empty())
    opt_state = opt_init.(init_params)

    step_fn =
      EXLA.jit(fn params, opt_st, xb, yb ->
        {loss, grads} =
          Nx.Defn.value_and_grad(params, fn p ->
            logits = pred_fn.(p, xb)
            bce_with_logits(logits, yb)
          end)

        {updates, new_opt_st} = opt_update.(grads, opt_st, params)
        {Polaris.Updates.apply_updates(updates, params), new_opt_st, loss}
      end)

    num_batches = div(n, bs)

    {best_params, best_metrics} =
      Enum.reduce(1..epochs, {init_params, opt_state, init_params, %{logloss: 99.0}}, fn ep,
                                                                                         {params,
                                                                                          ost, bp,
                                                                                          bm} ->
        perm = pack_s32(Enum.shuffle(0..(n - 1)))
        x_shuf = Nx.take(x_tr, perm, axis: 0)
        y_shuf = Nx.take(y_tr, perm, axis: 0)

        {params, ost, loss_sum} =
          Enum.reduce(0..(num_batches - 1), {params, ost, 0.0}, fn b, {p, o, ls} ->
            start = b * bs
            xb = Nx.slice_along_axis(x_shuf, start, bs, axis: 0)
            yb = Nx.slice_along_axis(y_shuf, start, bs, axis: 0)
            {p2, o2, loss} = step_fn.(p, o, xb, yb)
            {p2, o2, ls + Nx.to_number(loss)}
          end)

        val_logits = pred_fn.(params, x_va) |> Nx.squeeze(axes: [-1]) |> Nx.to_flat_list()
        val_preds = Enum.zip(Enum.map(val_logits, &sigmoid/1), y_va)
        m = binary_metrics(val_preds)

        if rem(ep, 3) == 0 or ep == 1 or ep == epochs do
          IO.puts(
            "    [val ep #{ep}/#{epochs}] tr_loss=#{Float.round(loss_sum / max(num_batches, 1), 4)} | val_acc=#{Float.round(m.acc * 100, 2)}% | val_brier=#{Float.round(m.brier, 4)} | val_ll=#{Float.round(m.logloss, 4)}"
          )
        end

        if m.logloss < bm.logloss, do: {params, ost, params, m}, else: {params, ost, bp, bm}
      end)
      |> then(fn {_p, _o, bp, bm} -> {bp, bm} end)

    {best_params, scaler, best_metrics}
  end

  defp train_policy(train_decs, val_decs, epochs, batch_size) do
    tr_ok = Enum.filter(train_decs, &(length(&1.rows) <= @max_k))
    va_ok = Enum.filter(val_decs, &(length(&1.rows) <= @max_k))

    # Fit scaler on sample flattened training rows (binary-packed!)
    sample_list = tr_ok |> Enum.take(8_000) |> Enum.flat_map(& &1.rows)

    scaler =
      sample_list |> pack_2d_f32(length(sample_list), Features.combined_dim()) |> fit_scaler()

    IO.puts("    Binary-packing #{length(tr_ok)} train + #{length(va_ok)} val decisions...")
    {x_tr, m_tr, p_tr, w_tr} = pack_policy_decisions(tr_ok, scaler, @max_k)
    {x_va, m_va, p_va, _w_va} = pack_policy_decisions(va_ok, scaler, @max_k)

    model = build_policy_model(Features.combined_dim(), @max_k)
    {init_fn, pred_fn} = Axon.build(model, compiler: EXLA)

    {opt_init, opt_update} = Polaris.Optimizers.adamw(learning_rate: 1.5e-3, decay: 3.0e-3)

    n = elem(Nx.shape(x_tr), 0)
    bs = min(batch_size, n)

    init_in = %{
      "x" => Nx.slice_along_axis(x_tr, 0, bs, axis: 0),
      "mask" => Nx.slice_along_axis(m_tr, 0, bs, axis: 0)
    }

    init_params = init_fn.(init_in, Axon.ModelState.empty())
    opt_state = opt_init.(init_params)

    step_fn =
      EXLA.jit(fn params, opt_st, xb, mb, pb, wb ->
        {loss, grads} =
          Nx.Defn.value_and_grad(params, fn p ->
            logits = pred_fn.(p, %{"x" => xb, "mask" => mb})
            masked_soft_ce(logits, mb, pb, wb)
          end)

        {updates, new_opt_st} = opt_update.(grads, opt_st, params)
        {Polaris.Updates.apply_updates(updates, params), new_opt_st, loss}
      end)

    eval_fn =
      EXLA.jit(fn params, xb, mb, pb ->
        logits = pred_fn.(params, %{"x" => xb, "mask" => mb})
        eval_policy_batch(logits, mb, pb)
      end)

    num_batches = div(n, bs)

    {best_params, best_metrics} =
      Enum.reduce(
        1..epochs,
        {init_params, opt_state, init_params, %{kl: 99.0, top1: 0.0, n: length(va_ok)}},
        fn ep, {params, ost, bp, bm} ->
          perm = pack_s32(Enum.shuffle(0..(n - 1)))
          x_shuf = Nx.take(x_tr, perm, axis: 0)
          m_shuf = Nx.take(m_tr, perm, axis: 0)
          p_shuf = Nx.take(p_tr, perm, axis: 0)
          w_shuf = Nx.take(w_tr, perm, axis: 0)

          {params, ost, loss_sum} =
            Enum.reduce(0..(num_batches - 1), {params, ost, 0.0}, fn b, {p, o, ls} ->
              start = b * bs
              xb = Nx.slice_along_axis(x_shuf, start, bs, axis: 0)
              mb = Nx.slice_along_axis(m_shuf, start, bs, axis: 0)
              pb = Nx.slice_along_axis(p_shuf, start, bs, axis: 0)
              wb = Nx.slice_along_axis(w_shuf, start, bs, axis: 0)
              {p2, o2, loss} = step_fn.(p, o, xb, mb, pb, wb)
              {p2, o2, ls + Nx.to_number(loss)}
            end)

          {val_kl_t, val_top1_t} = eval_fn.(params, x_va, m_va, p_va)
          m = %{kl: Nx.to_number(val_kl_t), top1: Nx.to_number(val_top1_t), n: length(va_ok)}

          if rem(ep, 2) == 0 or ep == 1 or ep == epochs do
            IO.puts(
              "    [pol ep #{ep}/#{epochs}] tr_ce=#{Float.round(loss_sum / max(num_batches, 1), 4)} | val_top1=#{Float.round(m.top1 * 100, 2)}% | val_kl=#{Float.round(m.kl, 4)}"
            )
          end

          if m.kl < bm.kl, do: {params, ost, params, m}, else: {params, ost, bp, bm}
        end
      )
      |> then(fn {_p, _o, bp, bm} -> {bp, bm} end)

    {best_params, scaler, best_metrics}
  end

  defp train_noul(train_ns, val_ns, epochs, batch_size) do
    in_dim = length(hd(train_ns).vec)
    n = length(train_ns)
    nv = length(val_ns)
    x_tr_raw = pack_2d_f32(Enum.map(train_ns, & &1.vec), n, in_dim)
    y_tr = pack_2d_f32(Enum.map(train_ns, &[&1.prob]), n, 1)
    x_va_raw = pack_2d_f32(Enum.map(val_ns, & &1.vec), nv, in_dim)
    y_va = Enum.map(val_ns, &if(&1.prob >= 0.5, do: 1.0, else: 0.0))

    scaler = fit_scaler(x_tr_raw)
    x_tr = apply_scaler(x_tr_raw, scaler)
    x_va = apply_scaler(x_va_raw, scaler)

    model = build_noul_model(in_dim)
    {init_fn, pred_fn} = Axon.build(model, compiler: EXLA)

    {opt_init, opt_update} = Polaris.Optimizers.adamw(learning_rate: 2.0e-3, decay: 3.0e-3)
    bs = min(batch_size, n)
    init_params = init_fn.(Nx.slice_along_axis(x_tr, 0, bs, axis: 0), Axon.ModelState.empty())
    opt_state = opt_init.(init_params)

    step_fn =
      EXLA.jit(fn params, opt_st, xb, yb ->
        {loss, grads} =
          Nx.Defn.value_and_grad(params, fn p ->
            logits = pred_fn.(p, xb)
            bce_with_logits(logits, yb)
          end)

        {updates, new_opt_st} = opt_update.(grads, opt_st, params)
        {Polaris.Updates.apply_updates(updates, params), new_opt_st, loss}
      end)

    num_batches = div(n, bs)

    {best_params, best_metrics} =
      Enum.reduce(1..epochs, {init_params, opt_state, init_params, %{logloss: 99.0}}, fn _ep,
                                                                                         {params,
                                                                                          ost, bp,
                                                                                          bm} ->
        perm = pack_s32(Enum.shuffle(0..(n - 1)))
        x_shuf = Nx.take(x_tr, perm, axis: 0)
        y_shuf = Nx.take(y_tr, perm, axis: 0)

        {params, ost} =
          Enum.reduce(0..(num_batches - 1), {params, ost}, fn b, {p, o} ->
            start = b * bs

            {p2, o2, _} =
              step_fn.(
                p,
                o,
                Nx.slice_along_axis(x_shuf, start, bs, axis: 0),
                Nx.slice_along_axis(y_shuf, start, bs, axis: 0)
              )

            {p2, o2}
          end)

        val_logits = pred_fn.(params, x_va) |> Nx.squeeze(axes: [-1]) |> Nx.to_flat_list()
        m = binary_metrics(Enum.zip(Enum.map(val_logits, &sigmoid/1), y_va))
        if m.logloss < bm.logloss, do: {params, ost, params, m}, else: {params, ost, bp, bm}
      end)
      |> then(fn {_p, _o, bp, bm} -> {bp, bm} end)

    {best_params, scaler, best_metrics}
  end

  # --- Defn Loss & Metric Kernels ---

  defnp bce_with_logits(logits, targets) do
    # Numerically stable BCE with logits: max(z, 0) - z*y + log(1 + exp(-|z|))
    pos = Nx.max(logits, 0.0)
    loss = pos - logits * targets + Nx.log1p(Nx.exp(-Nx.abs(logits)))
    Nx.mean(loss)
  end

  defnp masked_soft_ce(logits, mask, target_probs, weights) do
    # Mask invalid slots with -1e9
    masked_logits = Nx.select(mask > 0.5, logits, -1.0e9)
    max_l = Nx.reduce_max(masked_logits, axes: [-1], keep_axes: true)
    shifted = masked_logits - max_l

    log_z =
      Nx.log(Nx.sum(Nx.select(mask > 0.5, Nx.exp(shifted), 0.0), axes: [-1], keep_axes: true))

    log_probs = shifted - log_z

    ce_per_dec = -Nx.sum(Nx.select(mask > 0.5, target_probs * log_probs, 0.0), axes: [-1])
    Nx.sum(ce_per_dec * weights) / Nx.max(Nx.sum(weights), 1.0)
  end

  defnp eval_policy_batch(logits, mask, target_probs) do
    masked_logits = Nx.select(mask > 0.5, logits, -1.0e9)
    max_l = Nx.reduce_max(masked_logits, axes: [-1], keep_axes: true)
    shifted = masked_logits - max_l

    log_z =
      Nx.log(Nx.sum(Nx.select(mask > 0.5, Nx.exp(shifted), 0.0), axes: [-1], keep_axes: true))

    log_probs = shifted - log_z

    safe_tp = Nx.max(target_probs, 1.0e-7)

    kl_terms =
      Nx.select(
        mask > 0.5 and target_probs > 1.0e-7,
        target_probs * (Nx.log(safe_tp) - log_probs),
        0.0
      )

    mean_kl = Nx.mean(Nx.sum(kl_terms, axes: [-1]))

    pred_top = Nx.argmax(masked_logits, axis: -1)
    true_top = Nx.argmax(Nx.select(mask > 0.5, target_probs, -1.0), axis: -1)
    top1 = Nx.mean(Nx.equal(pred_top, true_top))
    {mean_kl, top1}
  end

  # --- Packing & Scaling Helpers ---

  defp fit_scaler(x_tensor) do
    mean = Nx.mean(x_tensor, axes: [0])
    var = Nx.variance(x_tensor, axes: [0])
    std = Nx.sqrt(Nx.add(var, 1.0e-6))

    %{
      mean: Nx.to_flat_list(mean),
      std: Nx.to_flat_list(std) |> Enum.map(&if abs(&1) < 1.0e-5, do: 1.0, else: &1)
    }
  end

  defp apply_scaler(x_tensor, %{mean: m, std: s}) do
    mt = Nx.tensor(m, type: :f32)
    st = Nx.tensor(s, type: :f32)
    Nx.divide(Nx.subtract(x_tensor, mt), st)
  end

  defp standardize_vec(vec, %{mean: m, std: s}) do
    std_loop(vec, m, s)
  end

  defp std_loop([], _, _), do: []
  defp std_loop([x | xr], [m | mr], [s | sr]), do: [(x - m) / s | std_loop(xr, mr, sr)]

  defp pack_2d_f32(rows, n, d) do
    bin =
      rows
      |> Enum.map(fn row -> for v <- row, into: <<>>, do: <<v::float-native-32>> end)
      |> IO.iodata_to_binary()

    Nx.from_binary(bin, :f32) |> Nx.reshape({n, d})
  end

  defp pack_s32(ints) do
    bin = for i <- ints, into: <<>>, do: <<i::signed-native-32>>
    Nx.from_binary(bin, :s32)
  end

  defp pack_policy_decisions(decs, scaler, max_k) do
    dim = Features.combined_dim()
    n = length(decs)
    zero_row_bin = :binary.copy(<<0.0::float-native-32>>, dim)
    means = scaler.mean
    stds = scaler.std

    {x_iodata, m_iodata, p_iodata, w_iodata} =
      Enum.reduce(decs, {[], [], [], []}, fn dec, {xa, ma, pa, wa} ->
        k = length(dec.rows)
        pad_n = max_k - k

        rows_bin =
          Enum.map(dec.rows, fn row ->
            std_row_to_bin(row, means, stds)
          end)

        pad_rows_bin = if pad_n > 0, do: :binary.copy(zero_row_bin, pad_n), else: <<>>

        mask_bin =
          :binary.copy(<<1.0::float-native-32>>, k) <>
            :binary.copy(<<0.0::float-native-32>>, pad_n)

        prob_bin =
          for(pr <- dec.probs, into: <<>>, do: <<pr::float-native-32>>) <>
            :binary.copy(<<0.0::float-native-32>>, pad_n)

        w = if dec.won?, do: 1.25, else: 0.85

        {[[rows_bin, pad_rows_bin] | xa], [mask_bin | ma], [prob_bin | pa],
         [<<w::float-native-32>> | wa]}
      end)

    x_t =
      x_iodata
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32)
      |> Nx.reshape({n, max_k, dim})

    m_t =
      m_iodata
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32)
      |> Nx.reshape({n, max_k})

    p_t =
      p_iodata
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32)
      |> Nx.reshape({n, max_k})

    w_t = w_iodata |> Enum.reverse() |> IO.iodata_to_binary() |> Nx.from_binary(:f32)
    {x_t, m_t, p_t, w_t}
  end

  defp std_row_to_bin(row, means, stds) do
    std_bin_loop(row, means, stds, <<>>)
  end

  defp std_bin_loop([], _, _, acc), do: acc

  defp std_bin_loop([x | xr], [m | mr], [s | sr], acc) do
    v = (x - m) / s
    std_bin_loop(xr, mr, sr, <<acc::binary, v::float-native-32>>)
  end

  defp pad_single_decision(rows, scaler, max_k) do
    dim = Features.combined_dim()
    k = length(rows)
    pad_n = max_k - k
    zero_row = List.duplicate(0.0, dim)
    std_rows = Enum.map(rows, &standardize_vec(&1, scaler))
    x = [std_rows ++ List.duplicate(zero_row, pad_n)] |> Nx.tensor(type: :f32)
    m = [List.duplicate(1.0, k) ++ List.duplicate(0.0, pad_n)] |> Nx.tensor(type: :f32)
    {x, m}
  end

  defp binary_metrics(pairs) do
    n = length(pairs)

    if n == 0 do
      %{acc: 0.0, brier: 0.0, logloss: 0.0, n: 0}
    else
      {a, b, l} =
        Enum.reduce(pairs, {0, 0.0, 0.0}, fn {p, y}, {aa, bb, ll} ->
          pc = p |> max(1.0e-6) |> min(1.0 - 1.0e-6)
          hit = if (pc >= 0.5 and y >= 0.5) or (pc < 0.5 and y < 0.5), do: 1, else: 0

          {aa + hit, bb + (pc - y) * (pc - y),
           ll - (y * :math.log(pc) + (1.0 - y) * :math.log(1.0 - pc))}
        end)

      %{acc: a / n, brier: b / n, logloss: l / n, n: n}
    end
  end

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
end

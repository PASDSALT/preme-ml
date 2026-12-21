defmodule PremeMl.NativeNN.Runtime do
  @moduledoc """
  Compiled EXLA inference runtime for `PremeMl.NativeNN.Model` bundles.

  Features:
    * Compiles once and evaluates any power-of-2 `(N_bucket, A_bucket)` shape
      using fixed batch buckets (`B in [1, 8, 32]`) to prevent XLA compilation
      explosion during Search and parallel Self-Play.
    * Uses a dedicated Value-only compiled graph (sharing the exact trunk params)
      for fast batched leaf evaluation in Search (`predict_values_batch/2`).
    * Automatically chunks action scoring when `length(req.actions) > 64` so
      `PremeMl.Native.select/3` never crashes on large `:choose_x` or token boards.
  """

  alias PremeMl.Native
  alias PremeMl.NativeNN.{BatchServer, Model, Tensorizer}

  @batch_buckets [1, 8, 32]

  defstruct [:bundle, :value_bundle, :pv_predict, :val_predict, :cfg, :val_cfg, :batch_server]

  @doc """
  Compiles a trained `bundle` (`%{params, cfg, ...}`) into a fast EXLA runtime.

  Options:
    * `:compiler` — Nx compiler (default `EXLA`)
    * `:value_bundle` — optional dedicated Value bundle trained via
      `Trainer.train_value/3`. When present, all Value evaluations (both
      `predict_value/3`, `predict_values_batch/3`, and the value component of
      `predict_policy_and_value/2`) use `value_bundle`'s own weights, architecture
      config, and calibrated `value_temp` without touching Policy logits.
  """
  def compile(bundle, opts \\ []) do
    cfg = bundle.cfg
    value_bundle = Keyword.get(opts, :value_bundle)
    val_cfg = if value_bundle, do: value_bundle.cfg, else: cfg
    compiler = Keyword.get(opts, :compiler, EXLA)

    pv_model = Model.build_policy_value_model(preset: cfg)
    val_model = Model.build_value_model(preset: val_cfg)

    {_pv_init, pv_predict} = Axon.build(pv_model, compiler: compiler)
    {_val_init, val_predict} = Axon.build(val_model, compiler: compiler)

    %__MODULE__{
      bundle: bundle,
      value_bundle: value_bundle,
      pv_predict: pv_predict,
      val_predict: val_predict,
      cfg: cfg,
      val_cfg: val_cfg,
      batch_server: nil
    }
  end

  @doc false
  def value_params(%__MODULE__{value_bundle: %{params: p}}), do: p
  def value_params(%__MODULE__{bundle: %{params: p}}), do: p

  @doc false
  def value_temp(%__MODULE__{value_bundle: vb, bundle: b}) do
    src = vb || b

    case Map.get(src, :value_temp) do
      t when is_number(t) and t > 0 -> t * 1.0
      _ -> 1.0
    end
  end

  @doc """
  Returns a scorer function `fn req -> [logit, ...] end` compatible with
  `PremeMl.Native.seat/2`.
  """
  def scorer(%__MODULE__{} = rt, opts \\ []) do
    temp = max(Keyword.get(opts, :temperature, 1.0) * 1.0, 1.0e-3)
    explore_eps = Keyword.get(opts, :dirichlet_eps, 0.0)
    explore_max_turn = Keyword.get(opts, :explore_max_turn, 10)
    rng_key = Keyword.get(opts, :rng_key)

    fn req ->
      logits = predict_logits(rt, req)

      if explore_eps > 0.0 and (req.state[:turn] || 99) <= explore_max_turn and length(logits) > 1 do
        add_exploration_noise(logits, temp, explore_eps, rng_key, req)
      else
        if temp != 1.0, do: Enum.map(logits, &(&1 / temp)), else: logits
      end
    end
  end

  @doc """
  Returns a `PremeMl.Native.seat/2` tuple backed by this compiled runtime.
  """
  def seat(%__MODULE__{} = rt, opts \\ []) do
    {scorer_opts, seat_opts} =
      Keyword.split(opts, [:temperature, :dirichlet_eps, :explore_max_turn, :rng_key])

    Native.seat(scorer(rt, scorer_opts), seat_opts)
  end

  @doc """
  Scores a single `Native` request, returning a list of `f32` logits of exact
  length `length(req.actions)` (automatically chunking if `length(actions) > 64`).
  """
  def predict_logits(%__MODULE__{} = rt, req) do
    {logits, _val} = do_predict_pv(rt, req, false)
    logits
  end

  @doc """
  Returns `{logits_list, win_probability_float}` for a single `Native` request.
  """
  def predict_policy_and_value(%__MODULE__{} = rt, req) do
    do_predict_pv(rt, req, true)
  end

  defp do_predict_pv(%__MODULE__{} = rt, req, need_value?) do
    n_acts = length(req.actions)
    max_a = List.last(Tensorizer.action_buckets())

    cond do
      n_acts == 0 ->
        val = if need_value?, do: predict_value(rt, req.state, kind: req.kind), else: nil
        {[], val}

      n_acts <= max_a ->
        enc = Tensorizer.encode_request(req)
        eval_single_pv_enc(rt, enc, n_acts, need_value?)

      true ->
        # Chunk >64 actions cleanly in slices of 64 so length(logits) == length(req.actions)
        n_bucket = Tensorizer.node_bucket(map_size(req.state.nodes) + 3)

        {chunks, first_v} =
          0..(n_acts - 1)//max_a
          |> Enum.map_reduce(nil, fn offset, acc_v ->
            len = min(max_a, n_acts - offset)

            enc =
              Tensorizer.encode_request(req,
                n_bucket: n_bucket,
                a_bucket: max_a,
                action_slice: {offset, len}
              )

            {chunk_logits, chunk_v} =
              eval_single_pv_enc(rt, enc, len, need_value? and offset == 0)

            {chunk_logits, if(is_nil(chunk_v), do: acc_v, else: chunk_v)}
          end)

        {List.flatten(chunks), first_v}
    end
  end

  defp eval_single_pv_enc(%__MODULE__{batch_server: pid}, enc, n_acts, need_value?)
       when is_pid(pid) do
    BatchServer.eval_pv(pid, enc, n_acts, need_value?)
  end

  defp eval_single_pv_enc(%__MODULE__{} = rt, enc, n_acts, need_value?) do
    inputs = Tensorizer.batch_policy_examples([enc], pad_to: 1)
    %{policy_logits: p_t, value_logit: v_t} = rt.pv_predict.(rt.bundle.params, inputs)

    logits =
      p_t
      |> Nx.backend_copy(Nx.BinaryBackend)
      |> Nx.slice([0, 0], [1, n_acts])
      |> Nx.to_flat_list()

    val_p =
      cond do
        not need_value? ->
          nil

        rt.value_bundle != nil ->
          val_inputs = Tensorizer.batch_value_examples([enc], pad_to: 1)
          vt_t = rt.val_predict.(value_params(rt), val_inputs)
          v_logit = vt_t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list() |> hd()
          sigmoid(v_logit / value_temp(rt))

        true ->
          v_logit = v_t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.to_flat_list() |> hd()
          sigmoid(v_logit / value_temp(rt))
      end

    {logits, val_p}
  end

  @doc """
  Evaluates a single `Native.State` (returning win probability `0.0..1.0` for `state.viewer`).
  """
  def predict_value(%__MODULE__{} = rt, state, opts \\ []) do
    [p] = predict_values_batch(rt, [state], opts)
    p
  end

  @doc """
  Batched Value evaluation for a list of `Native.State` maps using the standalone
  Value-only graph and fixed batch buckets (`[1, 8, 32]`) for minimal XLA recompilation.
  """
  def predict_values_batch(rt, states, opts \\ [])
  def predict_values_batch(%__MODULE__{} = _rt, [], _opts), do: []

  def predict_values_batch(%__MODULE__{batch_server: pid}, states, opts)
      when is_pid(pid) and is_list(states) do
    encs = Enum.map(states, &Tensorizer.encode_state(&1, opts))
    BatchServer.eval_values(pid, encs)
  end

  def predict_values_batch(%__MODULE__{} = rt, states, opts) when is_list(states) do
    indexed =
      states
      |> Enum.with_index()
      |> Enum.map(fn {s, idx} -> {idx, Tensorizer.encode_state(s, opts)} end)

    results =
      indexed
      |> Enum.group_by(fn {_idx, enc} -> enc.n_bucket end)
      |> Enum.flat_map(fn {_nb, group} ->
        eval_value_group(rt, group)
      end)
      |> Map.new()

    for idx <- 0..(length(states) - 1), do: Map.fetch!(results, idx)
  end

  defp eval_value_group(rt, group) do
    max_b = List.last(@batch_buckets)
    params = value_params(rt)
    vt = value_temp(rt)

    group
    |> Enum.chunk_every(max_b)
    |> Enum.flat_map(fn chunk ->
      real_b = length(chunk)
      pad_b = Enum.find(@batch_buckets, max_b, &(&1 >= real_b))
      encs = Enum.map(chunk, &elem(&1, 1))
      inputs = Tensorizer.batch_value_examples(encs, pad_to: pad_b)
      v_t = rt.val_predict.(params, inputs)

      vals =
        v_t
        |> Nx.backend_copy(Nx.BinaryBackend)
        |> Nx.to_flat_list()
        |> Enum.take(real_b)
        |> Enum.map(&sigmoid(&1 / vt))

      Enum.zip(Enum.map(chunk, &elem(&1, 0)), vals)
    end)
  end

  defp sigmoid(x) when is_number(x) do
    cx = max(-20.0, min(20.0, x))
    1.0 / (1.0 + :math.exp(-cx))
  end

  defp add_exploration_noise(logits, temp, eps, rng_key, req) do
    # Per-decision deterministic seed so noise varies across turns/steps within a game
    # while remaining reproducible for a fixed rng_key.
    seed =
      case rng_key do
        nil ->
          :erlang.phash2({System.monotonic_time(), req.state[:turn], req.kind, logits})

        k ->
          :erlang.phash2(
            {k, req.state[:turn], req.state[:phase], req.state[:step], req.kind, req.source,
             req.assigned, length(logits), Enum.take(logits, 4)}
          )
      end

    {noisy, _} =
      Enum.map_reduce(logits, :rand.seed_s(:exsss, seed), fn l, rng ->
        {u, rng} = :rand.uniform_s(rng)
        gumbel = -:math.log(-:math.log(max(1.0e-7, min(1.0 - 1.0e-7, u))))
        {l / max(temp, 1.0e-3) + eps * gumbel, rng}
      end)

    noisy
  end
end

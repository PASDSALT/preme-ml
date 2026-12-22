defmodule PremeMl.BumblebeeBot do
  @moduledoc """
  Rung 3 — Local Pretrained Transformer ("Mini-Jev") built with `Bumblebee`,
  `Axon`, `Polaris`, and `EXLA`.

  Loads `sentence-transformers/all-MiniLM-L6-v2` (384-dim L2-normalized BERT
  embeddings) locally via `Bumblebee.Text.text_embedding/3` to encode raw
  `ModelContext` board observations and raw candidate option texts (including
  unseen card rules text!), then scores all `K` options jointly through a
  Set-Context `Axon` cross-option network trained via soft KL distillation from
  Jev/Gemini probability distributions.

  Supports both:
    * `:hybrid` — fuses `Bumblebee` text embeddings (`obs` + `option` + cosine
      similarity) with structured numerical `PremeMl.Features`
    * `:text_only` — pure text-driven local mini-Jev using ONLY `Bumblebee`
      embeddings of the observation and option strings (zero manual features!)
  """

  import Nx.Defn
  alias PremeMl.Features

  @default_repo "sentence-transformers/all-MiniLM-L6-v2"
  @emb_dim 384
  @max_k 16

  @doc """
  Loads the HuggingFace transformer model and tokenizer via `Bumblebee` and
  compiles an `EXLA` `Nx.Serving` for fast batched text embedding.
  """
  def load_encoder(opts \\ []) do
    repo = Keyword.get(opts, :repo, @default_repo)
    batch_size = Keyword.get(opts, :batch_size, 32)
    seq_len = Keyword.get(opts, :sequence_length, 96)

    offline? = Keyword.get(opts, :offline, true)
    {:ok, model_info} = Bumblebee.load_model({:hf, repo, offline: offline?})
    {:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, repo, offline: offline?})

    serving =
      Bumblebee.Text.text_embedding(model_info, tokenizer,
        output_attribute: :hidden_state,
        output_pool: :mean_pooling,
        embedding_processor: :l2_norm,
        compile: [batch_size: batch_size, sequence_length: seq_len],
        defn_options: [compiler: EXLA]
      )

    cache = :ets.new(:preme_ml_bb_cache, [:set, :public, {:read_concurrency, true}])
    %{repo: repo, serving: serving, batch_size: batch_size, cache: cache}
  end

  @doc """
  Batch-encodes a list of strings using the compiled `Bumblebee` serving,
  with ETS memoization on object-ID-stripped text for ultra-fast repeated lookups.
  """
  def encode_texts(%{serving: serving, batch_size: bs, cache: cache}, texts)
      when is_list(texts) do
    normed = Enum.map(texts, &normalize_text/1)

    missing =
      normed
      |> Enum.uniq()
      |> Enum.reject(&(:ets.lookup(cache, &1) != []))

    if missing != [] do
      missing
      |> Enum.chunk_every(bs)
      |> Enum.each(fn chunk ->
        outputs = Nx.Serving.run(serving, chunk)

        Enum.zip(chunk, outputs)
        |> Enum.each(fn {txt, %{embedding: emb}} ->
          vec = Nx.to_flat_list(emb)
          :ets.insert(cache, {txt, vec})
        end)
      end)
    end

    Enum.map(normed, fn txt ->
      [{^txt, vec}] = :ets.lookup(cache, txt)
      vec
    end)
  end

  def normalize_text(txt, max_chars \\ 320)

  def normalize_text(txt, max_chars) when is_binary(txt) do
    txt
    |> String.replace(~r/\[#\d+\]\s*/, "")
    |> String.replace(~r/\s+/, " ")
    |> String.trim()
    |> String.slice(0, max_chars)
  end

  def normalize_text(_, _), do: ""

  @doc """
  Extracts a compact observation string for `all-MiniLM-L6-v2` encoding.

    * `:role` (default, strongest in live A/B): keeps the matchup archetype &
      role header (`320` chars) so `obs_emb` acts as a zero-noise, ETS-cached
      archetype-role conditioning vector while `struct_x` carries exact
      numerical board/combat state.
    * `:live_state`: skips deck headers and packs live Turn/Phase/Stack/Board
      text (`480` chars) — useful for ablations.
  """
  def compact_obs(obs, mode \\ :role)

  def compact_obs(obs, :role) when is_binary(obs) do
    obs
    |> String.split("YOUR DECKLIST:", parts: 2)
    |> hd()
    |> normalize_text(320)
  end

  def compact_obs(obs, :live_state) when is_binary(obs) do
    live =
      case String.split(obs, "GAME STATE |", parts: 2) do
        [_, rest] -> "GAME STATE |" <> rest
        _ -> obs
      end

    live =
      live
      |> String.split("YOUR DECKLIST:", parts: 2)
      |> hd()
      |> String.split("GRAVEYARDS:", parts: 2)
      |> hd()

    {lines, _sec} =
      live
      |> String.split("\n")
      |> Enum.reduce({[], :header}, fn raw_line, {acc, sec} ->
        line = String.trim(raw_line)

        cond do
          line == "" ->
            {acc, sec}

          String.starts_with?(line, "STACK") ->
            {[line | acc], :stack}

          String.starts_with?(line, "COMBAT") ->
            {[line | acc], :combat}

          String.starts_with?(line, "BATTLEFIELD") ->
            {["BF:" | acc], :bf}

          String.starts_with?(line, "YOUR HAND") ->
            {["HAND:" | acc], :hand}

          String.starts_with?(line, "PLAYERS") ->
            {acc, :players}

          sec == :header ->
            clean =
              line
              |> String.replace(~r/^GAME STATE \| You: seat\d \| /, "")
              |> String.replace(~r/ \| Active: seat\d \| Priority: "seat\d"/, "")
              |> String.replace(~r/\s+/, " ")

            {[clean | acc], sec}

          sec == :stack or sec == :combat or sec == :players ->
            clean =
              line
              |> String.replace(~r/\[#\d+\]\s*/, "")
              |> String.replace(~r/\s+/, " ")
              |> String.slice(0, 150)

            {[clean | acc], sec}

          sec in [:bf, :hand] ->
            short =
              line
              |> String.split(" — ", parts: 2)
              |> hd()
              |> String.replace(~r/\[#\d+\]\s*/, "")
              |> String.replace(~r/\s+/, " ")
              |> String.trim()

            if String.starts_with?(short, "Lands:") or
                 (String.contains?(short, "land)") and not String.contains?(short, "creature")) do
              {acc, sec}
            else
              {[short | acc], sec}
            end

          true ->
            {acc, sec}
        end
      end)

    lines
    |> Enum.reverse()
    |> Enum.join(" | ")
    |> normalize_text(480)
  end

  def compact_obs(_, _), do: ""

  # --- Model Definition ---

  def build_model(mode \\ :hybrid, max_k \\ @max_k) do
    obs_e = Axon.input("obs_emb", shape: {nil, @emb_dim})
    opt_e = Axon.input("opt_emb", shape: {nil, max_k, @emb_dim})
    mask = Axon.input("mask", shape: {nil, max_k})

    # Project 384-dim Bumblebee embeddings into compact semantic space
    obs_p =
      obs_e
      |> Axon.dense(48)
      |> Axon.layer_norm()
      |> Axon.activation(:silu)

    opt_p =
      opt_e
      |> Axon.dense(64)
      |> Axon.layer_norm()
      |> Axon.activation(:silu)

    # Cosine similarity + option embedding + broadcast obs interaction
    text_fused =
      Axon.layer(
        &fuse_text_embeddings/5,
        [obs_e, opt_e, obs_p, opt_p],
        name: "text_fusion"
      )

    h =
      case mode do
        :hybrid ->
          struct_x = Axon.input("struct_x", shape: {nil, max_k, Features.combined_dim()})

          struct_p =
            struct_x
            |> Axon.dense(96)
            |> Axon.layer_norm()
            |> Axon.activation(:silu)

          Axon.concatenate([text_fused, struct_p], axis: -1)
          |> Axon.dense(128)
          |> Axon.layer_norm()
          |> Axon.activation(:silu)

        :text_only ->
          text_fused
          |> Axon.dense(128)
          |> Axon.layer_norm()
          |> Axon.activation(:silu)
      end

    # Set-Context cross-option pooling
    Axon.layer(&set_context_concat/3, [h, mask], name: "bb_set_context")
    |> Axon.dense(96)
    |> Axon.layer_norm()
    |> Axon.activation(:silu)
    |> Axon.dense(48)
    |> Axon.activation(:silu)
    |> Axon.dense(1)
    |> Axon.nx(fn t -> Nx.squeeze(t, axes: [-1]) end)
  end

  defnp fuse_text_embeddings(obs_e, opt_e, obs_p, opt_p, _opts) do
    # obs_e: {B, 384}, opt_e: {B, K, 384} -> cosine sim {B, K, 1} (both L2-normed!)
    {b, k, _} = Nx.shape(opt_e)
    obs_e_3 = Nx.broadcast(Nx.new_axis(obs_e, 1), {b, k, Nx.axis_size(obs_e, 1)})
    cos_sim = Nx.sum(obs_e_3 * opt_e, axes: [-1], keep_axes: true)

    obs_p_3 = Nx.broadcast(Nx.new_axis(obs_p, 1), {b, k, Nx.axis_size(obs_p, 1)})
    Nx.concatenate([opt_p, obs_p_3, cos_sim], axis: -1)
  end

  defnp set_context_concat(h, mask, _opts) do
    m3 = Nx.new_axis(mask, -1)
    denom = Nx.max(Nx.sum(m3, axes: [1], keep_axes: true), 1.0)
    mean_h = Nx.sum(h * m3, axes: [1], keep_axes: true) / denom

    neg_inf = Nx.broadcast(-1.0e9, Nx.shape(h))
    masked = Nx.select(Nx.broadcast(m3 > 0.5, Nx.shape(h)), h, neg_inf)
    max_h = Nx.reduce_max(masked, axes: [1], keep_axes: true)

    Nx.concatenate([h, h - Nx.broadcast(mean_h, Nx.shape(h)), Nx.broadcast(max_h, Nx.shape(h))],
      axis: -1
    )
  end

  # --- Training ---

  @doc """
  Pre-encodes all unique observations and options in `text_ds` via `Bumblebee`,
  then trains the Set-Context scoring head (`:hybrid` or `:text_only`).
  """
  def train(encoder, text_ds, opts \\ []) do
    mode = Keyword.get(opts, :mode, :hybrid)
    epochs = Keyword.get(opts, :epochs, 12)
    batch_size = Keyword.get(opts, :batch_size, 128)
    max_train = Keyword.get(opts, :max_train, 5_000)
    lr = Keyword.get(opts, :learning_rate, 1.5e-3)
    decay = Keyword.get(opts, :decay, 4.0e-3)
    vocab_cache_path = Keyword.get(opts, :vocab_cache_path)
    init_bundle = Keyword.get(opts, :init_bundle)

    tr_decs =
      text_ds.text_train |> Enum.filter(&(length(&1.opt_texts) <= @max_k)) |> Enum.take(max_train)

    va_decs = text_ds.text_val |> Enum.filter(&(length(&1.opt_texts) <= @max_k))

    IO.puts(
      "\n[Bumblebee #{mode}] Pre-encoding unique obs & option texts with #{encoder.repo} (#{length(tr_decs)} train / #{length(va_decs)} val)..."
    )

    t0 = System.monotonic_time(:millisecond)

    if vocab_cache_path && File.exists?(vocab_cache_path) do
      cached_map = vocab_cache_path |> File.read!() |> :erlang.binary_to_term()
      Enum.each(cached_map, fn {txt, vec} -> :ets.insert(encoder.cache, {txt, vec}) end)
      IO.puts("  Loaded #{map_size(cached_map)} cached text embeddings from #{vocab_cache_path}")
    end

    all_decs = tr_decs ++ va_decs
    all_texts = Enum.flat_map(all_decs, fn d -> [compact_obs(d.obs) | d.opt_texts] end)
    _ = encode_texts(encoder, all_texts)

    if vocab_cache_path do
      File.mkdir_p!(Path.dirname(vocab_cache_path))
      cache_map = :ets.tab2list(encoder.cache) |> Map.new()
      File.write!(vocab_cache_path, :erlang.term_to_binary(cache_map))
    end

    IO.puts(
      "  Encoded #{:ets.info(encoder.cache, :size)} unique texts in #{System.monotonic_time(:millisecond) - t0}ms"
    )

    struct_scaler =
      cond do
        mode != :hybrid ->
          nil

        init_bundle && init_bundle.struct_scaler ->
          init_bundle.struct_scaler

        true ->
          tr_decs
          |> Enum.take(8_000)
          |> Enum.flat_map(& &1.rows)
          |> Nx.tensor(type: :f32)
          |> fit_scaler()
      end

    {tr_in, tr_p, tr_w} = pack_decisions(encoder, tr_decs, mode, struct_scaler, @max_k)
    {va_in, va_p, _va_w} = pack_decisions(encoder, va_decs, mode, struct_scaler, @max_k)

    model = build_model(mode, @max_k)
    {init_fn, pred_fn} = Axon.build(model, compiler: EXLA)

    n = length(tr_decs)
    bs = min(batch_size, n)
    num_batches = div(n, bs)
    total_steps = max(epochs * num_batches, 1)
    lr_sched = Polaris.Schedules.cosine_decay(lr, decay_steps: total_steps, alpha: 0.08)
    {opt_init, opt_update} = Polaris.Optimizers.adamw(learning_rate: lr_sched, decay: decay)

    init_params =
      if init_bundle && init_bundle.params do
        init_bundle.params
      else
        init_batch = gather_inputs(tr_in, Enum.to_list(0..(bs - 1)))
        init_fn.(init_batch, Axon.ModelState.empty())
      end

    opt_state = opt_init.(init_params)

    step_fn =
      EXLA.jit(fn params, ost, inputs, pb, wb ->
        {loss, grads} =
          Nx.Defn.value_and_grad(params, fn p ->
            logits = pred_fn.(p, inputs)
            masked_soft_ce(logits, inputs["mask"], pb, wb)
          end)

        {updates, new_ost} = opt_update.(grads, ost, params)
        {Polaris.Updates.apply_updates(updates, params), new_ost, loss}
      end)

    eval_fn =
      EXLA.jit(fn params, inputs, pb ->
        logits = pred_fn.(params, inputs)
        eval_policy_batch(logits, inputs["mask"], pb)
      end)

    nv = length(va_decs)
    val_bs = 256

    {best_params, best_metrics} =
      Enum.reduce(
        1..epochs,
        {init_params, opt_state, init_params, %{kl: 99.0, top1: 0.0, n: nv}},
        fn ep, {params, ost, bp, bm} ->
          batches = Enum.shuffle(0..(n - 1)) |> Enum.chunk_every(bs, bs, :discard)

          {params, ost, ls} =
            batches
            |> Enum.with_index()
            |> Enum.reduce({params, ost, 0.0}, fn {b_idxs, b}, {p, o, lacc} ->
              xb = gather_inputs(tr_in, b_idxs)
              pb = gather_host_rows(tr_p, b_idxs)
              wb = gather_host_rows(tr_w, b_idxs)
              {p2, o2, loss} = step_fn.(p, o, xb, pb, wb)
              l_num = Nx.to_number(loss)
              if rem(b, 20) == 19, do: :erlang.garbage_collect()
              {p2, o2, lacc + l_num}
            end)

          :erlang.garbage_collect()

          {kl_w, t1_w} =
            0..(nv - 1)
            |> Enum.chunk_every(val_bs)
            |> Enum.reduce({0.0, 0.0}, fn idxs, {ka, ta} ->
              len = length(idxs)

              {vkl_t, vt1_t} =
                eval_fn.(params, gather_inputs(va_in, idxs), gather_host_rows(va_p, idxs))

              {ka + Nx.to_number(vkl_t) * len, ta + Nx.to_number(vt1_t) * len}
            end)

          m = %{kl: kl_w / max(nv, 1), top1: t1_w / max(nv, 1), n: nv}

          if rem(ep, 2) == 0 or ep == 1 or ep == epochs do
            IO.puts(
              "    [bb #{mode} ep #{ep}/#{epochs}] tr_ce=#{Float.round(ls / max(num_batches, 1), 4)} | val_top1=#{Float.round(m.top1 * 100, 2)}% | val_kl=#{Float.round(m.kl, 4)}"
            )
          end

          if m.kl < bm.kl, do: {params, ost, params, m}, else: {params, ost, bp, bm}
        end
      )
      |> then(fn {_p, _o, bp, bm} -> {bp, bm} end)

    %{
      kind: :bumblebee_v1,
      mode: mode,
      repo: encoder.repo,
      max_k: @max_k,
      params: best_params,
      struct_scaler: struct_scaler,
      metrics: best_metrics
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

  def compile_runtime(bundle, encoder, noul_fallback_fn) do
    {_i, pred_fn} = Axon.build(build_model(bundle.mode, bundle.max_k), compiler: EXLA)

    %{
      bundle: bundle,
      encoder: encoder,
      pred_fn: pred_fn,
      noul_fn: noul_fallback_fn
    }
  end

  @doc "Returns a `PremeAgents` `:local_scorer` backed by Bumblebee + Axon."
  def scorer(runtime) do
    fn req ->
      proj = req.proj || %{}
      viewer_id = Map.get(proj, :viewer_id, "seat1")
      kind = req.kind || :priority
      obs = req.observation || ""

      answers =
        Map.new(req.questions, fn {qk, q} ->
          case q["type"] do
            "choice" ->
              crit = q["criteria"] || %{}
              pairs = crit |> Enum.sort_by(&elem(&1, 0))
              keys = Enum.map(pairs, &elem(&1, 0))
              texts = Enum.map(pairs, &elem(&1, 1))
              probs = score_choice(runtime, proj, viewer_id, kind, obs, texts)
              {qk, %{"probabilities" => Enum.zip(keys, probs) |> Map.new()}}

            "noul" ->
              p = runtime.noul_fn.(proj, viewer_id, kind, Map.get(q, "instructions", ""))
              {qk, %{"noul" => p}}

            "score" ->
              p = runtime.noul_fn.(proj, viewer_id, kind, Map.get(q, "instructions", ""))
              {qk, %{"score" => PremeMl.prob_to_score(p)}}
          end
        end)

      {:ok, answers}
    end
  end

  def score_choice(
        %{bundle: b, encoder: enc, pred_fn: pred_fn},
        proj,
        viewer_id,
        kind,
        obs,
        opt_texts
      ) do
    k = length(opt_texts)
    max_k = b.max_k
    [obs_vec | opt_vecs] = encode_texts(enc, [compact_obs(obs) | opt_texts])

    zero_emb = List.duplicate(0.0, @emb_dim)

    {_s_vec, rows} =
      if b.mode == :hybrid,
        do: Features.featurize_options(proj, viewer_id, kind, opt_texts),
        else: {nil, nil}

    score_chunk = fn chunk_embs, chunk_rows ->
      ck = length(chunk_embs)
      pad_n = max_k - ck
      padded_embs = chunk_embs ++ List.duplicate(zero_emb, pad_n)
      mask = List.duplicate(1.0, ck) ++ List.duplicate(0.0, pad_n)

      base_in = %{
        "obs_emb" => Nx.tensor([obs_vec], type: :f32),
        "opt_emb" => Nx.tensor([padded_embs], type: :f32),
        "mask" => Nx.tensor([mask], type: :f32)
      }

      inputs =
        if b.mode == :hybrid do
          zero_row = List.duplicate(0.0, Features.combined_dim())
          std_rows = Enum.map(chunk_rows, &standardize_vec(&1, b.struct_scaler))

          Map.put(
            base_in,
            "struct_x",
            Nx.tensor([std_rows ++ List.duplicate(zero_row, pad_n)], type: :f32)
          )
        else
          base_in
        end

      pred_fn.(b.params, inputs) |> Nx.squeeze(axes: [0]) |> Nx.to_flat_list() |> Enum.take(ck)
    end

    logits =
      if k <= max_k do
        score_chunk.(opt_vecs, rows)
      else
        opt_chunks = Enum.chunk_every(opt_vecs, max_k)

        row_chunks =
          if rows,
            do: Enum.chunk_every(rows, max_k),
            else: List.duplicate(nil, length(opt_chunks))

        Enum.zip(opt_chunks, row_chunks)
        |> Enum.flat_map(fn {oc, rc} -> score_chunk.(oc, rc) end)
      end

    softmax(logits)
  end

  # --- Helpers ---

  defp pack_decisions(encoder, decs, mode, struct_scaler, max_k) do
    n = length(decs)
    dim = Features.combined_dim()
    zero_emb_bin = :binary.copy(<<0.0::float-native-32>>, @emb_dim)
    zero_row_bin = :binary.copy(<<0.0::float-native-32>>, dim)

    {obs_a, opt_a, m_a, st_a, p_a, w_a} =
      Enum.reduce(decs, {[], [], [], [], [], []}, fn dec, {oa, opta, ma, sta, pa, wa} ->
        k = length(dec.opt_texts)
        pad_n = max_k - k
        [obs_v | opt_vs] = encode_texts(encoder, [compact_obs(dec.obs) | dec.opt_texts])

        obs_bin = for v <- obs_v, into: <<>>, do: <<v::float-native-32>>

        opt_bins =
          Enum.map(opt_vs, fn vec -> for v <- vec, into: <<>>, do: <<v::float-native-32>> end)

        pad_opt = if pad_n > 0, do: :binary.copy(zero_emb_bin, pad_n), else: <<>>

        mask_bin =
          :binary.copy(<<1.0::float-native-32>>, k) <>
            :binary.copy(<<0.0::float-native-32>>, pad_n)

        prob_bin =
          for(pr <- dec.probs, into: <<>>, do: <<pr::float-native-32>>) <>
            :binary.copy(<<0.0::float-native-32>>, pad_n)

        w = Map.get(dec, :weight, if(dec.won?, do: 1.25, else: 0.85)) * 1.0

        sta2 =
          if mode == :hybrid do
            s_bins =
              Enum.map(dec.rows, fn row ->
                row |> standardize_vec(struct_scaler) |> Enum.into(<<>>, &<<&1::float-native-32>>)
              end)

            pad_s = if pad_n > 0, do: :binary.copy(zero_row_bin, pad_n), else: <<>>
            [[s_bins, pad_s] | sta]
          else
            sta
          end

        {[obs_bin | oa], [[opt_bins, pad_opt] | opta], [mask_bin | ma], sta2, [prob_bin | pa],
         [<<w::float-native-32>> | wa]}
      end)

    inputs = %{
      "obs_emb" =>
        obs_a
        |> Enum.reverse()
        |> IO.iodata_to_binary()
        |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
        |> Nx.reshape({n, @emb_dim}),
      "opt_emb" =>
        opt_a
        |> Enum.reverse()
        |> IO.iodata_to_binary()
        |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
        |> Nx.reshape({n, max_k, @emb_dim}),
      "mask" =>
        m_a
        |> Enum.reverse()
        |> IO.iodata_to_binary()
        |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
        |> Nx.reshape({n, max_k})
    }

    inputs =
      if mode == :hybrid do
        st_t =
          st_a
          |> Enum.reverse()
          |> IO.iodata_to_binary()
          |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
          |> Nx.reshape({n, max_k, dim})

        Map.put(inputs, "struct_x", st_t)
      else
        inputs
      end

    {
      inputs,
      p_a
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
      |> Nx.reshape({n, max_k}),
      w_a
      |> Enum.reverse()
      |> IO.iodata_to_binary()
      |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
    }
  end

  defp gather_inputs(inputs, idx_list) do
    Map.new(inputs, fn {k, t} -> {k, gather_host_rows(t, idx_list)} end)
  end

  defp gather_host_rows(tensor, idx_list) do
    bin = Nx.to_binary(tensor)
    type = Nx.type(tensor)
    elem_bytes = div(elem(type, 1), 8)
    tail_dims = tensor |> Nx.shape() |> Tuple.to_list() |> tl()
    row_elems = Enum.reduce(tail_dims, 1, &(&1 * &2))
    row_bytes = row_elems * elem_bytes

    out_bin =
      for i <- idx_list, into: <<>> do
        :binary.part(bin, i * row_bytes, row_bytes)
      end

    Nx.from_binary(out_bin, type, backend: Nx.BinaryBackend)
    |> Nx.reshape(List.to_tuple([length(idx_list) | tail_dims]))
  end

  defnp masked_soft_ce(logits, mask, target_probs, weights) do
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
    {mean_kl, Nx.mean(Nx.equal(pred_top, true_top))}
  end

  defp fit_scaler(x_tensor) do
    mean = Nx.mean(x_tensor, axes: [0])
    var = Nx.variance(x_tensor, axes: [0])
    std = Nx.sqrt(Nx.add(var, 1.0e-6))

    %{
      mean: Nx.to_flat_list(mean),
      std: Nx.to_flat_list(std) |> Enum.map(&if abs(&1) < 1.0e-5, do: 1.0, else: &1)
    }
  end

  defp standardize_vec(vec, %{mean: m, std: s}), do: std_loop(vec, m, s)
  defp std_loop([], _, _), do: []
  defp std_loop([x | xr], [m | mr], [s | sr]), do: [(x - m) / s | std_loop(xr, mr, sr)]

  defp softmax(logits) do
    m = Enum.max(logits)
    exps = Enum.map(logits, &:math.exp(max(&1 - m, -30.0)))
    s = Enum.sum(exps)
    Enum.map(exps, &(&1 / s))
  end
end

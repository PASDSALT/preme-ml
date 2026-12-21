defmodule PremeMl.NativeNN.BatchServer do
  @moduledoc """
  Cross-game GPU/CPU micro-batching `GenServer` for `PremeMl.NativeNN.Runtime`.

  Allows `16–64` concurrent BEAM game tasks (Search arenas, self-play, and ExIt)
  to tensorize states in parallel across all CPU cores while coalescing their
  forward passes into fixed power-of-2 EXLA batches (`B in [1, 8, 32]`) on a
  single dedicated inference process—eliminating `B=1` GPU starvation and CUDA
  stream contention.

  Usage:
      {:ok, batched_rt} = BatchServer.start_runtime(rt, max_batch: 32, max_wait_ms: 2)
      # Pass `batched_rt` transparently into Runtime.seat/2, Match.search_seat/2,
      # Search, or ExpertIteration!
      BatchServer.stop_runtime(batched_rt)
  """

  use GenServer

  alias PremeMl.NativeNN.{Runtime, Tensorizer}

  @batch_buckets [1, 8, 32]

  @doc """
  Starts a linked `BatchServer` for compiled `rt` and returns `{:ok, batched_rt}`
  where `batched_rt` is a `%Runtime{}` with `batch_server: pid` attached.
  """
  def start_runtime(%Runtime{} = rt, opts \\ []) do
    raw_rt = %{rt | batch_server: nil}

    with {:ok, pid} <- GenServer.start_link(__MODULE__, {raw_rt, opts}) do
      {:ok, %{raw_rt | batch_server: pid}}
    end
  end

  @doc "Stops the attached `BatchServer` cleanly if present."
  def stop_runtime(%Runtime{batch_server: pid}) when is_pid(pid) do
    if Process.alive?(pid), do: GenServer.stop(pid, :normal)
    :ok
  end

  def stop_runtime(_), do: :ok

  @doc "Returns live batching efficiency telemetry for an attached `BatchServer`."
  def stats(%Runtime{batch_server: pid}) when is_pid(pid) do
    GenServer.call(pid, :stats, 15_000)
  end

  def stats(pid) when is_pid(pid) do
    GenServer.call(pid, :stats, 15_000)
  end

  @doc false
  def eval_pv(pid, enc, n_acts, need_value? \\ true) when is_pid(pid) do
    GenServer.call(pid, {:pv, enc, n_acts, need_value?}, 120_000)
  end

  @doc false
  def eval_values(pid, encs) when is_pid(pid) and is_list(encs) do
    if encs == [] do
      []
    else
      GenServer.call(pid, {:val_batch, encs}, 120_000)
    end
  end

  # --- GenServer Callbacks ---

  @impl true
  def init({%Runtime{} = rt, opts}) do
    max_batch = Keyword.get(opts, :max_batch, 32) |> max(1) |> min(List.last(@batch_buckets))
    max_wait_ms = Keyword.get(opts, :max_wait_ms, 2) |> max(0)

    state = %{
      rt: rt,
      max_batch: max_batch,
      max_wait_ms: max_wait_ms,
      pv_queues: %{},
      val_queues: %{},
      timer_ref: nil,
      stats: %{
        pv_requests: 0,
        pv_batches: 0,
        val_requests: 0,
        val_batches: 0
      }
    }

    {:ok, state}
  end

  @impl true
  def handle_call(:stats, _from, state) do
    s = state.stats

    summary =
      Map.merge(s, %{
        avg_pv_batch:
          if(s.pv_batches > 0, do: Float.round(s.pv_requests / s.pv_batches, 2), else: 0.0),
        avg_val_batch:
          if(s.val_batches > 0, do: Float.round(s.val_requests / s.val_batches, 2), else: 0.0)
      })

    {:reply, summary, state}
  end

  @impl true
  def handle_call({:pv, enc, n_acts, need_value?}, from, state) do
    key = {enc.n_bucket, enc.a_bucket}
    q = Map.get(state.pv_queues, key, [])
    next_q = [{from, enc, n_acts, need_value?} | q]
    state = put_in(state.pv_queues[key], next_q)

    state =
      if length(next_q) >= state.max_batch do
        flush_pv_bucket(state, key)
      else
        ensure_flush_timer(state)
      end

    {:noreply, state}
  end

  @impl true
  def handle_call({:val_batch, encs}, from, state) do
    # Single caller submits K value states; group by n_bucket if mixed, or enqueue directly if uniform
    grouped = encs |> Enum.with_index() |> Enum.group_by(fn {enc, _i} -> enc.n_bucket end)

    if map_size(grouped) == 1 do
      [{nb, items}] = Map.to_list(grouped)
      raw_encs = Enum.map(items, &elem(&1, 0))
      q = Map.get(state.val_queues, nb, [])
      next_q = [{from, raw_encs, length(raw_encs)} | q]
      total_pending = Enum.sum_by(next_q, &elem(&1, 2))
      state = put_in(state.val_queues[nb], next_q)

      state =
        if total_pending >= state.max_batch do
          flush_val_bucket(state, nb)
        else
          ensure_flush_timer(state)
        end

      {:noreply, state}
    else
      # Rare mixed n_bucket batch from a single caller: evaluate immediately across each bucket
      {results_map, state} =
        Enum.reduce(grouped, {%{}, state}, fn {_nb, items}, {acc, st} ->
          raw_encs = Enum.map(items, &elem(&1, 0))
          {vals, st2} = run_val_encs(st, raw_encs)

          acc2 =
            Enum.zip(items, vals)
            |> Enum.reduce(acc, fn {{_enc, idx}, v}, m -> Map.put(m, idx, v) end)

          {acc2, st2}
        end)

      ordered = for i <- 0..(length(encs) - 1), do: Map.fetch!(results_map, i)
      {:reply, ordered, state}
    end
  end

  @impl true
  def handle_info(:flush_microbatch, state) do
    state = %{state | timer_ref: nil}

    state =
      state.pv_queues
      |> Map.keys()
      |> Enum.reduce(state, &flush_pv_bucket(&2, &1))

    state =
      state.val_queues
      |> Map.keys()
      |> Enum.reduce(state, &flush_val_bucket(&2, &1))

    {:noreply, state}
  end

  # --- Bucket Flushes ---

  defp ensure_flush_timer(%{timer_ref: nil, max_wait_ms: 0} = state) do
    send(self(), :flush_microbatch)
    %{state | timer_ref: :immediate}
  end

  defp ensure_flush_timer(%{timer_ref: nil, max_wait_ms: ms} = state) do
    ref = Process.send_after(self(), :flush_microbatch, ms)
    %{state | timer_ref: ref}
  end

  defp ensure_flush_timer(state), do: state

  defp flush_pv_bucket(state, key) do
    case Map.get(state.pv_queues, key, []) do
      [] ->
        state

      items_rev ->
        items = Enum.reverse(items_rev)
        state = %{state | pv_queues: Map.delete(state.pv_queues, key)}

        items
        |> Enum.chunk_every(state.max_batch)
        |> Enum.reduce(state, fn chunk, st ->
          real_b = length(chunk)
          pad_b = bucket_for(real_b)
          encs = Enum.map(chunk, &elem(&1, 1))
          a_bucket = hd(encs).a_bucket

          inputs = Tensorizer.batch_policy_examples(encs, pad_to: pad_b)
          %{policy_logits: p_t, value_logit: v_t} = st.rt.pv_predict.(st.rt.bundle.params, inputs)

          p_rows =
            p_t
            |> Nx.backend_copy(Nx.BinaryBackend)
            |> Nx.slice([0, 0], [real_b, a_bucket])
            |> Nx.to_list()

          {v_probs, st} =
            cond do
              not Enum.any?(chunk, &elem(&1, 3)) ->
                {List.duplicate(nil, real_b), st}

              st.rt.value_bundle != nil ->
                # Dedicated Value bundle owns win-probability prediction when requested
                run_val_encs(st, encs)

              true ->
                vt = Runtime.value_temp(st.rt)

                vp =
                  v_t
                  |> Nx.backend_copy(Nx.BinaryBackend)
                  |> Nx.to_flat_list()
                  |> Enum.take(real_b)
                  |> Enum.map(&sigmoid(&1 / vt))

                {vp, st}
            end

          Enum.zip([chunk, p_rows, v_probs])
          |> Enum.each(fn {{from, _enc, n_acts, _nv}, logits_row, val_p} ->
            GenServer.reply(from, {Enum.take(logits_row, n_acts), val_p})
          end)

          st
          |> update_in([:stats, :pv_requests], &(&1 + real_b))
          |> update_in([:stats, :pv_batches], &(&1 + 1))
        end)
    end
  end

  defp flush_val_bucket(state, nb) do
    case Map.get(state.val_queues, nb, []) do
      [] ->
        state

      entries_rev ->
        entries = Enum.reverse(entries_rev)
        state = %{state | val_queues: Map.delete(state.val_queues, nb)}

        all_encs = Enum.flat_map(entries, &elem(&1, 1))
        {all_vals, state} = run_val_encs(state, all_encs)

        # Slice results back to each waiting caller in exact order
        {_, []} =
          Enum.reduce(entries, {:ok, all_vals}, fn {from, _encs, count}, {:ok, rem_vals} ->
            {mine, rest} = Enum.split(rem_vals, count)
            GenServer.reply(from, mine)
            {:ok, rest}
          end)

        state
    end
  end

  defp run_val_encs(state, encs) do
    max_b = state.max_batch
    val_params = Runtime.value_params(state.rt)
    vt = Runtime.value_temp(state.rt)

    {chunks_rev, st_out} =
      encs
      |> Enum.chunk_every(max_b)
      |> Enum.reduce({[], state}, fn chunk, {acc, st} ->
        real_b = length(chunk)
        pad_b = bucket_for(real_b)
        inputs = Tensorizer.batch_value_examples(chunk, pad_to: pad_b)
        v_t = st.rt.val_predict.(val_params, inputs)

        vals =
          v_t
          |> Nx.backend_copy(Nx.BinaryBackend)
          |> Nx.to_flat_list()
          |> Enum.take(real_b)
          |> Enum.map(&sigmoid(&1 / vt))

        st2 =
          st
          |> update_in([:stats, :val_requests], &(&1 + real_b))
          |> update_in([:stats, :val_batches], &(&1 + 1))

        {[vals | acc], st2}
      end)

    {chunks_rev |> Enum.reverse() |> List.flatten(), st_out}
  end

  defp bucket_for(n) do
    Enum.find(@batch_buckets, List.last(@batch_buckets), &(&1 >= n))
  end

  defp sigmoid(x) when is_number(x) do
    cx = max(-20.0, min(20.0, x))
    1.0 / (1.0 + :math.exp(-cx))
  end
end

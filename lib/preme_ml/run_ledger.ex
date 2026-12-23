defmodule PremeMl.RunLedger do
  @moduledoc """
  Durable per-attempt execution ledger and monitored worker pool for batch game
  runs (`Bench`, `NativeNN.Match`, `NativeNN.ExpertIteration`).

  Guarantees:
    * Persists the full job schedule (`schedule.json`) BEFORE launching any worker.
    * Uses explicit `Process.monitor` + per-worker timer tracking instead of
      anonymous `Task.async_stream(..., ordered: false)` so every rescued error,
      process `:EXIT`, and `:timeout` is durably attributed to its exact
      `{game_id, attempt_id}` regardless of out-of-order completion.
    * Appends every `started` and `completed` transition immediately to
      `attempts.jsonl` (private, append-only) so killed/interrupted runs preserve
      exact history.
    * Supports idempotent `resume?: true`: skips already-succeeded `game_id`s,
      assigns fresh monotonically increasing `attempt_id`s to retries, and
      never double-counts completed games.
    * Single-writer contract: a `ledger_dir` expects one active `run_pool/3`
      writer at a time (do not run concurrent pools against the same directory).
  """

  @schema_version 1

  @doc """
  Executes `jobs` through `worker_fn.(job, attempt_id)` with bounded concurrency
  and exact per-attempt attribution.

  Each job map must contain `:game_id` (string). Optional `:meta` (JSON-safe map)
  is stored in `schedule.json` and `attempts.jsonl`.

  `worker_fn.(job, attempt_id)` should return `{:ok, result}` or `{:error, reason}`
  (any other return value is treated as `{:ok, value}`). Rescued exceptions become
  `:error`, abnormal process exits become `:exit`, and exceeded timeouts kill the
  worker and become `:timeout`.

  Options:
    * `:ledger_dir` — directory for `schedule.json` and `attempts.jsonl` (optional;
      if `nil`, runs the same monitored pool in-memory without writing disk files)
    * `:resume?` — skip games that already have an `:ok` attempt in `attempts.jsonl`
      or for which `existing_ok_fn.(job)` returns `{:ok, result}` (default `false`)
    * `:existing_ok_fn` — optional `fn job -> {:ok, result} | :miss end` hook for
      backward-compatible resume from pre-ledger replay files
    * `:serialize_result` — optional `fn result -> json_safe_term end` for caching
      `:ok` results in `attempts.jsonl` (default `fn _ -> nil end`)
    * `:deserialize_result` — optional `fn json_term -> result end` (default `& &1`)
    * `:max_concurrency` — max parallel workers (default `8`)
    * `:timeout_ms` — per-attempt timeout in milliseconds (default `240_000`)
    * `:run_meta` — optional JSON-safe metadata stored in `schedule.json`
    * `:on_event` — optional `fn event_map -> any() end` callback on completion
  """
  def run_pool(jobs, worker_fn, opts \\ []) when is_list(jobs) and is_function(worker_fn, 2) do
    ledger_dir = Keyword.get(opts, :ledger_dir)
    resume? = Keyword.get(opts, :resume?, false)
    existing_ok_fn = Keyword.get(opts, :existing_ok_fn)
    serialize_result = Keyword.get(opts, :serialize_result, fn _ -> nil end)
    deserialize_result = Keyword.get(opts, :deserialize_result, & &1)
    max_conc = max(1, Keyword.get(opts, :max_concurrency, 8))
    timeout_ms = max(1, Keyword.get(opts, :timeout_ms, 240_000))
    run_meta = Keyword.get(opts, :run_meta, %{})
    on_event = Keyword.get(opts, :on_event)

    run_id = generate_run_id()

    if ledger_dir do
      File.mkdir_p!(ledger_dir)
      persist_schedule!(ledger_dir, run_id, jobs, run_meta)
    end

    prior_attempts =
      if ledger_dir, do: read_attempts(ledger_dir, repair?: true), else: []

    {attempt_counts, prior_ok_by_gid} =
      index_prior_attempts(prior_attempts, deserialize_result)

    # Deduplicate jobs by game_id (preserving order) so schedule can never double-run a game
    unique_jobs = Enum.uniq_by(jobs, & &1.game_id)

    {resumed_by_gid, pending_jobs} =
      if resume? do
        Enum.reduce(unique_jobs, {%{}, []}, fn job, {done_acc, pend_acc} ->
          gid = job.game_id

          cond do
            Map.has_key?(prior_ok_by_gid, gid) and prior_ok_by_gid[gid] != nil ->
              {Map.put(done_acc, gid, prior_ok_by_gid[gid]), pend_acc}

            is_function(existing_ok_fn, 1) ->
              case existing_ok_fn.(job) do
                {:ok, cached} ->
                  {Map.put(done_acc, gid, cached), pend_acc}

                _ ->
                  {done_acc, [job | pend_acc]}
              end

            Map.has_key?(prior_ok_by_gid, gid) ->
              # Prior ledger recorded :ok without serialized result and no external cache
              {done_acc, [job | pend_acc]}

            true ->
              {done_acc, [job | pend_acc]}
          end
        end)
        |> then(fn {done, pend_rev} -> {done, Enum.reverse(pend_rev)} end)
      else
        {%{}, unique_jobs}
      end

    state = %{
      run_id: run_id,
      ledger_dir: ledger_dir,
      worker_fn: worker_fn,
      serialize_result: serialize_result,
      on_event: on_event,
      max_conc: max_conc,
      timeout_ms: timeout_ms,
      attempt_counts: attempt_counts,
      pending: pending_jobs,
      active_by_mon: %{},
      mon_by_token: %{},
      results_by_gid: resumed_by_gid,
      failures_rev: [],
      new_attempts_rev: []
    }

    final = state |> fill_pool() |> drain_pool()

    all_attempts =
      if ledger_dir,
        do: read_attempts(ledger_dir),
        else: prior_attempts ++ Enum.reverse(final.new_attempts_rev)

    # Strictly one canonical result per game_id in schedule order (never double-counted)
    ordered_results =
      for job <- unique_jobs,
          Map.has_key?(final.results_by_gid, job.game_id),
          do: Map.fetch!(final.results_by_gid, job.game_id)

    failures = Enum.reverse(final.failures_rev)

    completed_this_run =
      Enum.filter(Enum.reverse(final.new_attempts_rev), &(&1["event"] == "completed"))

    %{
      run_id: run_id,
      scheduled: length(unique_jobs),
      resumed_ok: map_size(resumed_by_gid),
      results: ordered_results,
      results_by_game: final.results_by_gid,
      failures: failures,
      attempts: all_attempts,
      summary: %{
        games_scheduled: length(unique_jobs),
        games_ok: map_size(final.results_by_gid),
        games_resumed: map_size(resumed_by_gid),
        games_failed: length(failures),
        attempts_this_run: length(completed_this_run),
        error: Enum.count(completed_this_run, &(&1["status"] == "error")),
        exit: Enum.count(completed_this_run, &(&1["status"] == "exit")),
        timeout: Enum.count(completed_this_run, &(&1["status"] == "timeout")),
        total_attempts_recorded: Enum.count(all_attempts, &(&1["event"] == "completed"))
      }
    }
  end

  @doc """
  Reads all durable attempt records from `<ledger_dir>/attempts.jsonl`.

  Options:
    * `:repair?` — when `true`, removes a truncated unfinished trailing line (or
      ensures a trailing newline) atomically on disk before appending new records
      (default `false`).

  Tolerates only an unfinished trailing line (no terminating newline, as from a
  crash mid-write), warning and dropping it. Any corrupt line earlier in the file
  or any corrupt complete line still raises.
  """
  def read_attempts(ledger_dir, opts \\ []) when is_binary(ledger_dir) do
    path = Path.join(ledger_dir, "attempts.jsonl")
    read_jsonl_tolerant_tail(path, opts)
  end

  @doc """
  Reads a JSONL file of JSON objects, tolerating only an unfinished trailing line
  (a final line without a terminating `\\n` left by a crash mid-write).

  Warns and drops an unreadable unfinished trailing line (rewriting the file
  cleanly when `repair?: true` so subsequent appends are not glued onto it).
  Raises on any corrupt line earlier in the file or any corrupt terminated line.
  """
  def read_jsonl_tolerant_tail(path, opts \\ []) when is_binary(path) do
    repair? = Keyword.get(opts, :repair?, false)

    if File.exists?(path) do
      raw = File.read!(path)

      if raw == "" do
        []
      else
        {complete_lines, tail} = split_complete_and_tail(raw)
        complete_records = Enum.map(complete_lines, &decode_jsonl_object!(&1, path))

        case tail do
          nil ->
            complete_records

          unterminated ->
            case decode_jsonl_object_safe(unterminated) do
              {:ok, map} ->
                if repair?, do: rewrite_jsonl_lines!(path, complete_lines ++ [unterminated])
                complete_records ++ [map]

              {:error, detail} ->
                IO.puts("[WARN] Dropping truncated trailing line in #{path} (#{detail})")

                if repair?, do: rewrite_jsonl_lines!(path, complete_lines)
                complete_records
            end
        end
      end
    else
      []
    end
  end

  defp split_complete_and_tail(raw) do
    if String.ends_with?(raw, "\n") do
      lines = raw |> String.split("\n", trim: true)
      {lines, nil}
    else
      parts = String.split(raw, "\n", trim: false)
      {prefix, [tail]} = Enum.split(parts, -1)
      complete = Enum.reject(prefix, &(&1 == ""))
      {complete, if(tail == "", do: nil, else: tail)}
    end
  end

  defp decode_jsonl_object!(line, path) do
    case Jason.decode!(line) do
      map when is_map(map) -> map
      other -> raise ArgumentError, "expected JSON object in #{path}, got: #{inspect(other)}"
    end
  end

  defp decode_jsonl_object_safe(line) do
    case Jason.decode(line) do
      {:ok, map} when is_map(map) -> {:ok, map}
      {:ok, other} -> {:error, "expected JSON object, got: #{inspect(other)}"}
      {:error, err} -> {:error, Exception.message(err)}
    end
  end

  defp rewrite_jsonl_lines!(path, lines) do
    content =
      case lines do
        [] -> ""
        xs -> Enum.join(xs, "\n") <> "\n"
      end

    tmp = path <> ".tmp.#{System.unique_integer([:positive])}"
    File.write!(tmp, content)
    File.rename!(tmp, path)
  end

  @doc """
  Reads the pre-launch schedule manifest from `<ledger_dir>/schedule.json`.
  """
  def read_schedule(ledger_dir) when is_binary(ledger_dir) do
    path = Path.join(ledger_dir, "schedule.json")

    with true <- File.exists?(path),
         {:ok, raw} <- File.read(path),
         {:ok, decoded} <- Jason.decode(raw) do
      {:ok, decoded}
    else
      false -> {:error, :enoent}
      err -> err
    end
  end

  @doc """
  Best-effort local git revision lookup for provenance metadata (never raises).
  """
  def git_revision(dir \\ File.cwd!()) when is_binary(dir) do
    case System.cmd("git", ["-C", dir, "rev-parse", "--short=12", "HEAD"], stderr_to_stdout: true) do
      {out, 0} -> String.trim(out)
      _ -> nil
    end
  rescue
    ErlangError -> nil
  end

  # --- Coordinator Loop ---

  defp fill_pool(%{pending: []} = st), do: st

  defp fill_pool(%{active_by_mon: active, max_conc: max_conc} = st)
       when map_size(active) >= max_conc,
       do: st

  defp fill_pool(%{pending: [job | rest]} = st) do
    gid = job.game_id
    attempt_id = Map.get(st.attempt_counts, gid, 0) + 1
    started_ms = System.monotonic_time(:millisecond)

    start_entry = %{
      "event" => "started",
      "game_id" => gid,
      "attempt_id" => attempt_id,
      "run_id" => st.run_id,
      "started_at" => iso_now(),
      "meta" => sanitize_json(Map.get(job, :meta, %{}))
    }

    append_attempt!(st.ledger_dir, start_entry)

    parent = self()
    token = make_ref()
    worker_fn = st.worker_fn

    {pid, mon_ref} =
      spawn_monitor(fn ->
        outcome =
          try do
            case worker_fn.(job, attempt_id) do
              {:ok, res} -> {:ok, res}
              {:error, reason} -> {:error, format_reason(reason)}
              other -> {:ok, other}
            end
          rescue
            e ->
              {:error, "#{inspect(e.__struct__)}: #{Exception.message(e)}"}
          end

        send(parent, {:run_ledger_result, token, outcome})
      end)

    timer_ref = Process.send_after(self(), {:run_ledger_timeout, mon_ref}, st.timeout_ms)

    worker_info = %{
      job: job,
      game_id: gid,
      attempt_id: attempt_id,
      pid: pid,
      mon_ref: mon_ref,
      token: token,
      timer_ref: timer_ref,
      started_ms: started_ms
    }

    %{
      st
      | pending: rest,
        attempt_counts: Map.put(st.attempt_counts, gid, attempt_id),
        active_by_mon: Map.put(st.active_by_mon, mon_ref, worker_info),
        mon_by_token: Map.put(st.mon_by_token, token, mon_ref),
        new_attempts_rev: [start_entry | st.new_attempts_rev]
    }
    |> fill_pool()
  end

  defp drain_pool(%{active_by_mon: active, pending: []} = st) when map_size(active) == 0, do: st

  defp drain_pool(st) do
    receive do
      {:run_ledger_result, token, outcome} ->
        case Map.get(st.mon_by_token, token) do
          nil ->
            drain_pool(st)

          mon_ref ->
            info = Map.fetch!(st.active_by_mon, mon_ref)
            Process.cancel_timer(info.timer_ref)
            Process.demonitor(mon_ref, [:flush])
            flush_timeout_msg(mon_ref)
            st = record_completion(st, info, outcome)
            st |> fill_pool() |> drain_pool()
        end

      {:DOWN, mon_ref, :process, _pid, reason} ->
        case Map.get(st.active_by_mon, mon_ref) do
          nil ->
            drain_pool(st)

          info ->
            Process.cancel_timer(info.timer_ref)
            flush_timeout_msg(mon_ref)

            # Check if a normal result message is already queued in mailbox before treating as exit
            receive do
              {:run_ledger_result, token, outcome} when token == info.token ->
                st = record_completion(st, info, outcome)
                st |> fill_pool() |> drain_pool()
            after
              0 ->
                st = record_completion(st, info, {:exit, inspect(reason)})
                st |> fill_pool() |> drain_pool()
            end
        end

      {:run_ledger_timeout, mon_ref} ->
        case Map.get(st.active_by_mon, mon_ref) do
          nil ->
            drain_pool(st)

          info ->
            Process.exit(info.pid, :kill)
            Process.demonitor(mon_ref, [:flush])
            flush_result_msg(info.token)

            st =
              record_completion(
                st,
                info,
                {:timeout, "timeout after #{st.timeout_ms}ms"}
              )

            st |> fill_pool() |> drain_pool()
        end
    end
  end

  defp record_completion(st, info, outcome) do
    elapsed_ms = max(0, System.monotonic_time(:millisecond) - info.started_ms)

    {status_str, reason_str, ok_result, serialized_res} =
      case outcome do
        {:ok, res} ->
          {"ok", nil, {:ok, res}, sanitize_json(st.serialize_result.(res))}

        {:error, reason} ->
          {"error", format_reason(reason), :none, nil}

        {:exit, reason} ->
          {"exit", format_reason(reason), :none, nil}

        {:timeout, reason} ->
          {"timeout", format_reason(reason), :none, nil}
      end

    entry = %{
      "event" => "completed",
      "game_id" => info.game_id,
      "attempt_id" => info.attempt_id,
      "run_id" => st.run_id,
      "finished_at" => iso_now(),
      "status" => status_str,
      "reason" => reason_str,
      "elapsed_ms" => elapsed_ms,
      "result" => serialized_res
    }

    append_attempt!(st.ledger_dir, entry)

    if is_function(st.on_event, 1) do
      st.on_event.(%{
        game_id: info.game_id,
        attempt_id: info.attempt_id,
        status: String.to_atom(status_str),
        reason: reason_str,
        elapsed_ms: elapsed_ms,
        result: if(ok_result == :none, do: nil, else: elem(ok_result, 1))
      })
    end

    {next_results, next_failures} =
      case ok_result do
        {:ok, res} ->
          {Map.put(st.results_by_gid, info.game_id, res), st.failures_rev}

        :none ->
          fail = %{
            game_id: info.game_id,
            attempt_id: info.attempt_id,
            status: String.to_atom(status_str),
            reason: reason_str,
            elapsed_ms: elapsed_ms
          }

          {st.results_by_gid, [fail | st.failures_rev]}
      end

    %{
      st
      | active_by_mon: Map.delete(st.active_by_mon, info.mon_ref),
        mon_by_token: Map.delete(st.mon_by_token, info.token),
        results_by_gid: next_results,
        failures_rev: next_failures,
        new_attempts_rev: [entry | st.new_attempts_rev]
    }
  end

  # --- Persistence & Helpers ---

  defp persist_schedule!(ledger_dir, run_id, jobs, run_meta) do
    path = Path.join(ledger_dir, "schedule.json")

    job_entries =
      jobs
      |> Enum.uniq_by(& &1.game_id)
      |> Enum.map(fn job ->
        %{
          "game_id" => job.game_id,
          "meta" => sanitize_json(Map.get(job, :meta, %{}))
        }
      end)

    manifest =
      case read_schedule(ledger_dir) do
        {:ok, existing} ->
          runs = Map.get(existing, "runs", [])

          existing
          |> Map.put("last_run_id", run_id)
          |> Map.put("resumed_at", iso_now())
          |> Map.put("runs", runs ++ [%{"run_id" => run_id, "started_at" => iso_now()}])

        _ ->
          %{
            "schema_version" => @schema_version,
            "created_at" => iso_now(),
            "last_run_id" => run_id,
            "runs" => [%{"run_id" => run_id, "started_at" => iso_now()}],
            "run_meta" => sanitize_json(run_meta),
            "scheduled_count" => length(job_entries),
            "jobs" => job_entries
          }
      end

    tmp = path <> ".tmp.#{System.unique_integer([:positive])}"
    File.write!(tmp, Jason.encode!(manifest, pretty: true) <> "\n")
    File.rename!(tmp, path)
  end

  defp append_attempt!(nil, _entry), do: :ok

  defp append_attempt!(ledger_dir, entry) do
    path = Path.join(ledger_dir, "attempts.jsonl")
    File.write!(path, Jason.encode!(entry) <> "\n", [:append])
  end

  defp index_prior_attempts(attempts, deserialize_result) do
    Enum.reduce(attempts, {%{}, %{}}, fn entry, {counts, ok_map} ->
      gid = entry["game_id"]
      aid = entry["attempt_id"]

      counts2 =
        if is_binary(gid) and is_integer(aid) do
          Map.update(counts, gid, aid, &max(&1, aid))
        else
          counts
        end

      ok2 =
        if entry["event"] == "completed" and entry["status"] == "ok" and is_binary(gid) and
             not Map.has_key?(ok_map, gid) do
          val =
            case entry["result"] do
              nil -> nil
              raw -> deserialize_result.(raw)
            end

          Map.put(ok_map, gid, val)
        else
          ok_map
        end

      {counts2, ok2}
    end)
  end

  defp flush_timeout_msg(mon_ref) do
    receive do
      {:run_ledger_timeout, ^mon_ref} -> :ok
    after
      0 -> :ok
    end
  end

  defp flush_result_msg(token) do
    receive do
      {:run_ledger_result, ^token, _} -> :ok
    after
      0 -> :ok
    end
  end

  defp generate_run_id do
    ts = DateTime.utc_now() |> DateTime.to_unix(:millisecond)
    rand = :crypto.strong_rand_bytes(3) |> Base.encode16(case: :lower)
    "run_#{ts}_#{rand}"
  end

  defp iso_now do
    DateTime.utc_now() |> DateTime.truncate(:second) |> DateTime.to_iso8601()
  end

  defp format_reason(r) when is_binary(r), do: r
  defp format_reason(r), do: inspect(r)

  defp sanitize_json(nil), do: nil
  defp sanitize_json(v) when is_boolean(v) or is_number(v) or is_binary(v), do: v
  defp sanitize_json(v) when is_atom(v), do: Atom.to_string(v)
  defp sanitize_json(v) when is_list(v), do: Enum.map(v, &sanitize_json/1)

  defp sanitize_json(v) when is_tuple(v),
    do: v |> Tuple.to_list() |> Enum.map(&sanitize_json/1)

  defp sanitize_json(%_{} = s), do: s |> Map.from_struct() |> sanitize_json()

  defp sanitize_json(m) when is_map(m) do
    Map.new(m, fn {k, v} -> {to_string(k), sanitize_json(v)} end)
  end

  defp sanitize_json(other), do: inspect(other)
end

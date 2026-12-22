defmodule PremeMl.Triage do
  @moduledoc """
  Automated failure clustering, deterministic `Preme.Playtest.Reproducer` v4
  verification, minimal ExUnit regression test scaffolding, and provenance-tagged
  discovery tracking (`:game_first` vs `:review` vs `:injected_fault`).

  Consumes private run ledger directories (`<ledger_dir>/attempts.jsonl` and
  `<ledger_dir>/repro/findings/*.etf`) produced by `PremeMl.Bench`,
  `PremeMl.NativeNN.Match`, and `PremeMl.NativeNN.ExpertIteration`.
  """

  alias Preme.CardStore
  alias Preme.Playtest.Reproducer
  alias PremeMl.RunLedger

  @valid_discovery_sources [:game_first, :review, :injected_fault]

  @doc """
  Scans one or more `ledger_dirs`, extracting the **first failure** from every
  reproducer `.etf` bundle and every failed/unmatched attempt in `attempts.jsonl`,
  and clusters identical failures by
  `{category, reason_signature, prompt_or_action_kind, source_card_name}`.

  Keeps the occurrence count and shortest reproducer bundle per cluster.
  """
  def scan_ledger(ledger_dir) when is_binary(ledger_dir), do: scan_ledger([ledger_dir])

  def scan_ledger(ledger_dirs) when is_list(ledger_dirs) do
    dirs = Enum.uniq(ledger_dirs)
    etf_paths = discover_etf_bundles(dirs)

    {bundle_events_rev, unreadable_rev} =
      Enum.reduce(etf_paths, {[], []}, fn etf_path, {ev_acc, bad_acc} ->
        case extract_bundle_first_failure(etf_path) do
          {:ok, events} -> {Enum.reverse(events, ev_acc), bad_acc}
          {:error, mod, msg} -> {ev_acc, [%{path: etf_path, error: {mod, msg}} | bad_acc]}
        end
      end)

    bundle_events = Enum.reverse(bundle_events_rev)
    unreadable_bundles = Enum.reverse(unreadable_rev)

    bundle_gids =
      bundle_events
      |> Enum.map(& &1.game_id)
      |> Enum.reject(&is_nil/1)
      |> MapSet.new()

    {ledger_failures, unmatched_starts} = extract_ledger_failures(dirs, bundle_gids)

    all_events = bundle_events ++ ledger_failures
    clusters = cluster_events(all_events)

    by_category =
      Enum.reduce(clusters, %{}, fn c, acc ->
        Map.update(acc, c.category, c.count, &(&1 + c.count))
      end)

    %{
      ledger_dirs: dirs,
      total_bundles: length(etf_paths),
      total_bundle_failures: length(bundle_events),
      unreadable_bundle_count: length(unreadable_bundles),
      unreadable_bundles: unreadable_bundles,
      total_ledger_failures: length(ledger_failures),
      unmatched_starts: length(unmatched_starts),
      cluster_count: length(clusters),
      summary_by_category: by_category,
      clusters: clusters
    }
  end

  @doc """
  Deterministically verifies each cluster's shortest `.etf` reproducer bundle
  against `store` using `Preme.Playtest.Reproducer.verify_bundle/2`, classifying
  confirmed failures into `:engine_defect`, `:policy_mistake`, `:runner_or_harness`,
  or `:unknown`.
  """
  def verify_clusters(%{clusters: clusters} = scan, %CardStore{} = store) do
    verified = verify_clusters(clusters, store)

    confirmed_by_category =
      Enum.reduce(verified, %{}, fn c, acc ->
        Map.update(acc, c.confirmed_category, c.count, &(&1 + c.count))
      end)

    scan
    |> Map.put(:clusters, verified)
    |> Map.put(:confirmed_by_category, confirmed_by_category)
    |> Map.put(
      :reproduced_clusters,
      Enum.count(verified, &match?({:reproduced, _}, &1.verification))
    )
    |> Map.put(:store_digest, CardStore.snapshot_digest(store))
  end

  def verify_clusters(clusters, %CardStore{} = store) when is_list(clusters) do
    Enum.map(clusters, fn cluster ->
      case cluster.shortest_bundle do
        nil ->
          Map.merge(cluster, %{
            verification: :no_bundle,
            confirmed_category: cluster.category,
            digest_mismatch?: false
          })

        etf_path ->
          ver = Reproducer.verify_bundle(etf_path, store)
          digest_mismatch? = ver == {:error, {:diverged, :card_store_digest}}
          confirmed_cat = refine_category(cluster.category, ver, etf_path)

          Map.merge(cluster, %{
            verification: ver,
            confirmed_category: confirmed_cat,
            digest_mismatch?: digest_mismatch?
          })
      end
    end)
  end

  @doc """
  Generates a minimal, self-contained ExUnit regression test scaffold for an
  `.etf` reproducer bundle, referencing the exact seed, decks, store digest,
  and attempt prefix up to the first failure.
  """
  def generate_regression_test(etf_path, store \\ nil, opts \\ []) when is_binary(etf_path) do
    bundle = etf_path |> File.read!() |> :erlang.binary_to_term()
    mod_name = Keyword.get(opts, :module_name, default_test_module_name(etf_path, bundle))
    test_name = Keyword.get(opts, :test_name, default_test_name(bundle))

    verification =
      if match?(%CardStore{}, store),
        do: Reproducer.verify_bundle(etf_path, store),
        else: :not_run

    first =
      case extract_bundle_first_failure(etf_path) do
        {:ok, events} -> List.first(events)
        {:error, _mod, _msg} -> nil
      end

    finding_kind = if first, do: first.reason_signature, else: inspect(bundle.status)
    category = if first, do: first.category, else: :unknown
    digest = get_in(bundle, [:meta, :card_store_digest])
    discovery = get_in(bundle, [:meta, :discovery_source]) || :game_first

    prefix_actions = extract_failure_prefix(bundle)

    deck_summary =
      bundle.deck_names
      |> Enum.sort_by(fn {pid, _} -> to_string(pid) end)
      |> Enum.map(fn {pid, names} ->
        "    #   #{inspect(pid)}: #{length(names)} cards (#{length(Enum.uniq(names))} unique)"
      end)
      |> Enum.join("\n")

    """
    defmodule #{mod_name} do
      use ExUnit.Case, async: true

      alias Preme.Playtest.Reproducer

      @moduledoc \"\"\"
      Auto-generated regression scaffold from `PremeMl.Triage`.

        * Bundle: #{etf_path}
        * Seed: #{inspect(bundle.seed)}
        * Turn order: #{inspect(Map.get(bundle, :turn_order))}
        * Category: #{inspect(category)} (`#{finding_kind}`)
        * Discovery source: #{inspect(discovery)}
        * Store digest: #{inspect(digest)}
        * Prefix length: #{length(prefix_actions)} attempts (bundle steps=#{bundle.steps}, turns=#{bundle.turns})
        * Triage verify_bundle result: #{inspect(verification)}
      \"\"\"

      @bundle_path #{inspect(Path.expand(etf_path))}
      @seed #{inspect(bundle.seed)}
      @turn_order #{inspect(Map.get(bundle, :turn_order, [:p1, :p2]))}
      @expected_digest #{inspect(digest)}

      # Decks in bundle:
    #{deck_summary}
      # Attempt prefix up to first failure (#{length(prefix_actions)} entries):
      # #{inspect(Enum.take(prefix_actions, 5), limit: 5)}

      @tag :regression
      test #{inspect(test_name)} do
        # Load your Preme.CardStore matching `@expected_digest` and assert the
        # bundle replays cleanly (`{:clean, _}`) once the defect is fixed.
        assert File.exists?(@bundle_path)
        assert is_integer(@seed) or is_tuple(@seed)
        assert is_list(@turn_order)

        # Uncomment inside PREME's test suite with `store = load_card_store()`:
        # case Reproducer.verify_bundle(@bundle_path, store) do
        #   {:clean, _steps} -> :ok
        #   {:reproduced, info} -> flunk("Defect still reproduces: \#{inspect(info)}")
        #   {:error, reason} -> flunk("Bundle verification error: \#{inspect(reason)}")
        # end
      end
    end
    """
  end

  @doc """
  Appends a provenance-tagged discovery entry to a JSONL log, strictly separating
  `:game_first` discoveries from `:review` and `:injected_fault`.
  """
  def record_discovery!(log_path, entry) when is_binary(log_path) and is_map(entry) do
    source = Map.get(entry, :source) || Map.get(entry, "source")

    unless source in @valid_discovery_sources do
      raise ArgumentError,
            "invalid discovery source #{inspect(source)}; expected one of #{inspect(@valid_discovery_sources)}"
    end

    File.mkdir_p!(Path.dirname(log_path))

    record = %{
      "recorded_at" => DateTime.utc_now() |> DateTime.truncate(:second) |> DateTime.to_iso8601(),
      "source" => Atom.to_string(source),
      "category" => to_string(Map.get(entry, :category, :unknown)),
      "signature" => inspect(Map.get(entry, :signature)),
      "game_id" => Map.get(entry, :game_id),
      "etf_path" => Map.get(entry, :etf_path),
      "verification" => inspect(Map.get(entry, :verification)),
      "card_store_digest" => Map.get(entry, :card_store_digest),
      "preme_rev" => Map.get(entry, :preme_rev),
      "caller_rev" => Map.get(entry, :caller_rev) || RunLedger.git_revision(),
      "notes" => Map.get(entry, :notes)
    }

    File.write!(log_path, Jason.encode!(record) <> "\n", [:append])
    record
  end

  @doc "Reads all discovery entries from `log_path`."
  def read_discoveries(log_path) when is_binary(log_path) do
    if File.exists?(log_path) do
      log_path
      |> File.read!()
      |> String.split("\n", trim: true)
      |> Enum.map(fn line ->
        case Jason.decode!(line) do
          map when is_map(map) ->
            map

          other ->
            raise ArgumentError, "expected JSON object in #{log_path}, got: #{inspect(other)}"
        end
      end)
    else
      []
    end
  end

  @doc """
  Summarizes discovery entries strictly partitioned by `source`
  (`:game_first`, `:review`, `:injected_fault`) and `category`.
  """
  def summarize_discoveries(log_path) when is_binary(log_path) do
    entries = read_discoveries(log_path)

    by_source =
      Map.new(@valid_discovery_sources, fn src ->
        src_str = Atom.to_string(src)
        matching = Enum.filter(entries, &(&1["source"] == src_str))

        by_cat =
          Enum.frequencies_by(matching, &(&1["category"] || "unknown"))

        {src, %{total: length(matching), by_category: by_cat}}
      end)

    %{
      total: length(entries),
      game_first_total: by_source.game_first.total,
      review_total: by_source.review.total,
      injected_fault_total: by_source.injected_fault.total,
      by_source: by_source
    }
  end

  # --- Private Extraction & Clustering ---

  defp discover_etf_bundles(dirs) do
    dirs
    |> Enum.flat_map(fn dir ->
      if File.dir?(dir) do
        Path.wildcard(Path.join(dir, "**/*.etf"))
      else
        []
      end
    end)
    |> Enum.uniq()
    |> Enum.sort()
  end

  defp extract_bundle_first_failure(etf_path) do
    case read_etf_safe(etf_path) do
      {:ok, %{seed: _, status: _} = bundle} ->
        meta = Map.get(bundle, :meta) || %{}
        gid = meta[:game_id] || meta["game_id"] || Path.basename(etf_path, ".etf")
        discovery = meta[:discovery_source] || :game_first
        steps = Map.get(bundle, :steps, 0)

        case first_failure_descriptor(bundle) do
          nil ->
            {:ok, []}

          desc ->
            {:ok,
             [
               Map.merge(desc, %{
                 game_id: gid,
                 etf_path: etf_path,
                 steps: steps,
                 discovery_source: discovery
               })
             ]}
        end

      {:ok, other} ->
        {:error, ArgumentError, "unexpected ETF bundle structure: #{inspect(other, limit: 5)}"}

      {:error, mod, msg} ->
        {:error, mod, msg}
    end
  end

  defp first_failure_descriptor(bundle) do
    findings = Map.get(bundle, :findings) || []
    attempts = Map.get(bundle, :attempts) || []

    cond do
      findings != [] ->
        f = hd(findings)
        cat = Reproducer.classify_finding(f)
        reason_sig = normalize_reason_signature(f.kind, f[:meta])

        action_kind =
          infer_action_or_prompt_kind(
            f[:meta][:action],
            f[:meta][:prompt_kind],
            attempts,
            f[:step]
          )

        card_name = infer_card_name(f[:meta], f[:detail], bundle)

        %{
          category: cat,
          reason_signature: reason_sig,
          prompt_or_action_kind: action_kind,
          source_card_name: card_name,
          detail: f[:detail] || inspect(f.kind)
        }

      failed_attempt = find_first_failed_attempt(attempts) ->
        cat = classify_attempt_failure(failed_attempt)
        reason_sig = normalize_outcome_signature(failed_attempt.outcome)
        action_kind = failed_attempt[:prompt_kind] || action_tag(failed_attempt[:action])

        %{
          category: cat,
          reason_signature: reason_sig,
          prompt_or_action_kind: action_kind,
          source_card_name: nil,
          detail: "attempt #{failed_attempt[:attempt_index]} #{inspect(failed_attempt.outcome)}"
        }

      bundle.status in [:crashed, :stalled] ->
        cat = if bundle.status == :crashed, do: :engine_defect, else: :runner_or_harness
        reason_sig = normalize_outcome_signature(bundle.outcome || bundle.status)

        %{
          category: cat,
          reason_signature: reason_sig,
          prompt_or_action_kind: :game_loop,
          source_card_name: nil,
          detail: "#{bundle.status}: #{inspect(bundle.outcome)}"
        }

      true ->
        nil
    end
  end

  defp find_first_failed_attempt(attempts) when is_list(attempts) do
    # A failed payment probe followed by the recorder's normal retry or cancel
    # is expected. Preserve the attempts, but let later failures surface.
    attempts
    |> Enum.chunk_every(2, 1)
    |> Enum.find_value(fn
      [
        %{
          source: :auto_pay,
          outcome: {:error, reason},
          prompt_id: prompt,
          attempt_index: id,
          step_before: step
        } = attempt,
        %{recovery_of: id, prompt_id: prompt, step_before: step, source: source}
      ]
      when reason in [:insufficient_mana, {:unsure, :set_aside_sources}] and
             source in [:auto_pay, :auto_cancel] and not is_nil(prompt) ->
        if attempt[:confirmed_legal?], do: attempt

      [%{outcome: {:crash, _, _}} = a | _] ->
        a

      [%{outcome: {:cancelled, _}, confirmed_legal?: true} = a | _] ->
        a

      [%{outcome: {:error, _}} = a | _] ->
        a

      _ ->
        nil
    end)
  end

  defp find_first_failed_attempt(_), do: nil

  # The recorder may submit a mana-planner operation on behalf of a policy
  # that answered yes to a life-only payment. Only the runner chose that operation.
  defp classify_attempt_failure(%{
         action: :auto_pay_optional,
         prompt_kind: :pay_optional_cost,
         outcome: {:error, :no_pending_payment}
       }),
       do: :runner_or_harness

  defp classify_attempt_failure(attempt) do
    case Reproducer.classify_finding(attempt) do
      :unknown ->
        case attempt do
          %{outcome: {:error, _}, source: :policy} -> :policy_mistake
          _ -> :runner_or_harness
        end

      known ->
        known
    end
  end

  defp extract_ledger_failures(dirs, bundle_gids) do
    Enum.reduce(dirs, {[], []}, fn dir, {fail_acc, unm_acc} ->
      attempts = RunLedger.read_attempts(dir)

      completed_keys =
        for e <- attempts, e["event"] == "completed", into: MapSet.new() do
          {e["run_id"], e["game_id"], e["attempt_id"]}
        end

      # First failure per game_id from completed non-ok records (skipping games already covered by an .etf bundle)
      completed_fails =
        attempts
        |> Enum.filter(fn e ->
          e["event"] == "completed" and e["status"] in ["error", "exit", "timeout"] and
            not MapSet.member?(bundle_gids, e["game_id"])
        end)
        |> Enum.uniq_by(& &1["game_id"])
        |> Enum.map(fn e ->
          status = e["status"]
          reason = normalize_string_reason(e["reason"] || status)

          %{
            category: :runner_or_harness,
            reason_signature: "#{status}:#{reason}",
            prompt_or_action_kind: :worker_pool,
            source_card_name: nil,
            game_id: e["game_id"],
            etf_path: nil,
            steps: nil,
            discovery_source: :game_first,
            detail: e["reason"] || status
          }
        end)

      unmatched =
        attempts
        |> Enum.filter(fn e ->
          e["event"] == "started" and
            not MapSet.member?(completed_keys, {e["run_id"], e["game_id"], e["attempt_id"]}) and
            not MapSet.member?(bundle_gids, e["game_id"])
        end)
        |> Enum.uniq_by(& &1["game_id"])
        |> Enum.map(fn e ->
          %{
            category: :runner_or_harness,
            reason_signature: "unmatched_start",
            prompt_or_action_kind: :worker_pool,
            source_card_name: nil,
            game_id: e["game_id"],
            etf_path: nil,
            steps: nil,
            discovery_source: :game_first,
            detail: "attempt #{e["attempt_id"]} started without completion record"
          }
        end)

      {fail_acc ++ completed_fails ++ unmatched, unm_acc ++ unmatched}
    end)
  end

  defp cluster_events(events) do
    events
    |> Enum.group_by(fn ev ->
      {ev.category, ev.reason_signature, ev.prompt_or_action_kind, ev.source_card_name}
    end)
    |> Enum.map(fn {{cat, rsig, kind, card} = sig, items} ->
      bundles = Enum.filter(items, &is_binary(&1.etf_path))

      shortest =
        case bundles do
          [] -> nil
          xs -> Enum.min_by(xs, fn x -> {x.steps || 1_000_000, x.etf_path} end)
        end

      rep = shortest || hd(items)

      %{
        signature: sig,
        category: cat,
        reason_signature: rsig,
        prompt_or_action_kind: kind,
        source_card_name: card,
        count: length(items),
        game_ids: Enum.map(items, & &1.game_id) |> Enum.uniq(),
        shortest_bundle: shortest && shortest.etf_path,
        shortest_steps: shortest && shortest.steps,
        sample_detail: rep.detail,
        discovery_sources: Enum.frequencies_by(items, & &1.discovery_source)
      }
    end)
    |> Enum.sort_by(fn c ->
      priority =
        case c.category do
          :engine_defect -> 0
          :policy_mistake -> 1
          :runner_or_harness -> 2
          _ -> 3
        end

      {priority, -c.count, c.reason_signature}
    end)
  end

  defp refine_category(initial_cat, {:reproduced, info}, _etf_path) do
    kind = if is_tuple(info), do: elem(info, 0), else: info

    case Reproducer.classify_finding(kind) do
      :unknown -> initial_cat
      classified -> classified
    end
  end

  defp refine_category(initial_cat, _other, _etf_path), do: initial_cat

  defp extract_failure_prefix(%{version: 4, attempts: attempts, findings: findings})
       when is_list(attempts) do
    case findings do
      [%{step: target_step} | _] when is_integer(target_step) ->
        Enum.take_while(attempts, &(&1.step_before <= target_step))

      _ ->
        attempts
    end
  end

  defp extract_failure_prefix(%{action_log: log}) when is_list(log), do: log
  defp extract_failure_prefix(_), do: []

  defp normalize_reason_signature(kind, meta) do
    sub =
      cond do
        is_map(meta) and Map.has_key?(meta, :exception) ->
          ex = meta.exception
          if is_exception(ex), do: inspect(ex.__struct__), else: inspect(ex)

        is_map(meta) and Map.has_key?(meta, :reason) ->
          normalize_term_tag(meta.reason)

        true ->
          nil
      end

    if sub, do: "#{kind}:#{sub}", else: Atom.to_string(kind)
  end

  defp normalize_outcome_signature({:crash, ex, _}) do
    if is_exception(ex),
      do: "crash:#{inspect(ex.__struct__)}",
      else: "crash:#{normalize_term_tag(ex)}"
  end

  defp normalize_outcome_signature({:error, reason}), do: "error:#{normalize_term_tag(reason)}"
  defp normalize_outcome_signature({:cancelled, _}), do: "cancelled"
  defp normalize_outcome_signature(other), do: normalize_term_tag(other)

  defp normalize_term_tag(t) when is_atom(t), do: Atom.to_string(t)

  defp normalize_term_tag(t) when is_tuple(t) and tuple_size(t) > 0,
    do: normalize_term_tag(elem(t, 0))

  defp normalize_term_tag(s) when is_binary(s), do: normalize_string_reason(s)
  defp normalize_term_tag(other), do: other |> inspect() |> normalize_string_reason()

  defp normalize_string_reason(str) when is_binary(str) do
    str
    |> String.replace(~r/\b\d+\b/, "<N>")
    |> String.slice(0, 80)
  end

  defp infer_action_or_prompt_kind(_action, prompt_kind, _attempts, _step)
       when is_atom(prompt_kind) and not is_nil(prompt_kind),
       do: prompt_kind

  defp infer_action_or_prompt_kind(action, _pk, attempts, step) do
    from_attempt =
      if is_list(attempts) and is_integer(step) do
        Enum.find_value(attempts, fn
          %{step_before: ^step, prompt_kind: pk} when not is_nil(pk) -> pk
          %{step_before: ^step, action: a} -> action_tag(a)
          _ -> nil
        end)
      end

    from_attempt || action_tag(action) || :unknown
  end

  defp action_tag(a) when is_atom(a) and not is_nil(a), do: a

  defp action_tag(t) when is_tuple(t) and tuple_size(t) > 0 and is_atom(elem(t, 0)),
    do: elem(t, 0)

  defp action_tag(_), do: nil

  defp infer_card_name(meta, _detail, _bundle) when is_map(meta) do
    meta[:card_name] || meta[:source_card] || meta[:card]
  end

  defp infer_card_name(_, _, _), do: nil

  defp read_etf_safe(path) do
    {:ok, path |> File.read!() |> :erlang.binary_to_term()}
  rescue
    e -> {:error, e.__struct__, Exception.message(e)}
  end

  defp default_test_module_name(etf_path, bundle) do
    slug =
      etf_path
      |> Path.basename(".etf")
      |> String.replace(~r/[^a-zA-Z0-9]+/, "_")
      |> Macro.camelize()

    "Preme.Regression.#{slug}Seed#{abs(:erlang.phash2(bundle.seed))}Test"
  end

  defp default_test_name(bundle) do
    kind =
      case Map.get(bundle, :findings, []) do
        [f | _] -> f.kind
        _ -> bundle.status
      end

    "reproducer seed #{inspect(bundle.seed)} (#{kind}) stays clean"
  end
end

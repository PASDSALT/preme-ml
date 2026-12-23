defmodule PremeMl.Dataset do
  @moduledoc """
  Parallel dataset extractor turning recorded `PremeAgents.Replay` `.json.gz`
  files into training/validation datasets for:
    * Value models (`state_vec -> win_prob`)
    * Policy / action-ranking models (`(state_vec, opt_vecs) -> soft teacher probs`)
    * Binary `noul` models (`noul_vec -> yes_prob`)
    * Bumblebee text-scoring models (`obs_text, opt_texts -> soft teacher probs`)

  Splits strictly by deal `(matchup_id, seed)` hash so both mirrored games of a
  deal always stay on the same side of train and validation.
  """

  alias PremeMl.RecordingGate
  alias PremeMl.EntityFeatures
  alias PremeMl.Features

  @doc """
  Extracts batches admitted by `PremeMl.RowCheck.check_batch!/2`. Any missing source rejects the batch.

  Options:
    * `:max_replays` — optional cap (default `:all`)
    * `:collect_text?` — include compact text pairs for Bumblebee (default `false`)
    * `:collect_entities?` — include per-object entity stats & universal rules texts for EntityBot (default `false`)
    * `:teacher_only?` — only keep decisions from non-heuristic models (default `true`)
    * `:val_mod` — hash modulo for validation split (default `10`, i.e. 10% val)
  """
  def extract(run_dirs, opts \\ []) when is_list(run_dirs) do
    checked =
      Enum.reduce(run_dirs, %{}, fn dir, acc ->
        Map.merge(acc, PremeMl.RowCheck.require_batch!(dir))
      end)

    extract_checked(run_dirs, opts, checked)
  end

  if Mix.env() == :test do
    @doc false
    def extract_fixture(run_dirs, opts \\ []), do: extract_checked(run_dirs, opts, nil)
  end

  defp extract_checked(run_dirs, opts, checked) do
    max_replays = Keyword.get(opts, :max_replays, :all)
    collect_text? = Keyword.get(opts, :collect_text?, false)
    collect_entities? = Keyword.get(opts, :collect_entities?, false)
    entity_version = Keyword.get(opts, :entity_version, :v1)
    entities_only? = Keyword.get(opts, :entities_only?, false)
    teacher_only? = Keyword.get(opts, :teacher_only?, true)
    include_substituted? = Keyword.get(opts, :include_substituted?, false)
    policy_backends = Keyword.get(opts, :policy_backends)
    val_mod = Keyword.get(opts, :val_mod, 10)
    log? = Keyword.get(opts, :log?, true)

    paths =
      run_dirs
      |> Enum.flat_map(fn dir ->
        Path.wildcard(Path.join([dir, "replays", "*.json.gz"]))
      end)
      |> Enum.sort()
      |> then(fn ps ->
        if is_integer(max_replays), do: Enum.take(ps, max_replays), else: ps
      end)

    concurrency = Keyword.get(opts, :max_concurrency, min(System.schedulers_online(), 8))

    per_game =
      paths
      |> Task.async_stream(
        &extract_replay(
          &1,
          collect_text?,
          collect_entities?,
          entity_version,
          entities_only?,
          teacher_only?,
          include_substituted?,
          policy_backends,
          val_mod
        ),
        max_concurrency: concurrency,
        ordered: true,
        timeout: 60_000,
        on_timeout: :kill_task
      )
      |> Stream.zip(paths)
      |> Enum.reduce(
        %{
          sources: [],
          games: 0,
          rejected: [],
          value_train: [],
          value_val: [],
          policy_train: [],
          policy_val: [],
          noul_train: [],
          noul_val: [],
          text_train: [],
          text_val: [],
          entity_value_train: [],
          entity_value_val: [],
          entity_policy_train: [],
          entity_policy_val: [],
          stats: empty_stats()
        },
        fn
          {{:ok, {:ok, g}}, _path}, acc ->
            split = g.split
            v_key = if split == :val, do: :value_val, else: :value_train
            p_key = if split == :val, do: :policy_val, else: :policy_train
            n_key = if split == :val, do: :noul_val, else: :noul_train
            t_key = if split == :val, do: :text_val, else: :text_train
            ev_key = if split == :val, do: :entity_value_val, else: :entity_value_train
            ep_key = if split == :val, do: :entity_policy_val, else: :entity_policy_train

            acc
            |> Map.update!(:sources, &Enum.uniq([g.source | &1]))
            |> Map.put(:games, acc.games + 1)
            |> Map.update!(v_key, &(g.values ++ &1))
            |> Map.update!(p_key, &(g.policies ++ &1))
            |> Map.update!(n_key, &(g.nouls ++ &1))
            |> Map.update!(t_key, &(g.texts ++ &1))
            |> Map.update!(ev_key, &(g.entity_values ++ &1))
            |> Map.update!(ep_key, &(g.entity_policies ++ &1))
            |> Map.update!(:stats, &merge_stats(&1, g.stats))

          {{:ok, {:error, reason, dec_count}}, path}, acc ->
            acc
            |> Map.put(:rejected, [{path, reason} | acc.rejected])
            |> Map.update!(:stats, &record_rejected(&1, reason, dec_count))

          {{:ok, {:error, reason}}, path}, acc ->
            acc
            |> Map.put(:rejected, [{path, reason} | acc.rejected])
            |> Map.update!(:stats, &record_rejected(&1, reason, nil))

          {other, path}, acc ->
            acc
            |> Map.put(:rejected, [{path, other} | acc.rejected])
            |> Map.update!(:stats, &record_rejected(&1, other, nil))
        end
      )

    result =
      per_game
      |> Map.put(:skipped, per_game.stats.skipped)
      |> Map.put(:gate_version, RecordingGate.receipt_version())

    result =
      if checked do
        expected = Enum.map(paths, &Map.fetch!(checked, &1)) |> Enum.sort()

        unless result.rejected == [] and
                 Enum.sort(Enum.map(result.sources, & &1.replay_sha256)) == expected,
               do: raise(ArgumentError, "dataset lost a checked source")

        Map.put(result, :checked_replays, expected)
      else
        result
      end

    if log? do
      IO.puts(format_stats(result))
    end

    result
  end

  @doc """
  Formats dataset extraction usage and skip-reason counts as a human-readable line.
  """
  def format_stats(%{games: games, rejected: rejected, stats: stats}) do
    rej_n = length(rejected)

    rej_detail =
      if rej_n == 0 do
        "rejected=0"
      else
        reasons = Map.get(stats, :rejected_reasons, %{})
        known_decs = Map.get(stats, :rejected_decisions_known, 0)
        known_games = Map.get(stats, :rejected_games_with_decision_count, 0)

        dec_part =
          cond do
            known_games == 0 -> ""
            known_games == rej_n -> ", rejected_decisions=#{known_decs}"
            true -> ", rejected_decisions>=#{known_decs} (#{known_games}/#{rej_n} games)"
          end

        "rejected=#{rej_n} (reasons={#{format_reason_counts(reasons)}}#{dec_part})"
      end

    "[Dataset] games=#{games} #{rej_detail} | " <>
      "decisions=#{stats.decisions_total} " <>
      "(policy=#{stats.used_policy}, noul=#{stats.used_noul}, value=#{stats.used_value}) | " <>
      "skipped={#{format_reason_counts(stats.skipped)}} | " <>
      "value_skipped={#{format_reason_counts(stats.value_skipped)}}"
  end

  defp format_reason_counts(counts) when map_size(counts) == 0, do: "none"

  defp format_reason_counts(counts) do
    counts
    |> Enum.sort_by(fn {k, _v} -> inspect(k) end)
    |> Enum.map_join(", ", fn {k, v} ->
      label = if is_atom(k), do: Atom.to_string(k), else: inspect(k)
      "#{label}: #{v}"
    end)
  end

  defp empty_stats do
    %{
      decisions_total: 0,
      used_policy: 0,
      used_noul: 0,
      used_value: 0,
      skipped: %{},
      value_skipped: %{},
      rejected_reasons: %{},
      rejected_decisions_known: 0,
      rejected_games_with_decision_count: 0
    }
  end

  defp record_rejected(stats, reason, dec_count) do
    stats =
      Map.update!(stats, :rejected_reasons, &Map.update(&1, reason, 1, fn c -> c + 1 end))

    if is_integer(dec_count) do
      stats
      |> Map.update!(:rejected_decisions_known, &(&1 + dec_count))
      |> Map.update!(:rejected_games_with_decision_count, &(&1 + 1))
    else
      stats
    end
  end

  defp merge_stats(a, b) do
    %{
      decisions_total: a.decisions_total + b.decisions_total,
      used_policy: a.used_policy + b.used_policy,
      used_noul: a.used_noul + b.used_noul,
      used_value: a.used_value + b.used_value,
      skipped: Map.merge(a.skipped, b.skipped, fn _k, v1, v2 -> v1 + v2 end),
      value_skipped: Map.merge(a.value_skipped, b.value_skipped, fn _k, v1, v2 -> v1 + v2 end),
      rejected_reasons:
        Map.merge(
          Map.get(a, :rejected_reasons, %{}),
          Map.get(b, :rejected_reasons, %{}),
          fn _k, v1, v2 -> v1 + v2 end
        ),
      rejected_decisions_known:
        Map.get(a, :rejected_decisions_known, 0) + Map.get(b, :rejected_decisions_known, 0),
      rejected_games_with_decision_count:
        Map.get(a, :rejected_games_with_decision_count, 0) +
          Map.get(b, :rejected_games_with_decision_count, 0)
    }
  end

  defp bump_skip(stats, reason) do
    %{stats | skipped: Map.update(stats.skipped, reason, 1, &(&1 + 1))}
  end

  defp bump_value_skip(stats, reason) do
    %{stats | value_skipped: Map.update(stats.value_skipped, reason, 1, &(&1 + 1))}
  end

  @doc """
  Deterministic deal-level split (`:train` or `:val`) keyed strictly by
  `(matchup_id, seed)` so both mirrored games of a deal (and any duplicate runs
  of the same deal across folders) always land on the same side.
  """
  def split_for_deal(matchup_id, seed, val_mod \\ 10)
      when is_integer(val_mod) and val_mod > 0 do
    if :erlang.phash2({matchup_id, seed}, val_mod) == 0, do: :val, else: :train
  end

  def save!(dataset, path) do
    File.mkdir_p!(Path.dirname(path))
    File.write!(path, :erlang.term_to_binary(dataset, [:compressed]))
    :ok
  end

  def load!(path, digest \\ nil) do
    expected = RecordingGate.receipt_version()
    ds = path |> File.read!() |> :erlang.binary_to_term()

    case ds do
      %{gate_version: ^expected} ->
        valid =
          case ds[:sources] do
            [_ | _] = sources ->
              is_binary(digest) and digest != "" and
                Enum.sort(Enum.map(sources, & &1[:replay_sha256])) == ds[:checked_replays] and
                Enum.all?(sources, fn
                  %{provenance: prov, store_digest: hash, replay_sha256: sha}
                  when is_binary(sha) and byte_size(sha) == 64 and is_binary(hash) and hash != "" ->
                    RecordingGate.check_receipt_provenance(prov) == :ok and
                      digest == hash

                  _ ->
                    false
                end)

            _ ->
              false
          end

        unless valid,
          do:
            raise(
              ArgumentError,
              "refusing dataset with missing or unapproved source or store mismatch"
            )

        ds

      %{gate_version: got} ->
        raise ArgumentError,
              "refusing dataset #{path}: gate_version=#{inspect(got)}, expected #{expected} (re-extract from verified recordings)"

      _ ->
        raise ArgumentError,
              "refusing unstamped legacy dataset #{path}: missing gate_version=#{expected} (re-extract from verified recordings)"
    end
  end

  # --- Per-Replay Extraction ---

  defp extract_replay(
         path,
         collect_text?,
         collect_entities?,
         entity_version,
         entities_only?,
         teacher_only?,
         include_substituted?,
         policy_backends,
         val_mod
       ) do
    case RecordingGate.load_source(path, nil) do
      {:ok, replay, source} ->
        winner = get_in(replay, [:result, :winner_player_id])
        outcome = get_in(replay, [:result, :outcome])

        if outcome not in [:win, "win"] or not is_binary(winner) do
          dec_count = Enum.count(Map.get(replay, :beats, []), &is_map(Map.get(&1, :decision)))
          {:error, :non_decisive, dec_count}
        else
          split = split_for_deal(replay.matchup_id, replay.seed, val_mod)

          {_last_proj, values, policies, nouls, texts, e_vals, e_pols, stats} =
            Enum.reduce(
              replay.beats,
              {replay.initial_projection, [], [], [], [], [], [], empty_stats()},
              fn beat, {prev_proj, vs, ps, ns, ts, evs, eps, st} ->
                {vs2, ps2, ns2, ts2, evs2, eps2, st2} =
                  extract_beat(
                    beat,
                    prev_proj,
                    winner,
                    collect_text?,
                    collect_entities?,
                    entity_version,
                    entities_only?,
                    teacher_only?,
                    include_substituted?,
                    policy_backends,
                    {vs, ps, ns, ts, evs, eps, st}
                  )

                next_proj = Map.get(beat, :projection) || prev_proj
                {next_proj, vs2, ps2, ns2, ts2, evs2, eps2, st2}
              end
            )

          {:ok,
           %{
             source: source,
             split: split,
             values: values,
             policies: policies,
             nouls: nouls,
             texts: texts,
             entity_values: e_vals,
             entity_policies: e_pols,
             stats: stats
           }}
        end

      {:error, reason} ->
        known_decs =
          case PremeAgents.Replay.load(path) do
            {:ok, r} -> Enum.count(Map.get(r, :beats, []), &is_map(Map.get(&1, :decision)))
            _ -> nil
          end

        {:error, reason, known_decs}
    end
  end

  @doc "Restore public annotations attached at decision time, absent in broadcast snapshots."
  def decision_projection(%{battlefield: bf} = proj, %{summoning_sick_ids: ids})
      when is_list(ids) do
    sick = MapSet.new(ids)

    %{
      proj
      | battlefield:
          Enum.map(bf, &Map.put(&1, :summoning_sick?, MapSet.member?(sick, &1.object_id)))
    }
  end

  def decision_projection(proj, _), do: proj

  defp extract_beat(
         beat,
         pre_proj,
         winner,
         collect_text?,
         collect_entities?,
         entity_version,
         entities_only?,
         teacher_only?,
         include_substituted?,
         policy_backends,
         {vs, ps, ns, ts, evs, eps, st}
       ) do
    dec = Map.get(beat, :decision)

    if not is_map(dec) do
      {vs, ps, ns, ts, evs, eps, st}
    else
      st = %{st | decisions_total: st.decisions_total + 1}
      proj = decision_projection(pre_proj, dec)

      substituted? =
        Map.get(dec, :substituted?, false) == true or not is_nil(Map.get(dec, :recovery))

      gate_skip =
        cond do
          not is_map(proj) -> :missing_projection
          Map.get(dec, :fallback?, false) == true -> :fallback
          not is_nil(Map.get(dec, :rolled_back_by)) -> :rolled_back
          not include_substituted? and substituted? -> :substituted
          teacher_only? and Map.get(dec, :backend) == :heuristic -> :heuristic_backend
          true -> nil
        end

      if gate_skip != nil do
        st2 = st |> bump_skip(gate_skip) |> bump_value_skip(gate_skip)
        {vs, ps, ns, ts, evs, eps, st2}
      else
        pid = Map.get(dec, :player_id)
        kind = Map.get(dec, :kind)
        metric = Map.get(dec, :metric)
        backend = Map.get(dec, :backend)
        won? = pid == winner
        y_win = if won?, do: 1.0, else: 0.0
        turn = Map.get(proj, :turn_number, 0)
        allow_policy? = is_nil(policy_backends) or backend in policy_backends

        entities =
          cond do
            not collect_entities? -> nil
            entity_version == :v2 -> EntityFeatures.indexed_entities(proj, pid)
            true -> EntityFeatures.extract_entities(proj, pid)
          end

        # Value example from every non-trivial turn>=1 decision beat (includes both seats for coverage!)
        {vs, evs, st} =
          if turn >= 1 and kind not in [:play_draw, :mulligan, :mulligan_bottom] do
            s_vec = Features.state_features(proj, pid)

            evs2 =
              case entities do
                {e_stats, e_texts} ->
                  [
                    %{s_vec: s_vec, e_stats: e_stats, e_texts: e_texts, y: y_win, weight: 1.0}
                    | evs
                  ]

                {e_stats, e_texts, _names, _ztags, _ids} ->
                  [
                    %{s_vec: s_vec, e_stats: e_stats, e_texts: e_texts, y: y_win, weight: 1.0}
                    | evs
                  ]

                nil ->
                  evs
              end

            vs2 = if entities_only?, do: vs, else: [{s_vec, y_win} | vs]
            {vs2, evs2, %{st | used_value: st.used_value + 1}}
          else
            {vs, evs, bump_value_skip(st, :pregame_or_turn_zero)}
          end

        cond do
          not allow_policy? ->
            {vs, ps, ns, ts, evs, eps, bump_skip(st, :filtered_backend)}

          multi_step_decision?(dec) ->
            {vs, ps, ns, ts, evs, eps, bump_skip(st, :multi_step)}

          metric == :probability ->
            case extract_choice_example(proj, pid, dec, won?, collect_text?, entities) do
              {:ok, pol_ex, txt_ex, epol_ex} ->
                ts2 = if txt_ex, do: [txt_ex | ts], else: ts
                eps2 = if epol_ex, do: [epol_ex | eps], else: eps
                ps2 = if entities_only?, do: ps, else: [pol_ex | ps]
                {vs, ps2, ns, ts2, evs, eps2, %{st | used_policy: st.used_policy + 1}}

              {:skip, reason} ->
                {vs, ps, ns, ts, evs, eps, bump_skip(st, reason)}
            end

          metric == :yes_no ->
            case extract_noul_example(proj, pid, dec, won?) do
              {:ok, noul_ex} ->
                {vs, ps, [noul_ex | ns], ts, evs, eps, %{st | used_noul: st.used_noul + 1}}

              {:skip, reason} ->
                {vs, ps, ns, ts, evs, eps, bump_skip(st, reason)}
            end

          true ->
            {vs, ps, ns, ts, evs, eps, bump_skip(st, :unsupported_metric)}
        end
      end
    end
  end

  defp multi_step_decision?(dec) do
    opts = Map.get(dec, :options) || []
    subs = Map.get(dec, :sub_decisions)
    opts == [] and is_list(subs) and subs != [] and is_nil(Map.get(dec, :choice_probabilities))
  end

  defp extract_choice_example(proj, pid, dec, won?, collect_text?, entities) do
    kind = Map.get(dec, :kind)
    prs = Map.get(dec, :prompt_requests, []) || []

    if kind == :play_draw do
      {:skip, :play_draw}
    else
      case prs do
        [%{questions: qs, observation: obs} | _] when is_map(qs) ->
          case Map.to_list(qs) do
            [{_qkey, qobj}] ->
              crit = Map.get(qobj, "criteria") || Map.get(qobj, :criteria)

              cond do
                not is_map(crit) or map_size(crit) == 0 ->
                  {:skip, :missing_options}

                map_size(crit) not in 2..16 ->
                  {:skip, :option_count_out_of_range}

                true ->
                  case align_choice(crit, dec) do
                    {:ok, aligned} ->
                      build_choice_examples(
                        proj,
                        pid,
                        kind,
                        obs,
                        aligned,
                        won?,
                        collect_text?,
                        entities
                      )

                    :skip ->
                      {:skip, choice_alignment_skip_reason(dec)}
                  end
              end

            _ ->
              {:skip, :prompt_mismatch}
          end

        _ ->
          {:skip, :missing_prompt}
      end
    end
  end

  defp choice_alignment_skip_reason(%{choice_probabilities: probs}) when not is_nil(probs),
    do: :alignment_mismatch

  defp choice_alignment_skip_reason(dec) do
    case Map.get(dec, :options) do
      opts when is_list(opts) and opts != [] -> :missing_choice_probabilities
      _ -> :missing_options
    end
  end

  defp build_choice_examples(proj, pid, kind, obs, aligned, won?, collect_text?, entities) do
    opt_texts = Enum.map(aligned, &elem(&1, 0))
    probs = normalize_probs(Enum.map(aligned, &elem(&1, 1)))
    {s_vec, combined_rows} = Features.featurize_options(proj, pid, kind, opt_texts)

    pol_ex = %{
      kind: kind,
      rows: combined_rows,
      probs: probs,
      won?: won?
    }

    txt_ex =
      if collect_text? do
        %{
          kind: kind,
          obs: compact_obs(obs),
          opt_texts: opt_texts,
          rows: combined_rows,
          probs: probs,
          won?: won?
        }
      else
        nil
      end

    epol_ex =
      case entities do
        {e_stats, e_texts} ->
          %{
            kind: kind,
            s_vec: s_vec,
            e_stats: e_stats,
            e_texts: e_texts,
            opt_rows: combined_rows,
            opt_texts: opt_texts,
            probs: probs,
            won?: won?,
            weight: if(won?, do: 1.25, else: 0.85)
          }

        {e_stats, e_texts, safe_names, zone_tags, ids} ->
          opt_links =
            EntityFeatures.indexed_links(opt_texts, safe_names, zone_tags, ids, 16)

          %{
            kind: kind,
            s_vec: s_vec,
            e_stats: e_stats,
            e_texts: e_texts,
            opt_rows: combined_rows,
            opt_texts: opt_texts,
            opt_links: opt_links,
            probs: probs,
            won?: won?,
            weight: if(won?, do: 1.25, else: 0.85)
          }

        nil ->
          nil
      end

    {:ok, pol_ex, txt_ex, epol_ex}
  end

  defp extract_noul_example(proj, pid, dec, won?) do
    kind = Map.get(dec, :kind)

    case Map.get(dec, :yes_prob) do
      p when is_number(p) and p >= 0.0 and p <= 1.0 ->
        question =
          with [%{questions: qs} | _] <- Map.get(dec, :prompt_requests),
               [%{"instructions" => text}] when is_binary(text) <- Map.values(qs) do
            text
          else
            _ -> Map.get(dec, :question, "")
          end

        vec = Features.noul_features(proj, pid, kind, question)
        {:ok, %{kind: kind, vec: vec, prob: p * 1.0, won?: won?}}

      _ ->
        {:skip, :missing_yes_probability}
    end
  end

  @doc """
  Join a single choice prompt to its recorded distribution strictly by shuffled
  option key (`choice_probabilities`). Malformed or unkeyed records are skipped;
  display-label fallback matching is disabled so duplicate labels or truncated
  display lists can never misassign probabilities.
  """
  def align_choice(crit, %{choice_probabilities: probs}) do
    if is_map(probs) and map_size(probs) == map_size(crit) and
         Enum.all?(crit, fn {k, _} -> is_number(probs[k]) and probs[k] >= 0 and probs[k] <= 1 end) and
         Enum.sum(Map.values(probs)) > 0 do
      {:ok, Enum.map(Enum.sort(crit), fn {k, text} -> {text, probs[k]} end)}
    else
      :skip
    end
  end

  def align_choice(_, _), do: :skip

  defp normalize_probs(probs) do
    sum = Enum.sum(probs)

    if sum > 1.0e-8,
      do: Enum.map(probs, &(&1 / sum)),
      else: List.duplicate(1.0 / length(probs), length(probs))
  end

  defp compact_obs(obs) when is_binary(obs) do
    PremeMl.BumblebeeBot.compact_obs(obs, :role)
  end

  defp compact_obs(_), do: ""
end

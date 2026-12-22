defmodule PremeMl.Dataset do
  @moduledoc """
  Parallel dataset extractor turning recorded `PremeAgents.Replay` `.json.gz`
  files into training/validation datasets for:
    * Value models (`state_vec -> win_prob`)
    * Policy / action-ranking models (`(state_vec, opt_vecs) -> soft teacher probs`)
    * Binary `noul` models (`noul_vec -> yes_prob`)
    * Bumblebee text-scoring models (`obs_text, opt_texts -> soft teacher probs`)

  Splits strictly by game ID hash so no game leaks across train and validation.
  """

  alias PremeMl.RecordingGate
  alias PremeMl.EntityFeatures
  alias PremeMl.Features

  @doc """
  Extracts verified recordings. Files without matching verification receipts appear in `:rejected`.

  Options:
    * `:max_replays` — optional cap (default `:all`)
    * `:collect_text?` — include compact text pairs for Bumblebee (default `false`)
    * `:collect_entities?` — include per-object entity stats & universal rules texts for EntityBot (default `false`)
    * `:teacher_only?` — only keep decisions from non-heuristic models (default `true`)
    * `:val_mod` — hash modulo for validation split (default `10`, i.e. 10% val)
  """
  def extract(run_dirs, opts \\ []) when is_list(run_dirs) do
    max_replays = Keyword.get(opts, :max_replays, :all)
    collect_text? = Keyword.get(opts, :collect_text?, false)
    collect_entities? = Keyword.get(opts, :collect_entities?, false)
    entity_version = Keyword.get(opts, :entity_version, :v1)
    entities_only? = Keyword.get(opts, :entities_only?, false)
    teacher_only? = Keyword.get(opts, :teacher_only?, true)
    include_substituted? = Keyword.get(opts, :include_substituted?, false)
    policy_backends = Keyword.get(opts, :policy_backends)
    val_mod = Keyword.get(opts, :val_mod, 10)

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
          entity_policy_val: []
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
            |> Map.put(:games, acc.games + 1)
            |> Map.update!(v_key, &(g.values ++ &1))
            |> Map.update!(p_key, &(g.policies ++ &1))
            |> Map.update!(n_key, &(g.nouls ++ &1))
            |> Map.update!(t_key, &(g.texts ++ &1))
            |> Map.update!(ev_key, &(g.entity_values ++ &1))
            |> Map.update!(ep_key, &(g.entity_policies ++ &1))

          {{:ok, {:error, reason}}, path}, acc ->
            %{acc | rejected: [{path, reason} | acc.rejected]}

          {other, path}, acc ->
            %{acc | rejected: [{path, other} | acc.rejected]}
        end
      )

    per_game
  end

  def save!(dataset, path) do
    File.mkdir_p!(Path.dirname(path))
    File.write!(path, :erlang.term_to_binary(dataset, [:compressed]))
    :ok
  end

  def load!(path) do
    path |> File.read!() |> :erlang.binary_to_term()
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
    case RecordingGate.load(path) do
      {:ok, replay} ->
        winner = get_in(replay, [:result, :winner_player_id])
        outcome = get_in(replay, [:result, :outcome])

        if outcome not in [:win, "win"] or not is_binary(winner) do
          {:error, :non_decisive}
        else
          game_key = "#{replay.matchup_id}:#{replay.id}:#{replay.seed}"
          split = if :erlang.phash2(game_key, val_mod) == 0, do: :val, else: :train

          {_last_proj, values, policies, nouls, texts, e_vals, e_pols} =
            Enum.reduce(
              replay.beats,
              {replay.initial_projection, [], [], [], [], [], []},
              fn beat, {prev_proj, vs, ps, ns, ts, evs, eps} ->
                {vs2, ps2, ns2, ts2, evs2, eps2} =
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
                    {vs, ps, ns, ts, evs, eps}
                  )

                next_proj = Map.get(beat, :projection) || prev_proj
                {next_proj, vs2, ps2, ns2, ts2, evs2, eps2}
              end
            )

          {:ok,
           %{
             split: split,
             values: values,
             policies: policies,
             nouls: nouls,
             texts: texts,
             entity_values: e_vals,
             entity_policies: e_pols
           }}
        end

      {:error, _} = error ->
        error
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
         {vs, ps, ns, ts, evs, eps}
       ) do
    dec = Map.get(beat, :decision)
    proj = decision_projection(pre_proj, dec)

    substituted? =
      Map.get(dec || %{}, :substituted?, false) == true or
        not is_nil(Map.get(dec || %{}, :recovery))

    cond do
      not is_map(dec) or not is_map(proj) ->
        {vs, ps, ns, ts, evs, eps}

      Map.get(dec, :fallback?, false) == true ->
        {vs, ps, ns, ts, evs, eps}

      not is_nil(Map.get(dec, :rolled_back_by)) ->
        {vs, ps, ns, ts, evs, eps}

      not include_substituted? and substituted? ->
        {vs, ps, ns, ts, evs, eps}

      teacher_only? and Map.get(dec, :backend) == :heuristic ->
        {vs, ps, ns, ts, evs, eps}

      true ->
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
        {vs, evs} =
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
            {vs2, evs2}
          else
            {vs, evs}
          end

        case {metric, allow_policy?} do
          {:probability, true} ->
            case extract_choice_example(proj, pid, dec, won?, collect_text?, entities) do
              {:ok, pol_ex, txt_ex, epol_ex} ->
                ts2 = if txt_ex, do: [txt_ex | ts], else: ts
                eps2 = if epol_ex, do: [epol_ex | eps], else: eps
                ps2 = if entities_only?, do: ps, else: [pol_ex | ps]
                {vs, ps2, ns, ts2, evs, eps2}

              :skip ->
                {vs, ps, ns, ts, evs, eps}
            end

          {:yes_no, true} ->
            case extract_noul_example(proj, pid, dec, won?) do
              {:ok, noul_ex} -> {vs, ps, [noul_ex | ns], ts, evs, eps}
              :skip -> {vs, ps, ns, ts, evs, eps}
            end

          _ ->
            {vs, ps, ns, ts, evs, eps}
        end
    end
  end

  defp extract_choice_example(proj, pid, dec, won?, collect_text?, entities) do
    kind = Map.get(dec, :kind)
    prs = Map.get(dec, :prompt_requests, []) || []

    with true <- kind != :play_draw,
         [%{questions: qs, observation: obs} | _] when is_map(qs) <- prs,
         [{_qkey, qobj}] <- Map.to_list(qs),
         crit when is_map(crit) and map_size(crit) in 2..16 <-
           Map.get(qobj, "criteria") || Map.get(qobj, :criteria),
         {:ok, aligned} <- align_choice(crit, dec) do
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
    else
      _ -> :skip
    end
  end

  defp extract_noul_example(proj, pid, dec, won?) do
    opts = Map.get(dec, :options, []) || []
    kind = Map.get(dec, :kind)

    question =
      with [%{questions: qs} | _] <- Map.get(dec, :prompt_requests),
           [%{"instructions" => text}] when is_binary(text) <- Map.values(qs) do
        text
      else
        _ -> Map.get(dec, :question, "")
      end

    yes_opt =
      Enum.find(opts, fn o ->
        lbl = String.downcase(to_string(Map.get(o, :label, "")))

        String.starts_with?(lbl, "keep") or lbl == "yes" or String.starts_with?(lbl, "pay") or
          lbl == "top"
      end)

    case yes_opt do
      %{prob: p} when is_number(p) ->
        vec = Features.noul_features(proj, pid, kind, question)
        {:ok, %{kind: kind, vec: vec, prob: p * 1.0, won?: won?}}

      _ ->
        :skip
    end
  end

  @doc """
  Join a single choice prompt to its recorded distribution by shuffled key.
  Malformed keyed records are skipped. Only pre-key replays use the
  historical approximate matching of display labels.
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

  def align_choice(crit, %{options: opts}) when length(opts) == map_size(crit),
    do: align_criteria_with_probs(crit, opts)

  def align_choice(_, _), do: :skip

  # Legacy traces lack keys.
  # Both lists have identical length K; we match via normalized label/card-name overlap.
  defp align_criteria_with_probs(crit, opts) do
    crit_vals =
      crit
      |> Enum.sort_by(&elem(&1, 0))
      |> Enum.map(&elem(&1, 1))

    # Build remaining pool of opts {idx, label, prob}
    pool =
      opts
      |> Enum.with_index()
      |> Enum.map(fn {o, i} -> {i, to_string(Map.get(o, :label, "")), Map.get(o, :prob, 0.0)} end)

    if Enum.any?(pool, fn {_, _, p} -> not is_number(p) end) do
      :skip
    else
      # Greedy best-match bipartite matching from criteria strings to option labels
      {matched, _rem} =
        Enum.reduce(crit_vals, {[], pool}, fn ctext, {acc, rem_pool} ->
          case Enum.max_by(rem_pool, fn {_, lbl, _} -> match_score(ctext, lbl) end, fn -> nil end) do
            nil ->
              {acc, rem_pool}

            {idx, _lbl, prob} = best ->
              if match_score(ctext, elem(best, 1)) > 0 do
                {[{ctext, prob * 1.0} | acc], Enum.reject(rem_pool, &(elem(&1, 0) == idx))}
              else
                {acc, rem_pool}
              end
          end
        end)

      if length(matched) == length(crit_vals) do
        {:ok, Enum.reverse(matched)}
      else
        :skip
      end
    end
  end

  defp match_score(ctext, lbl) do
    c = String.downcase(ctext)
    l = String.downcase(lbl)

    cond do
      c == l ->
        1000

      l == "pass priority" and String.starts_with?(c, "pass priority") ->
        950

      String.starts_with?(l, "hold back") and String.starts_with?(c, "do not attack") ->
        950

      String.starts_with?(l, "no blocks") and String.starts_with?(c, "do not block") ->
        950

      String.starts_with?(l, "play ") and String.starts_with?(c, "play land:") ->
        name = String.trim_leading(l, "play ")
        if String.contains?(c, name), do: 900 + String.length(name), else: 0

      String.starts_with?(l, "bottom ") ->
        name = String.trim_leading(l, "bottom ")
        if String.contains?(c, name), do: 850 + String.length(name), else: 0

      String.starts_with?(l, "choose ") ->
        name = String.trim_leading(l, "choose ")
        if String.contains?(c, name), do: 850 + String.length(name), else: 0

      String.starts_with?(l, "cast ") and
          (String.starts_with?(c, "cast:") or String.starts_with?(c, "cast ")) ->
        name =
          l
          |> String.trim_leading("cast ")
          |> String.replace(~r/\s*\(\d+\/\d+\).*$/, "")
          |> String.replace(~r/\s*\[.*$/, "")
          |> String.trim()

        if name != "" and String.contains?(c, name), do: 880 + String.length(name), else: 0

      String.starts_with?(l, "activate ") and
          (String.starts_with?(c, "activate ") or String.starts_with?(c, "activate:")) ->
        name =
          l
          |> String.trim_leading("activate ")
          |> String.split(":")
          |> hd()
          |> String.trim()

        if name != "" and String.contains?(c, name),
          do: 820 + String.length(name),
          else: token_overlap(c, l)

      String.contains?(c, l) and String.length(l) >= 3 ->
        700 + String.length(l)

      true ->
        token_overlap(c, l)
    end
  end

  defp token_overlap(c, l) do
    l_toks =
      l
      |> String.replace(~r/[^a-z0-9\s]/, " ")
      |> String.split()
      |> Enum.filter(&(String.length(&1) >= 2))
      |> MapSet.new()

    if MapSet.size(l_toks) == 0 do
      0
    else
      c_toks =
        c
        |> String.replace(~r/[^a-z0-9\s]/, " ")
        |> String.split()
        |> MapSet.new()

      hits = MapSet.size(MapSet.intersection(l_toks, c_toks))
      if hits == 0, do: 0, else: round(hits * 100 / MapSet.size(l_toks))
    end
  end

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

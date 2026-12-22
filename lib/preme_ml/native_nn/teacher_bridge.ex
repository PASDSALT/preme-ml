defmodule PremeMl.NativeNN.TeacherBridge do
  @moduledoc """
  Converts verified `PremeAgents.Replay` `.json.gz` files (such as `data/runs/gemini-v18/`)
  into clean `PremeMl.Native` v2 training examples `(request, probabilities, selected,
  value_target, step_subcount)` at `$0` API cost.

  Safeguards:
    * Replays each game through `PremeAgents.play/3` with strict alignment checks
      (matching viewer, kind, questions, and observation — discarding the entire game on divergence).
    * Uses `PremeMl.NativeState.labels/2` for exact probability alignment (never
      greedy pretty-text joins).
    * Handles `metric: :yes_no` directly (`:mulligan`, `:confirm_may`, `:choose_kicker`,
      `:choose_buyback`).
    * Decomposes joint combat distributions (`:attackers`, `:blockers`) into `Native`
      sequential per-creature steps via exact chain-rule conditionals
      `P(a_i | assigned_{<i})`.
    * Splits strictly by deal `(matchup_id, seed)` via `PremeMl.Dataset.split_for_deal/3`,
      so mirrored games of the same deal (even across different folders) always land
      on the same side of `:train` vs `:val`.
  """

  alias PremeMl.Dataset
  alias PremeMl.RecordingGate
  alias PremeMl.Native.State
  alias PremeMl.NativeState

  @doc """
  Extracts native v2 training & validation rows from a list of `.json.gz` replay
  paths using a loaded `suite.etf` (`{matches, setup}`).

  Options:
    * `:teachers` — list of allowed backend atoms/strings (default `[:gemini, :jev, "gemini", "jev"]`,
      or `:all`)
    * `:max_concurrency` — parallel replay workers (default `6`)
    * `:max_replays` — optional cap (default `:all`)
    * `:include_substituted?` — include decisions flagged `substituted?: true` or
      with non-nil `recovery` metadata (default `false`, excluding substituted
      decisions from imitation labels by default)
    * `:val_mod` — hash modulo for validation split (default `10`, shared with `PremeMl.Dataset`)
  """
  def extract_replays(paths, {matches, setup}, opts \\ []) when is_list(paths) do
    teachers = Keyword.get(opts, :teachers, :all)
    concurrency = Keyword.get(opts, :max_concurrency, 6)
    max_replays = Keyword.get(opts, :max_replays, :all)
    include_substituted? = Keyword.get(opts, :include_substituted?, false)
    val_mod = Keyword.get(opts, :val_mod, 10)
    log? = Keyword.get(opts, :log?, true)

    digest = Preme.CardStore.snapshot_digest(setup[:card_store])

    selected_paths =
      paths
      |> Enum.sort()
      |> then(fn ps -> if is_integer(max_replays), do: Enum.take(ps, max_replays), else: ps end)

    results =
      selected_paths
      |> Task.async_stream(
        fn path ->
          extract_one(path, matches, setup, teachers, include_substituted?, digest, val_mod)
        end,
        max_concurrency: concurrency,
        timeout: 180_000,
        on_timeout: :kill_task
      )
      |> Enum.reduce(
        %{
          games_total: 0,
          games_complete: 0,
          train_rows: [],
          val_rows: [],
          train_extra_value: [],
          val_extra_value: [],
          status_counts: %{}
        },
        fn
          {:ok, {:ok, split, status, rows, extra_v}}, acc ->
            rk = if split == :val, do: :val_rows, else: :train_rows
            vk = if split == :val, do: :val_extra_value, else: :train_extra_value

            acc
            |> Map.update!(:games_total, &(&1 + 1))
            |> Map.update!(:games_complete, &(&1 + if(status == :complete, do: 1, else: 0)))
            |> Map.update!(rk, &(rows ++ &1))
            |> Map.update!(vk, &(extra_v ++ &1))
            |> Map.update!(:status_counts, &Map.update(&1, status, 1, fn c -> c + 1 end))

          {:exit, reason}, acc ->
            Map.update!(
              acc,
              :status_counts,
              &Map.update(&1, {:task_exit, reason}, 1, fn c -> c + 1 end)
            )
        end
      )

    if log? do
      IO.puts(
        "[TeacherBridge] games=#{results.games_total} complete=#{results.games_complete} | " <>
          "train_rows=#{length(results.train_rows)} val_rows=#{length(results.val_rows)} | " <>
          "status=#{inspect(results.status_counts)}"
      )
    end

    results
  end

  @doc """
  Decomposes a joint combat distribution (`plan_probs = [{plan_map, prob}, ...]`)
  and `chosen_plan` into `Native` sequential per-creature rows via exact
  chain-rule conditionals `P(a_i | assigned_{<i})`.

  Automatically restores symmetry when `PremeAgents.CoordinatedDecision`
  collapsed identical creatures into one representative plan so symmetric
  creatures never receive contradictory labels.
  """
  def decompose_joint_combat(state, kind, candidates, plan_probs, chosen_plan, value_target)
      when kind in [:declare_attackers, :declare_blockers] and is_list(candidates) do
    plan_probs = symmetrize_deduped_plans(state, candidates, plan_probs)

    # Collect all observed legal choices per candidate across the legal plans
    targets_by_cand =
      Enum.reduce(plan_probs, %{}, fn {plan, _p}, acc ->
        Enum.reduce(candidates, acc, fn cid, m ->
          val = Map.get(plan, cid)
          Map.update(m, cid, MapSet.new([val]), &MapSet.put(&1, val))
        end)
      end)

    {emitted_rev, _prefix_cands, _assigned} =
      Enum.reduce_while(candidates, {[], [], %{}}, fn cid, {acc, prefix, assigned} ->
        consistent =
          Enum.filter(plan_probs, fn {plan, _p} ->
            Enum.all?(prefix, fn pc -> Map.get(plan, pc) == Map.get(assigned, pc) end)
          end)

        mass = Enum.sum_by(consistent, &elem(&1, 1))
        chosen_val = Map.get(chosen_plan, cid)

        if mass < 1.0e-6 do
          {:halt, {acc, prefix, assigned}}
        else
          raw_choices =
            targets_by_cand
            |> Map.get(cid, MapSet.new([nil]))
            |> MapSet.put(chosen_val)
            |> MapSet.to_list()
            |> Enum.sort_by(fn
              nil -> {0, nil}
              other -> {1, other}
            end)

          next_assigned =
            if is_nil(chosen_val), do: assigned, else: Map.put(assigned, cid, chosen_val)

          if length(raw_choices) < 2 do
            {:cont, {acc, [cid | prefix], next_assigned}}
          else
            probs =
              Enum.map(raw_choices, fn a ->
                p =
                  consistent
                  |> Enum.filter(fn {plan, _} -> Map.get(plan, cid) == a end)
                  |> Enum.sum_by(&elem(&1, 1))

                p / mass
              end)

            z = Enum.sum(probs)
            probs = if z > 0, do: Enum.map(probs, &(&1 / z)), else: uniform(length(raw_choices))
            sel = Enum.find_index(raw_choices, &(&1 === chosen_val)) || 0

            req = %{
              state: state,
              kind: kind,
              source: cid,
              assigned: assigned,
              actions: raw_choices
            }

            row = %{
              request: req,
              selected: sel,
              answer: Enum.fetch!(raw_choices, sel),
              probabilities: probs,
              value_target: value_target,
              step_subcount: 1
            }

            {:cont, {[row | acc], [cid | prefix], next_assigned}}
          end
        end
      end)

    rows = Enum.reverse(emitted_rev)
    subcount = max(1, length(rows))
    Enum.map(rows, &%{&1 | step_subcount: subcount})
  end

  defp symmetrize_deduped_plans(state, candidates, plan_probs) do
    nodes = state[:nodes] || %{}

    sym_groups =
      candidates
      |> Enum.group_by(fn cid ->
        case Map.get(nodes, cid) do
          nil -> {:unique, cid}
          n -> Map.drop(n, [:position])
        end
      end)
      |> Map.values()
      |> Enum.filter(&(length(&1) >= 2))

    if sym_groups == [] do
      plan_probs
    else
      existing = MapSet.new(plan_probs, &elem(&1, 0))

      plan_probs
      |> Enum.reduce(%{}, fn {plan, prob}, acc ->
        orbit = plan_symmetry_orbit(plan, sym_groups, 24)

        expanded =
          if length(orbit) > 1 and
               Enum.all?(orbit, fn p2 -> p2 == plan or not MapSet.member?(existing, p2) end) do
            share = prob / length(orbit)
            Enum.map(orbit, &{&1, share})
          else
            [{plan, prob}]
          end

        Enum.reduce(expanded, acc, fn {p2, pr}, m ->
          Map.update(m, p2, pr, &(&1 + pr))
        end)
      end)
      |> Map.to_list()
    end
  end

  defp plan_symmetry_orbit(plan, sym_groups, cap) do
    Enum.reduce(sym_groups, [plan], fn group, acc ->
      if length(acc) >= cap do
        acc
      else
        Enum.flat_map(acc, fn p ->
          vals = Enum.map(group, &Map.get(p, &1))

          if length(Enum.uniq(vals)) <= 1 do
            [p]
          else
            vals
            |> unique_permutations(max(1, div(cap, max(1, length(acc)))))
            |> Enum.map(fn perm ->
              Enum.zip(group, perm)
              |> Enum.reduce(p, fn {cid, v}, pm ->
                if is_nil(v), do: Map.delete(pm, cid), else: Map.put(pm, cid, v)
              end)
            end)
          end
        end)
        |> Enum.uniq()
        |> Enum.take(cap)
      end
    end)
  end

  defp unique_permutations([], _cap), do: [[]]
  defp unique_permutations([x], _cap), do: [[x]]

  defp unique_permutations(list, cap) do
    list
    |> Enum.uniq()
    |> Enum.reduce_while([], fn elem, acc ->
      rest = List.delete(list, elem)
      rem_cap = cap - length(acc)

      if rem_cap <= 0 do
        {:halt, acc}
      else
        sub = Enum.map(unique_permutations(rest, rem_cap), &[elem | &1])
        {:cont, acc ++ Enum.take(sub, rem_cap)}
      end
    end)
  end

  # --- Single Replay Recovery ---

  defp extract_one(path, matches, setup, teachers, include_substituted?, digest, val_mod) do
    case RecordingGate.load(path, digest) do
      {:ok, r} ->
        split = Dataset.split_for_deal(r.matchup_id, r.seed, val_mod)
        winner = get_in(r, [:result, :winner_player_id])
        outcome = get_in(r, [:result, :outcome])

        if outcome not in [:win, "win"] or not is_binary(winner) do
          {:ok, split, :non_decisive, [], []}
        else
          matched =
            Enum.find(matches, fn {mid, _, _} -> mid == r.matchup_id end) ||
              (
                m_idx = div(r.seed - 31_000_000, 1000)
                if m_idx >= 0, do: Enum.at(matches, m_idx), else: nil
              )

          case matched do
            {_mid, d1, d2} ->
              replay_game(split, r, d1, d2, setup, winner, teachers, include_substituted?)

            _ ->
              {:ok, split, :unknown_matchup, [], []}
          end
        end

      {:error, reason} ->
        {:ok, :train, {:verification_failed, reason}, [], []}
    end
  end

  defp replay_game(split, r, d1, d2, setup, winner, teachers, include_substituted?) do
    ds =
      for b <- r.beats, d = b.decision, is_map(d), d.prompt_requests != [] do
        d
      end
      |> Enum.flat_map(fn d ->
        if d.options == [] and is_list(d.sub_decisions) and
             length(d.sub_decisions) == length(d.prompt_requests) do
          Enum.zip_with(d.sub_decisions, d.prompt_requests, fn sub, pr ->
            %{
              d
              | options: sub.options,
                prompt_requests: [pr],
                fallback?: Map.get(sub, :fallback?, false) or Map.get(d, :fallback?, false)
            }
          end)
        else
          [d]
        end
      end)

    ref_ds = make_ref()
    ref_rows = make_ref()
    ref_ev = make_ref()
    ref_mismatch = make_ref()
    Process.put(ref_ds, ds)
    Process.put(ref_rows, [])
    Process.put(ref_ev, [])
    Process.put(ref_mismatch, nil)
    store = setup[:card_store]

    scorer = fn req ->
      case Process.get(ref_mismatch) do
        nil ->
          case score_replay_step(
                 req,
                 ref_ds,
                 ref_rows,
                 store,
                 winner,
                 teachers,
                 include_substituted?
               ) do
            {:ok, answers} ->
              {:ok, answers}

            {:mismatch, reason} ->
              Process.put(ref_mismatch, reason)
              {:error, {:replay_mismatch, reason}}
          end

        reason ->
          {:error, {:replay_mismatch, reason}}
      end
    end

    opts =
      [
        id: r.id,
        matchup_id: r.matchup_id,
        seed: r.seed,
        max_turns: 60,
        max_steps: 1500,
        seat1_backend: :local,
        seat1_name: r.seats["seat1"].display_name,
        seat1_model: r.seats["seat1"].model,
        seat1_client_opts: [local_scorer: scorer],
        seat2_backend: :local,
        seat2_name: r.seats["seat2"].display_name,
        seat2_model: r.seats["seat2"].model,
        seat2_client_opts: [local_scorer: scorer]
      ] ++ setup

    {status, rows, extra_v} =
      try do
        st =
          try do
            case PremeAgents.play(d1, d2, opts) do
              {:ok, out} ->
                cond do
                  mismatch = Process.get(ref_mismatch) ->
                    mismatch

                  total_fallbacks(out) > 0 ->
                    :fallback

                  Process.get(ref_ds) == [] and out.winner_player_id == winner ->
                    :complete

                  true ->
                    :partial
                end

              {:error, reason} ->
                Process.get(ref_mismatch) || {:play_error, reason}
            end
          rescue
            e ->
              {:exception, e.__struct__, Exception.message(e)}
          end

        {st, Enum.reverse(Process.get(ref_rows, [])), Enum.reverse(Process.get(ref_ev, []))}
      after
        Process.delete(ref_ds)
        Process.delete(ref_rows)
        Process.delete(ref_ev)
        Process.delete(ref_mismatch)
      end

    if status == :complete do
      {:ok, split, status, rows, extra_v}
    else
      {:ok, split, status, [], []}
    end
  end

  defp score_replay_step(req, ref_ds, ref_rows, store, winner, teachers, include_substituted?) do
    case Process.get(ref_ds) do
      [] ->
        {:mismatch, :extra}

      [d | rest] ->
        Process.put(ref_ds, rest)

        with :ok <- check_not_fallback(d),
             :ok <- check_kind(req, d),
             :ok <- check_indexed(req, d),
             {:ok, pr} <- check_single_prompt(d),
             {:ok, k, q} <- check_single_question(req),
             :ok <- check_questions_match(pr, req),
             :ok <- check_observation_match(pr, req),
             {:ok, chosen} <- check_chosen(d),
             {:ok, ans, chosen_key_or_bool} <- build_replay_answer(q, req, chosen) do
          substituted? =
            Map.get(d, :substituted?, false) == true or not is_nil(Map.get(d, :recovery))

          if teacher_allowed?(d.backend, teachers) and chosen_key_or_bool != nil and
               is_nil(Map.get(d, :rolled_back_by)) and (include_substituted? or not substituted?) do
            vt = if req.proj.viewer_id == winner, do: 1.0, else: 0.0
            new_rows = convert_decision(req, d, chosen_key_or_bool, store, vt)

            if new_rows != [] do
              Process.put(ref_rows, new_rows ++ Process.get(ref_rows))
            end
          end

          {:ok, %{k => ans}}
        end
    end
  end

  defp check_not_fallback(d) do
    if Map.get(d, :fallback?, false) == true, do: {:mismatch, :fallback}, else: :ok
  end

  defp check_kind(req, d) do
    if req.proj.viewer_id == d.player_id and req.kind == d.kind,
      do: :ok,
      else: {:mismatch, :kind}
  end

  defp check_indexed(req, d) do
    if is_list(req.items) or d.metric == :yes_no, do: :ok, else: {:mismatch, :unindexed}
  end

  defp check_single_prompt(d) do
    case d.prompt_requests do
      [pr] -> {:ok, pr}
      _ -> {:mismatch, :multi}
    end
  end

  defp check_single_question(req) do
    case Map.to_list(req.questions) do
      [{k, q}] -> {:ok, k, q}
      _ -> {:mismatch, :shared}
    end
  end

  defp check_questions_match(pr, req) do
    if pr.questions == req.questions, do: :ok, else: {:mismatch, :questions}
  end

  defp check_observation_match(pr, req) do
    if pr.observation == req.observation, do: :ok, else: {:mismatch, :observation}
  end

  defp check_chosen(d) do
    case Enum.find(d.options, & &1.chosen?) do
      nil -> {:mismatch, :missing}
      chosen -> {:ok, chosen}
    end
  end

  defp build_replay_answer(%{"type" => "choice"} = q, %{items: items}, chosen)
       when is_list(items) do
    matches = for {id, _, _, s} <- items, s == chosen.label, do: id

    case matches do
      [] ->
        {:mismatch, :missing}

      [key | _] ->
        ans = %{
          "probabilities" =>
            Map.new(q["criteria"], fn {id, _} ->
              {id, if(id == key, do: 1.0, else: 0.0)}
            end)
        }

        {:ok, ans, if(length(matches) == 1, do: key, else: nil)}
    end
  end

  defp build_replay_answer(%{"type" => "choice"}, _req, _chosen), do: {:mismatch, :unindexed}

  defp build_replay_answer(%{"type" => "noul"}, _req, chosen) do
    yes = String.starts_with?(chosen.label, ["Yes", "Top", "Pay", "Keep", "Discard"])
    {:ok, %{"noul" => if(yes, do: 1.0, else: 0.0)}, yes}
  end

  defp build_replay_answer(_q, _req, _chosen), do: {:mismatch, :other}

  defp total_fallbacks(%{seat_stats: stats}) when is_map(stats) do
    Enum.reduce(Map.values(stats), 0, fn seat_stat, acc ->
      acc + Map.get(seat_stat, :fallbacks, 0)
    end)
  end

  defp total_fallbacks(_), do: 0

  defp convert_decision(req, d, chosen_val, store, vt) do
    state = State.build(req.proj, [], store)
    source = get_in(req.proj, [:pending_prompt, :source, :object_id])

    case req.kind do
      :mulligan when is_boolean(chosen_val) ->
        p_keep = yes_prob(d.options, chosen_val)
        probs = [p_keep, 1.0 - p_keep]
        sel = if chosen_val, do: 0, else: 1

        [
          %{
            request: %{
              state: state,
              kind: :mulligan_decision,
              source: nil,
              assigned: %{},
              actions: [:keep, :mulligan]
            },
            selected: sel,
            answer: if(chosen_val, do: :keep, else: :mulligan),
            probabilities: probs,
            value_target: vt,
            step_subcount: 1,
            teacher: d.backend
          }
        ]

      k
      when k in [:confirm_may, :kicker, :choose_kicker, :choose_buyback] and
             is_boolean(chosen_val) ->
        native_kind = if k == :kicker, do: :choose_kicker, else: k
        p_yes = yes_prob(d.options, chosen_val)
        probs = [1.0 - p_yes, p_yes]
        sel = if chosen_val, do: 1, else: 0

        [
          %{
            request: %{
              state: state,
              kind: native_kind,
              source: source,
              assigned: %{},
              actions: [false, true]
            },
            selected: sel,
            answer: chosen_val,
            probabilities: probs,
            value_target: vt,
            step_subcount: 1,
            teacher: d.backend
          }
        ]

      :priority when is_binary(chosen_val) ->
        with {:ok, key_probs} <- NativeState.labels(req.items, d.options) do
          actions = Enum.map(req.items, &elem(&1, 1))
          keys = Enum.map(req.items, &elem(&1, 0))
          probs = normalize_probs(Enum.map(keys, &Map.get(key_probs, &1, 0.0)))
          sel = Enum.find_index(keys, &(&1 == chosen_val))

          if sel != nil and length(actions) >= 2 do
            [
              %{
                request: %{
                  state: state,
                  kind: :priority,
                  source: nil,
                  assigned: %{},
                  actions: actions
                },
                selected: sel,
                answer: Enum.fetch!(actions, sel),
                probabilities: probs,
                value_target: vt,
                step_subcount: 1,
                teacher: d.backend
              }
            ]
          else
            []
          end
        else
          _ -> []
        end

      :targets when is_binary(chosen_val) ->
        with {:ok, key_probs} <- NativeState.labels(req.items, d.options) do
          actions =
            Enum.map(req.items, fn {_, v, _, _} ->
              if is_list(v), do: v, else: [v]
            end)

          keys = Enum.map(req.items, &elem(&1, 0))
          probs = normalize_probs(Enum.map(keys, &Map.get(key_probs, &1, 0.0)))
          sel = Enum.find_index(keys, &(&1 == chosen_val))

          # Only accept single-target actions ([{:object, id}] or [{:player, pid}])
          # matching Native's single-target Roles.resolve schema.
          single_target_ok? =
            Enum.all?(actions, fn
              [{t, _}] when t in [:object, :player] -> true
              _ -> false
            end)

          if sel != nil and length(actions) >= 2 and single_target_ok? do
            [
              %{
                request: %{
                  state: state,
                  kind: :choose_targets,
                  source: source,
                  assigned: %{},
                  actions: actions
                },
                selected: sel,
                answer: Enum.fetch!(actions, sel),
                probabilities: probs,
                value_target: vt,
                step_subcount: 1,
                teacher: d.backend
              }
            ]
          else
            []
          end
        else
          _ -> []
        end

      :mulligan_bottom when is_binary(chosen_val) ->
        with {:ok, key_probs} <- NativeState.labels(req.items, d.options) do
          actions = Enum.map(req.items, &elem(&1, 1))
          keys = Enum.map(req.items, &elem(&1, 0))
          probs = normalize_probs(Enum.map(keys, &Map.get(key_probs, &1, 0.0)))
          sel = Enum.find_index(keys, &(&1 == chosen_val))

          if sel != nil and length(actions) >= 2 and Enum.all?(actions, &is_integer/1) do
            [
              %{
                request: %{
                  state: state,
                  kind: :mulligan_bottom,
                  source: nil,
                  assigned: [],
                  actions: actions
                },
                selected: sel,
                answer: Enum.fetch!(actions, sel),
                probabilities: probs,
                value_target: vt,
                step_subcount: 1,
                teacher: d.backend
              }
            ]
          else
            []
          end
        else
          _ -> []
        end

      k when k in [:attackers, :blockers] and is_binary(chosen_val) ->
        with {:ok, key_probs} <- NativeState.labels(req.items, d.options),
             true <- Enum.all?(req.items, &is_map(elem(&1, 1))) do
          native_kind = if k == :attackers, do: :declare_attackers, else: :declare_blockers

          plan_probs =
            Enum.map(req.items, fn {key, plan, _, _} ->
              {plan, Map.get(key_probs, key, 0.0)}
            end)

          chosen_plan =
            Enum.find_value(req.items, %{}, fn {key, plan, _, _} ->
              if key == chosen_val, do: plan, else: nil
            end)

          candidates =
            case get_in(req.proj, [:pending_prompt, :options, :candidates]) do
              [_ | _] = cands ->
                cands

              _ ->
                plan_probs
                |> Enum.flat_map(fn {plan, _} -> Map.keys(plan) end)
                |> Enum.uniq()
                |> Enum.sort()
            end

          decompose_joint_combat(state, native_kind, candidates, plan_probs, chosen_plan, vt)
          |> Enum.map(&Map.put(&1, :teacher, d.backend))
        else
          _ -> []
        end

      _ ->
        []
    end
  end

  defp yes_prob(options, chosen_bool) do
    yes_opt =
      Enum.find(options, fn o ->
        String.starts_with?(o.label || "", ["Yes", "Keep", "Pay", "Top"])
      end)

    case yes_opt do
      %{prob: p} when is_number(p) and p >= 0.0 and p <= 1.0 -> p * 1.0
      _ -> if chosen_bool, do: 1.0, else: 0.0
    end
  end

  defp normalize_probs(ps) do
    z = Enum.sum(ps)
    if z > 0, do: Enum.map(ps, &(&1 / z)), else: uniform(length(ps))
  end

  defp uniform(n), do: List.duplicate(1.0 / max(1, n), n)

  defp teacher_allowed?(_, :all), do: true

  defp teacher_allowed?(backend, allowed) when is_list(allowed) do
    backend in allowed or to_string(backend) in Enum.map(allowed, &to_string/1)
  end
end

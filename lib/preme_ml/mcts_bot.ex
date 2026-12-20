defmodule PremeMl.MctsBot do
  @moduledoc """
  Rung 6 — Wave-Batched Multi-Ply Neural-Guided PUCT Information-Set MCTS
  (`SO-ISMCTS`) with Belief-Weighted Determinization on `Preme.Engine`.

  Upgrades Rung 4's 1-ply Heuristic-rollout search into true multi-ply
  AlphaZero-style search:
    1. **Multi-ply Minimax PUCT tree (`max_depth: 3`):** Expands both viewer
       follow-up chains (e.g. `Ravager` multi-sac lethal, `Cranial Plating`
       equip + attack, removal -> attack) AND opponent counterplay (optimal
       blocks, counterspells, instant removal) using minimax PUCT.
    2. **Neural internal priors (`fast_policy_fn`):** Replaces `Heuristic`
       rollouts inside the search tree with fast neural policy priors
       (`AxonBot` / `ScholarBot` at `<1 ms`), eliminating opponent-modeling bias.
    3. **Belief-weighted determinization (`num_worlds: 8`):** Samples multiple
       hidden-information-safe worlds via `req.determinize_fn.(seed)` and
       applies legal public-observation belief weights (e.g. opponent holding
       open mana on our turn).
    4. **Wave-batched EXLA leaf evaluation:** Runs waves of simulations with
       virtual loss and evaluates all leaf states in a single static-padded
       batched call to the learned Value Network (`EntityBot` or `AxonBot`).
  """

  alias Preme.Engine
  alias Preme.PaymentPlanner
  alias Preme.Playtest.Policy.Heuristic
  alias Preme.Playtest.StateFormatter
  alias Preme.Projection
  alias PremeAgents.ActionDedup
  alias PremeAgents.CoordinatedDecision
  alias PremeAgents.SmartPass

  @doc """
  Wraps a `root_scorer`, a batched state-value function `value_batch_fn`
  (`fn [{proj, viewer_id}] -> [float()] end`), and a fast internal neural policy
  `fast_policy_fn` (`fn proj, actor_id, kind, opt_texts -> [float()] end`) into
  a multi-ply PUCT ISMCTS `:local_scorer`.

  Options:
    * `:mode` — `:tactical` (combat, targets, stack, low-life) or `:synergy`
      (default: also searches contested main-phase decisions with activated
      abilities or multi-spell lines)
    * `:num_worlds` — determinized worlds per search (default `8`)
    * `:num_waves` — wave-batched simulation rounds (default `4`)
    * `:wave_size` — simulations per wave (default `8`, so `32` sims total)
    * `:max_depth` — max real decision plies per simulation (default `3`)
    * `:max_root_candidates` — max root actions searched (default `5`)
    * `:max_branch` — max child actions expanded at internal nodes (default `4`)
    * `:c_puct` — PUCT exploration constant (default `1.25`)
    * `:virtual_loss` — virtual loss during wave batching (default `0.18`)
    * `:confidence_skip` — skip search when root top-1 prob >= this (default `0.90`)
    * `:prior_weight` — logit weight on `log(pi_root)` (default `0.85`)
    * `:value_weight` — logit weight on `logit(Q)` (default `1.05`)
    * `:visit_weight` — logit weight on `log(visit_share)` (default `0.45`)
    * `:explore_temp` — optional softmax temperature (`> 1.0` softens probs for
      early-turn self-play exploration; `0.0` or `1.0` = greedy calibrated output)
    * `:explore_max_turn` — max turn to apply `:explore_temp` (default `8`)
  """
  def scorer(root_scorer, value_batch_fn, fast_policy_fn, opts \\ []) do
    cfg = %{
      mode: Keyword.get(opts, :mode, :tactical),
      num_worlds: Keyword.get(opts, :num_worlds, 6),
      num_waves: Keyword.get(opts, :num_waves, 3),
      wave_size: Keyword.get(opts, :wave_size, 8),
      max_depth: Keyword.get(opts, :max_depth, 2),
      max_root_candidates: Keyword.get(opts, :max_root_candidates, 4),
      max_branch: Keyword.get(opts, :max_branch, 4),
      c_puct: Keyword.get(opts, :c_puct, 1.25),
      virtual_loss: Keyword.get(opts, :virtual_loss, 0.18),
      confidence_skip: Keyword.get(opts, :confidence_skip, 0.90),
      time_budget_ms: Keyword.get(opts, :time_budget_ms, 180),
      prior_weight: Keyword.get(opts, :prior_weight, 1.0),
      value_weight: Keyword.get(opts, :value_weight, 0.90),
      visit_weight: Keyword.get(opts, :visit_weight, 0.25),
      explore_temp: Keyword.get(opts, :explore_temp, 0.0),
      explore_max_turn: Keyword.get(opts, :explore_max_turn, 8)
    }

    fn req ->
      case root_scorer.(req) do
        {:ok, base_answers} ->
          if should_search?(req, base_answers, cfg) do
            answers =
              try do
                run_puct_search(req, base_answers, value_batch_fn, fast_policy_fn, cfg)
              rescue
                _ -> maybe_apply_selfplay_temp(req, base_answers, cfg)
              end

            {:ok, answers}
          else
            {:ok, maybe_apply_selfplay_temp(req, base_answers, cfg)}
          end

        other ->
          other
      end
    end
  end

  defp should_search?(req, base_answers, cfg) do
    kind = req.kind
    det_fn = req.determinize_fn
    items = req.items
    proj = req.proj || %{}

    with true <- is_function(det_fn, 1),
         true <- is_list(items) and length(items) >= 2,
         [{_qk, %{"probabilities" => probs}}] when is_map(probs) <- Map.to_list(base_answers) do
      max_p = probs |> Map.values() |> Enum.max(fn -> 1.0 end)
      low_life? = low_life_position?(proj, 8)
      stack_nonempty? = (Map.get(proj, :stack, []) || []) != []
      in_combat? = Map.get(proj, :phase) == :combat

      cond do
        kind in [:attackers, :blockers] ->
          max_p < 0.97

        kind == :targets ->
          max_p < cfg.confidence_skip or low_life?

        kind == :priority and (stack_nonempty? or in_combat? or low_life?) ->
          max_p < cfg.confidence_skip or (low_life? and max_p < 0.97)

        kind == :priority and cfg.mode == :synergy and max_p < 0.78 ->
          # Contested main-phase choice with spells/activated synergy abilities (e.g. Ravager, Plating, Zombify, Wrath)
          Enum.any?(items, fn {_k, val, _api, _pretty} ->
            is_tuple(val) and elem(val, 0) in [:cast_spell, :activate_ability]
          end)

        true ->
          false
      end
    else
      _ -> false
    end
  end

  # --- Core Wave-Batched Multi-Ply Minimax PUCT ---

  defp run_puct_search(req, base_answers, value_batch_fn, fast_policy_fn, cfg) do
    [{qk, %{"probabilities" => prior_probs}}] = Map.to_list(base_answers)
    viewer_id = req.proj.viewer_id
    card_store = req.ctx.card_store
    items_by_key = Map.new(req.items, fn {k, val, _api, _pretty} -> {k, val} end)

    # Select top-B root candidates, always keeping passive/pass if present
    sorted_keys =
      prior_probs
      |> Enum.sort_by(fn {_k, p} -> -p end)
      |> Enum.map(&elem(&1, 0))

    top_keys = Enum.take(sorted_keys, cfg.max_root_candidates)

    passive_key =
      Enum.find(sorted_keys, fn k ->
        val = Map.get(items_by_key, k)
        val == :pass_priority or val == %{}
      end)

    cand_keys =
      if passive_key && passive_key not in top_keys do
        Enum.take(top_keys, max(cfg.max_root_candidates - 1, 1)) ++ [passive_key]
      else
        top_keys
      end

    # Sample M hidden-information-safe determinized worlds with legal belief weights
    base_seed =
      :erlang.phash2(
        {req.proj.turn_number, req.proj.phase, req.proj.step, viewer_id, map_size(prior_probs)}
      )

    opp_open_mana? = opp_holding_open_mana?(req.proj, viewer_id)

    worlds =
      Enum.map(1..cfg.num_worlds, fn w ->
        gs = req.determinize_fn.(base_seed + w * 7919) |> normalize_determinized_zones()
        weight = world_belief_weight(gs, viewer_id, opp_open_mana?)
        {gs, weight}
      end)

    # Normalize root priors over candidate keys
    raw_ps = Enum.map(cand_keys, &max(Map.get(prior_probs, &1, 1.0e-4), 1.0e-4))
    sum_p = Enum.sum(raw_ps)

    root_children =
      Enum.zip(cand_keys, raw_ps)
      |> Map.new(fn {k, p} ->
        {k, %{n: 0.0, w: 0.0, vl: 0.0, p: p / sum_p, item: Map.get(items_by_key, k)}}
      end)

    root_id = :root
    init_tree = %{root_id => %{actor: viewer_id, visits: 0.0, children: root_children}}

    stop_rule =
      cond do
        req.kind in [:attackers, :blockers] -> :post_combat
        req.kind == :targets or (Map.get(req.proj, :stack, []) || []) != [] -> :stack_clear
        true -> :turn_advance
      end

    # Run num_waves of wave_size simulations, batching leaf V(s) evaluations per wave,
    # respecting time_budget_ms so complex late-game boards never time out!
    t_start = System.monotonic_time(:millisecond)

    final_tree =
      Enum.reduce_while(0..(cfg.num_waves - 1), init_tree, fn wave_idx, tree ->
        if wave_idx > 0 and System.monotonic_time(:millisecond) - t_start >= cfg.time_budget_ms do
          {:halt, tree}
        else
          next_tree =
            run_wave(
              tree,
              worlds,
              wave_idx,
              viewer_id,
              req.kind,
              card_store,
              stop_rule,
              value_batch_fn,
              fast_policy_fn,
              cfg
            )

          {:cont, next_tree}
        end
      end)

    root_node = Map.fetch!(final_tree, root_id)

    valid_stats =
      root_node.children
      |> Enum.filter(fn {_k, st} -> st.n > 0.0 end)
      |> Map.new(fn {k, st} -> {k, {st.w / st.n, st.n}} end)

    if map_size(valid_stats) < 2 do
      maybe_apply_selfplay_temp(req, base_answers, cfg)
    else
      min_q = valid_stats |> Map.values() |> Enum.map(&elem(&1, 0)) |> Enum.min()
      total_n = valid_stats |> Map.values() |> Enum.map(&elem(&1, 1)) |> Enum.sum() |> max(1.0)

      logits =
        Map.new(prior_probs, fn {k, p} ->
          {q, visits} = Map.get(valid_stats, k, {min_q, 0.0})
          q_clamped = q |> max(0.01) |> min(0.99)
          v_logit = :math.log(q_clamped / (1.0 - q_clamped))
          p_logit = :math.log(max(p, 1.0e-4))
          n_logit = :math.log(max(visits / total_n, 1.0e-3))

          terminal_bonus =
            cond do
              Map.has_key?(valid_stats, k) and visits >= 2.0 and q >= 0.985 -> 7.0
              Map.has_key?(valid_stats, k) and visits >= 2.0 and q <= 0.015 -> -7.0
              true -> 0.0
            end

          {k,
           cfg.prior_weight * p_logit + cfg.value_weight * v_logit + cfg.visit_weight * n_logit +
             terminal_bonus}
        end)

      probs = softmax_map(logits)
      maybe_apply_selfplay_temp(req, %{qk => %{"probabilities" => probs}}, cfg)
    end
  end

  defp run_wave(
         tree,
         worlds,
         wave_idx,
         viewer_id,
         root_kind,
         card_store,
         stop_rule,
         value_batch_fn,
         fast_policy_fn,
         cfg
       ) do
    num_w = length(worlds)

    # 1. Collect wave_size traversals applying virtual loss so sims fan out cleanly
    {tree_vl, pending_sims} =
      Enum.reduce(0..(cfg.wave_size - 1), {tree, []}, fn sim_i, {t_acc, acc} ->
        {world_gs, world_w} = Enum.at(worlds, rem(wave_idx * cfg.wave_size + sim_i, num_w))

        {t2, sim_res} =
          traverse_one(
            t_acc,
            world_gs,
            world_w,
            viewer_id,
            root_kind,
            card_store,
            stop_rule,
            fast_policy_fn,
            cfg
          )

        {t2, [sim_res | acc]}
      end)

    # 2. Batch-evaluate ALL non-terminal leaves from this wave in 1 single EXLA call!
    {term_sims, leaf_sims} =
      Enum.split_with(pending_sims, fn
        {:terminal, _path, _w, _v} -> true
        {:leaf, _path, _w, _proj} -> false
      end)

    evaluated_leaves =
      case leaf_sims do
        [] ->
          []

        ls ->
          pairs = Enum.map(ls, fn {:leaf, _path, _w, proj} -> {proj, viewer_id} end)
          scores = value_batch_fn.(pairs)

          Enum.zip(ls, scores)
          |> Enum.map(fn {{:leaf, path, w, _proj}, v} -> {:terminal, path, w, v} end)
      end

    # 3. Backpropagate values and undo virtual loss for every simulation in this wave
    Enum.reduce(term_sims ++ evaluated_leaves, tree_vl, fn {:terminal, path, w, val}, t_acc ->
      backprop(t_acc, path, w, val, cfg.virtual_loss)
    end)
  end

  defp traverse_one(
         tree,
         world_gs,
         world_w,
         viewer_id,
         root_kind,
         card_store,
         stop_rule,
         fast_policy_fn,
         cfg
       ) do
    root_node = Map.fetch!(tree, :root)
    {root_key, child} = select_puct_child(root_node, viewer_id, cfg.c_puct)
    tree = apply_virtual_loss(tree, :root, root_key, cfg.virtual_loss)
    path = [{:root, root_key}]

    action = build_engine_action(world_gs, root_kind, child.item)

    if is_nil(action) do
      {tree, {:terminal, path, world_w, 0.5}}
    else
      case safe_step_engine(world_gs, viewer_id, action, card_store) do
        {:ok, gs1} ->
          descend(
            tree,
            gs1,
            {:root, root_key},
            path,
            world_w,
            1,
            world_gs.turn_number,
            viewer_id,
            card_store,
            stop_rule,
            fast_policy_fn,
            cfg
          )

        :error ->
          {tree, {:terminal, path, world_w, 0.25}}
      end
    end
  end

  defp descend(
         tree,
         %Preme.GameState{status: :finished, outcome: {:win, w}},
         _node_id,
         path,
         world_w,
         _depth,
         _start_turn,
         viewer_id,
         _store,
         _stop_rule,
         _fast_pol,
         _cfg
       ) do
    {tree, {:terminal, path, world_w, if(w == viewer_id, do: 1.0, else: 0.0)}}
  end

  defp descend(
         tree,
         %Preme.GameState{status: :finished},
         _node_id,
         path,
         world_w,
         _depth,
         _start_turn,
         _viewer_id,
         _store,
         _stop_rule,
         _fast_pol,
         _cfg
       ) do
    {tree, {:terminal, path, world_w, 0.5}}
  end

  defp descend(
         tree,
         %Preme.GameState{} = gs,
         node_id,
         path,
         world_w,
         depth,
         start_turn,
         viewer_id,
         card_store,
         stop_rule,
         fast_policy_fn,
         cfg
       ) do
    # Drain trivial auto-passes, mana prompts, and forced triggers first
    gs = drain_trivial(gs, card_store, start_turn, stop_rule, 14)

    cond do
      gs.status == :finished ->
        val =
          case gs.outcome do
            {:win, w} -> if(w == viewer_id, do: 1.0, else: 0.0)
            _ -> 0.5
          end

        {tree, {:terminal, path, world_w, val}}

      settled?(gs, start_turn, stop_rule) or depth >= cfg.max_depth ->
        quiesce_leaf(tree, gs, path, world_w, start_turn, stop_rule, viewer_id, card_store)

      true ->
        # Real internal decision node at depth < max_depth!
        case Map.get(tree, node_id) do
          nil ->
            # Expand this internal node using fast_policy_fn, then quiesce to a settled board before V(s)!
            case expand_internal_node(gs, card_store, fast_policy_fn, cfg.max_branch) do
              {:ok, actor_id, children_map} ->
                new_node = %{actor: actor_id, visits: 0.0, children: children_map}
                tree2 = Map.put(tree, node_id, new_node)

                quiesce_leaf(
                  tree2,
                  gs,
                  path,
                  world_w,
                  start_turn,
                  stop_rule,
                  viewer_id,
                  card_store
                )

              :leaf ->
                quiesce_leaf(
                  tree,
                  gs,
                  path,
                  world_w,
                  start_turn,
                  stop_rule,
                  viewer_id,
                  card_store
                )
            end

          node ->
            # Node already expanded — step highest-PUCT legal child directly (zero legal_actions scan!)
            case step_best_puct_child(node, gs, viewer_id, card_store, cfg.c_puct) do
              {:ok, act_key, gs2} ->
                tree2 = apply_virtual_loss(tree, node_id, act_key, cfg.virtual_loss)
                next_node_id = {node_id, act_key}
                path2 = [{node_id, act_key} | path]

                descend(
                  tree2,
                  gs2,
                  next_node_id,
                  path2,
                  world_w,
                  depth + 1,
                  start_turn,
                  viewer_id,
                  card_store,
                  stop_rule,
                  fast_policy_fn,
                  cfg
                )

              :none ->
                quiesce_leaf(
                  tree,
                  gs,
                  path,
                  world_w,
                  start_turn,
                  stop_rule,
                  viewer_id,
                  card_store
                )
            end
        end
    end
  end

  # Quiescence rollout: NEVER evaluate a mid-stack or pre-combat-damage state!
  # Resolves pending combat/stack cleanly to a settled board before calling V(s).
  defp quiesce_leaf(
         tree,
         %Preme.GameState{} = gs,
         path,
         world_w,
         start_turn,
         stop_rule,
         viewer_id,
         store
       ) do
    settled_gs = quiesce_to_settled(gs, viewer_id, store, start_turn, stop_rule, 10)

    case settled_gs do
      %Preme.GameState{status: :finished, outcome: {:win, w}} ->
        {tree, {:terminal, path, world_w, if(w == viewer_id, do: 1.0, else: 0.0)}}

      %Preme.GameState{status: :finished} ->
        {tree, {:terminal, path, world_w, 0.5}}

      leaf_gs ->
        {tree, {:leaf, path, world_w, Projection.for_player(leaf_gs, viewer_id)}}
    end
  end

  defp quiesce_to_settled(%Preme.GameState{status: :finished} = gs, _v, _s, _st, _sr, _rem),
    do: gs

  defp quiesce_to_settled(%Preme.GameState{} = gs, _v, _s, _st, _sr, 0), do: gs

  defp quiesce_to_settled(%Preme.GameState{} = gs, viewer, store, start_turn, stop_rule, rem) do
    if settled?(gs, start_turn, stop_rule) do
      gs
    else
      case gs.pending_prompt do
        %{kind: :pay_mana} ->
          {:ok, gs2} = drain_pay_mana(gs, store, 10)

          if gs2 == gs,
            do: gs,
            else: quiesce_to_settled(gs2, viewer, store, start_turn, stop_rule, rem - 1)

        %{id: prompt_id, player_id: pid} = prompt ->
          case safe_prompt_answer(gs, pid, prompt) do
            {:ok, ans} ->
              case safe_step_engine(gs, pid, {:respond, prompt_id, ans}, store) do
                {:ok, gs2} ->
                  quiesce_to_settled(gs2, viewer, store, start_turn, stop_rule, rem - 1)

                :error ->
                  gs
              end

            :error ->
              gs
          end

        nil ->
          pid = gs.priority_player_id

          if is_binary(pid) do
            # Pass priority directly so the pending spell/combat resolves cleanly without Heuristic distortion!
            case safe_step_engine(gs, pid, :pass_priority, store) do
              {:ok, gs2} -> quiesce_to_settled(gs2, viewer, store, start_turn, stop_rule, rem - 1)
              :error -> gs
            end
          else
            gs
          end
      end
    end
  end

  # --- Internal Node Expansion (Neural Policy Prior — Zero Heuristic Rollout!) ---

  defp expand_internal_node(%Preme.GameState{pending_prompt: nil} = gs, _store, fast_pol, max_b) do
    pid = gs.priority_player_id

    if not is_binary(pid) do
      :leaf
    else
      legal = safe_legal_actions(gs, pid) |> Enum.reject(&(&1 == :concede))

      if length(legal) <= 1 do
        :leaf
      else
        proj = Projection.for_player(gs, pid)
        pruned = ActionDedup.prune_redundant_actions(legal, proj)
        deduped = ActionDedup.dedup_legal_actions(pruned, proj, &pretty_action/2)

        if length(deduped) <= 1 do
          :leaf
        else
          # Score all deduped legal actions with our <1ms neural policy using rich API descriptions!
          opt_texts = Enum.map(deduped, fn {_act, api_desc, _pretty} -> api_desc end)
          probs = safe_fast_policy(fast_pol, proj, pid, :priority, opt_texts)

          scored =
            Enum.zip(deduped, probs)
            |> Enum.sort_by(fn {_item, p} -> -p end)

          top = Enum.take(scored, max_b)

          # Always keep :pass_priority as a candidate if legal
          top =
            if Enum.any?(top, fn {{a, _, _}, _} -> a == :pass_priority end) do
              top
            else
              case Enum.find(scored, fn {{a, _, _}, _} -> a == :pass_priority end) do
                nil -> top
                pass_entry -> Enum.take(top, max(max_b - 1, 1)) ++ [pass_entry]
              end
            end

          sum_p = top |> Enum.map(&elem(&1, 1)) |> Enum.sum() |> max(1.0e-6)

          children =
            Map.new(top, fn {{act, _api, _pretty}, p} ->
              key = action_key(act)
              {key, %{n: 0.0, w: 0.0, vl: 0.0, p: p / sum_p, kind: :priority, action: act}}
            end)

          {:ok, pid, children}
        end
      end
    end
  end

  defp expand_internal_node(
         %Preme.GameState{
           pending_prompt: %{player_id: pid, kind: :declare_attackers, options: opts}
         } = gs,
         _store,
         fast_pol,
         max_b
       ) do
    candidates = Map.get(opts, :candidates, [])
    valid_targets = Map.get(opts, :valid_targets, [])

    if candidates == [] or valid_targets == [] do
      :leaf
    else
      proj = Projection.for_player(gs, pid)

      case CoordinatedDecision.plan_attackers(
             proj,
             candidates,
             valid_targets,
             fn tgt, _p -> inspect(tgt) end,
             tactical_hints?: true
           ) do
        {:joint, items} when length(items) >= 2 ->
          expand_combat_items(items, proj, pid, :attackers, fast_pol, max_b)

        _ ->
          :leaf
      end
    end
  end

  defp expand_internal_node(
         %Preme.GameState{
           pending_prompt: %{player_id: pid, kind: :declare_blockers, options: opts}
         } = gs,
         _store,
         fast_pol,
         max_b
       ) do
    candidates = Map.get(opts, :candidates, [])
    attackers = Map.get(opts, :attackers, [])

    if candidates == [] or attackers == [] do
      :leaf
    else
      proj = Projection.for_player(gs, pid)

      case CoordinatedDecision.plan_blockers(proj, candidates, attackers, combat_math?: true) do
        {:joint, items} when length(items) >= 2 ->
          expand_combat_items(items, proj, pid, :blockers, fast_pol, max_b)

        _ ->
          :leaf
      end
    end
  end

  defp expand_internal_node(_, _, _, _), do: :leaf

  defp expand_combat_items(items, proj, pid, kind, fast_pol, max_b) do
    opt_texts = Enum.map(items, fn {_resp, api, _pretty} -> api end)
    probs = safe_fast_policy(fast_pol, proj, pid, kind, opt_texts)

    scored =
      Enum.zip(items, probs)
      |> Enum.sort_by(fn {_it, p} -> -p end)

    top = Enum.take(scored, max_b)

    top =
      if Enum.any?(top, fn {{resp, _, _}, _} -> resp == %{} end) do
        top
      else
        case Enum.find(scored, fn {{resp, _, _}, _} -> resp == %{} end) do
          nil -> top
          passive -> Enum.take(top, max(max_b - 1, 1)) ++ [passive]
        end
      end

    sum_p = top |> Enum.map(&elem(&1, 1)) |> Enum.sum() |> max(1.0e-6)

    children =
      Map.new(top, fn {{resp, _api, _pretty}, p} ->
        {{kind, resp}, %{n: 0.0, w: 0.0, vl: 0.0, p: p / sum_p, kind: :prompt, response: resp}}
      end)

    {:ok, pid, children}
  end

  # --- PUCT Selection & Backprop ---

  defp select_puct_child(%{actor: actor, visits: total_n, children: children}, viewer_id, c_puct) do
    sqrt_n = :math.sqrt(max(total_n, 1.0))
    maximize? = actor == viewer_id

    Enum.max_by(children, fn {_k, ch} ->
      eff_n = ch.n + ch.vl
      q = if eff_n > 0.0, do: ch.w / eff_n, else: 0.5
      val_term = if maximize?, do: q, else: 1.0 - q
      val_term + c_puct * ch.p * sqrt_n / (1.0 + eff_n)
    end)
  end

  # Direct PUCT-ordered stepping without expensive legal_actions scans!
  defp step_best_puct_child(
         %{actor: actor, visits: total_n, children: children},
         %Preme.GameState{pending_prompt: nil, priority_player_id: pid} = gs,
         viewer_id,
         card_store,
         c_puct
       )
       when actor == pid do
    children
    |> Enum.filter(fn {_k, ch} -> ch.kind == :priority end)
    |> sort_by_puct_desc(total_n, actor == viewer_id, c_puct)
    |> Enum.find_value(:none, fn {k, ch} ->
      case safe_step_engine(gs, pid, ch.action, card_store) do
        {:ok, gs2} -> {:ok, k, gs2}
        :error -> nil
      end
    end)
  end

  defp step_best_puct_child(
         %{actor: actor, visits: total_n, children: children},
         %Preme.GameState{pending_prompt: %{id: prompt_id, player_id: pid, kind: pkind}} = gs,
         viewer_id,
         card_store,
         c_puct
       )
       when actor == pid and pkind in [:declare_attackers, :declare_blockers] do
    children
    |> Enum.filter(fn {_k, ch} -> ch.kind == :prompt end)
    |> sort_by_puct_desc(total_n, actor == viewer_id, c_puct)
    |> Enum.find_value(:none, fn {k, ch} ->
      case safe_step_engine(gs, pid, {:respond, prompt_id, ch.response}, card_store) do
        {:ok, gs2} -> {:ok, k, gs2}
        :error -> nil
      end
    end)
  end

  defp step_best_puct_child(_, _, _, _, _), do: :none

  defp sort_by_puct_desc(pairs, total_n, maximize?, c_puct) do
    sqrt_n = :math.sqrt(max(total_n, 1.0))

    Enum.sort_by(pairs, fn {_k, ch} ->
      eff_n = ch.n + ch.vl
      q = if eff_n > 0.0, do: ch.w / eff_n, else: 0.5
      val_term = if maximize?, do: q, else: 1.0 - q
      -(val_term + c_puct * ch.p * sqrt_n / (1.0 + eff_n))
    end)
  end

  defp apply_virtual_loss(tree, node_id, key, vl) do
    update_in(tree, [node_id], fn node ->
      %{
        node
        | visits: node.visits + vl,
          children: Map.update!(node.children, key, fn ch -> %{ch | vl: ch.vl + vl} end)
      }
    end)
  end

  defp backprop(tree, path, weight, value, vl) do
    Enum.reduce(path, tree, fn {node_id, key}, t_acc ->
      update_in(t_acc, [node_id], fn node ->
        %{
          node
          | visits: max(node.visits - vl + weight, 0.0),
            children:
              Map.update!(node.children, key, fn ch ->
                %{
                  ch
                  | vl: max(ch.vl - vl, 0.0),
                    n: ch.n + weight,
                    w: ch.w + weight * value
                }
              end)
        }
      end)
    end)
  end

  # --- Engine Stepping & Trivial Auto-Drain ---

  defp drain_trivial(%Preme.GameState{status: :finished} = gs, _store, _st, _sr, _rem), do: gs
  defp drain_trivial(%Preme.GameState{} = gs, _store, _st, _sr, 0), do: gs

  defp drain_trivial(%Preme.GameState{} = gs, store, start_turn, stop_rule, rem) do
    if settled?(gs, start_turn, stop_rule) do
      gs
    else
      case gs.pending_prompt do
        %{kind: :pay_mana} ->
          {:ok, gs2} = drain_pay_mana(gs, store, 10)
          if gs2 == gs, do: gs, else: drain_trivial(gs2, store, start_turn, stop_rule, rem - 1)

        %{id: prompt_id, player_id: pid, kind: pkind, options: opts}
        when pkind in [:declare_attackers, :declare_blockers] ->
          cands = Map.get(opts, :candidates, [])

          if cands == [] do
            case safe_step_engine(gs, pid, {:respond, prompt_id, %{}}, store) do
              {:ok, gs2} -> drain_trivial(gs2, store, start_turn, stop_rule, rem - 1)
              :error -> gs
            end
          else
            # Non-trivial combat decision — stop draining so Minimax PUCT expands it!
            gs
          end

        %{id: prompt_id, player_id: pid} = prompt ->
          case safe_prompt_answer(gs, pid, prompt) do
            {:ok, ans} ->
              case safe_step_engine(gs, pid, {:respond, prompt_id, ans}, store) do
                {:ok, gs2} -> drain_trivial(gs2, store, start_turn, stop_rule, rem - 1)
                :error -> gs
              end

            :error ->
              gs
          end

        nil ->
          pid = gs.priority_player_id

          # Fast-drain quiet empty-stack phase transitions directly without expensive legal_actions scans!
          quiet_step? =
            stack_empty?(gs) and
              gs.step in [:untap, :upkeep, :draw, :beginning_of_combat, :end_of_combat, :cleanup]

          if is_binary(pid) and quiet_step? do
            case safe_step_engine(gs, pid, :pass_priority, store) do
              {:ok, gs2} -> drain_trivial(gs2, store, start_turn, stop_rule, rem - 1)
              :error -> gs
            end
          else
            gs
          end
      end
    end
  end

  defp settled?(%Preme.GameState{} = gs, start_turn, stop_rule) do
    stack_empty?(gs) and gs.pending_prompt == nil and
      case stop_rule do
        :stack_clear -> true
        :post_combat -> gs.phase != :combat or gs.turn_number > start_turn
        :turn_advance -> gs.turn_number > start_turn
      end
  end

  defp stack_empty?(%Preme.GameState{zones: zones}), do: Map.get(zones, :stack, []) == []

  defp safe_legal_actions(%Preme.GameState{} = gs, pid) do
    Engine.legal_actions(gs, pid)
  rescue
    _ -> []
  end

  defp safe_prompt_answer(%Preme.GameState{} = gs, pid, prompt) do
    case SmartPass.trivial_prompt_answer(prompt) do
      {:ok, a} ->
        {:ok, a}

      :none ->
        proj = Projection.for_player(gs, pid)
        {a, _} = Heuristic.answer_prompt(proj, prompt, [], %{})
        {:ok, a}
    end
  rescue
    _ -> :error
  end

  # Repair zone tuples on determinized objects ({:hand, pid} / {:library, pid})
  defp normalize_determinized_zones(%Preme.GameState{zones: zones, objects: objects} = gs) do
    fixed_objects =
      Enum.reduce(zones, objects, fn
        {zone_key, oids}, acc when is_tuple(zone_key) and is_list(oids) ->
          Enum.reduce(oids, acc, fn oid, oacc ->
            case Map.fetch(oacc, oid) do
              {:ok, %{zone: z} = obj} when z != zone_key ->
                Map.put(oacc, oid, %{obj | zone: zone_key})

              _ ->
                oacc
            end
          end)

        _, acc ->
          acc
      end)

    %{gs | objects: fixed_objects}
  end

  defp safe_step_engine(%Preme.GameState{} = gs, pid, action, card_store) do
    case Engine.handle_action(gs, pid, action, card_store: card_store) do
      {:ok, next_gs, _evs} -> drain_pay_mana(next_gs, card_store, 12)
      {:awaiting_input, _np, _npr, next_gs, _evs} -> drain_pay_mana(next_gs, card_store, 12)
      {:error, _} -> :error
    end
  rescue
    _ -> :error
  end

  defp drain_pay_mana(%Preme.GameState{status: :finished} = gs, _store, _n), do: {:ok, gs}
  defp drain_pay_mana(%Preme.GameState{} = gs, _store, 0), do: {:ok, gs}

  defp drain_pay_mana(
         %Preme.GameState{pending_prompt: %{kind: :pay_mana, player_id: pid}} = gs,
         store,
         n
       ) do
    case PaymentPlanner.auto_pay(gs, pid, sources: :auto) do
      {:ok, ns, _} ->
        drain_pay_mana(ns, store, n - 1)

      {:awaiting_input, _, _, ns, _} ->
        drain_pay_mana(ns, store, n - 1)

      {:error, _} ->
        case PaymentPlanner.auto_pay(gs, pid, sources: :all_sources) do
          {:ok, ns, _} -> drain_pay_mana(ns, store, n - 1)
          {:awaiting_input, _, _, ns, _} -> drain_pay_mana(ns, store, n - 1)
          _ -> {:ok, gs}
        end
    end
  end

  defp drain_pay_mana(%Preme.GameState{} = gs, _store, _n), do: {:ok, gs}

  defp build_engine_action(_gs, :priority, action), do: action

  defp build_engine_action(%{pending_prompt: %{id: pid}}, :attackers, atk_map)
       when is_map(atk_map),
       do: {:respond, pid, atk_map}

  defp build_engine_action(%{pending_prompt: %{id: pid}}, :blockers, blk_map)
       when is_map(blk_map),
       do: {:respond, pid, blk_map}

  defp build_engine_action(
         %{pending_prompt: %{id: pid, options: %{min_targets: 1, max_targets: 1}}},
         :targets,
         tgt
       ),
       do: {:respond, pid, [tgt]}

  defp build_engine_action(_, _, _), do: nil

  # --- Belief-Weighted Determinization (100% Legal Public Observations Only) ---

  defp opp_holding_open_mana?(proj, viewer_id) do
    if Map.get(proj, :active_player_id) == viewer_id do
      bf = Map.get(proj, :battlefield, []) || []

      opp_untapped_lands =
        Enum.count(bf, fn obj ->
          Map.get(obj, :controller_id) != viewer_id and
            :land in (Map.get(obj, :types, []) || []) and
            Map.get(obj, :tapped?, false) != true
        end)

      players = Map.get(proj, :players, %{})
      opp = players |> Enum.find_value(fn {k, v} -> if k != viewer_id, do: v end) || %{}

      opp_hand_n =
        case Map.get(opp, :hand) do
          l when is_list(l) -> length(l)
          %{count: c} when is_integer(c) -> c
          _ -> 0
        end

      opp_untapped_lands >= 2 and opp_hand_n >= 1
    else
      false
    end
  end

  defp world_belief_weight(_gs, _viewer_id, false), do: 1.0

  defp world_belief_weight(%Preme.GameState{zones: zones, objects: objs}, viewer_id, true) do
    # Inspect ONLY our own legally determinized sample world (never true hidden state!)
    opp_hand_ids =
      zones
      |> Enum.find_value([], fn
        {{:hand, pid}, ids} when pid != viewer_id -> ids
        _ -> nil
      end)

    has_instant_or_flash? =
      Enum.any?(opp_hand_ids, fn oid ->
        case Map.get(objs, oid) do
          %{types: types, keywords: kws} ->
            :instant in (types || []) or :flash in (kws || [])

          _ ->
            false
        end
      end)

    if has_instant_or_flash?, do: 1.25, else: 0.85
  end

  # --- Helpers ---

  defp pretty_action(:pass_priority, _proj), do: "Pass priority"

  defp pretty_action({:play_land, oid}, proj) do
    name = lookup_name(proj, oid)
    "Play land: [##{oid}] #{name}"
  end

  defp pretty_action({:cast_spell, oid}, proj) do
    name = lookup_name(proj, oid)
    "Cast: [##{oid}] #{name}"
  end

  defp pretty_action({:cast_spell, oid, _opts}, proj) do
    name = lookup_name(proj, oid)
    "Cast: [##{oid}] #{name}"
  end

  defp pretty_action({:activate_ability, oid, _ab_id}, proj) do
    name = lookup_name(proj, oid)
    "Activate: [##{oid}] #{name}"
  end

  defp pretty_action({:activate_ability, oid, _ab_id, _opts}, proj) do
    name = lookup_name(proj, oid)
    "Activate: [##{oid}] #{name}"
  end

  defp pretty_action(other, _proj), do: inspect(other)

  defp lookup_name(proj, oid) do
    by_id = StateFormatter.index_objects(proj)

    case Map.get(by_id, oid) do
      %{name: n} when is_binary(n) -> n
      _ -> "Object #{oid}"
    end
  end

  defp action_key(:pass_priority), do: :pass
  defp action_key(act), do: act

  defp safe_fast_policy(fast_pol, proj, pid, kind, opt_texts) do
    fast_pol.(proj, pid, kind, opt_texts)
  rescue
    _ -> List.duplicate(1.0 / max(length(opt_texts), 1), length(opt_texts))
  end

  defp low_life_position?(proj, threshold) do
    players = Map.get(proj, :players, %{})

    Enum.any?(Map.values(players), fn p ->
      life = Map.get(p, :life, 20)
      is_number(life) and life <= threshold
    end)
  end

  defp maybe_apply_selfplay_temp(req, answers, %{explore_temp: temp, explore_max_turn: max_t})
       when temp > 1.0 do
    turn = Map.get(req.proj || %{}, :turn_number, 99)

    if turn <= max_t do
      Map.new(answers, fn
        {qk, %{"probabilities" => probs}} when is_map(probs) ->
          inv_t = 1.0 / temp

          logits =
            Map.new(probs, fn {k, p} -> {k, :math.log(max(p, 1.0e-5)) * inv_t} end)

          {qk, %{"probabilities" => softmax_map(logits)}}

        other ->
          other
      end)
    else
      answers
    end
  end

  defp maybe_apply_selfplay_temp(_req, answers, _cfg), do: answers

  defp softmax_map(logits) do
    max_l = logits |> Map.values() |> Enum.max()
    exps = Map.new(logits, fn {k, l} -> {k, :math.exp(max(l - max_l, -30.0))} end)
    sum_e = exps |> Map.values() |> Enum.sum() |> max(1.0e-9)
    Map.new(exps, fn {k, e} -> {k, e / sum_e} end)
  end
end

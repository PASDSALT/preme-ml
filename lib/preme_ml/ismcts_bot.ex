defmodule PremeMl.IsmctsBot do
  @moduledoc """
  Rung 4 — Hidden-Information-Safe Determinized Lookahead / ISMCTS guided by a
  learned Policy prior (`Axon`/`Scholar`) and Value Network (`V(s)`).

  At each contested decision (`:priority`, `:attackers`, `:blockers`, `:targets`),
  this bot:
    1. Scores all legal options with the fast neural Policy prior `pi(a | s)`.
    2. For the top-`B` candidate actions, samples `M` hidden-information-safe
       determinized game worlds via `req.determinize_fn.(seed)` (reshuffling
       opponent's hidden hand + both libraries while keeping viewer's hand and
       all public zones intact).
    3. Steps `Preme.Engine` forward through exact rules resolution (stack
       resolution, combat damage, lifelink, board wipes, triggers, opponent
       responses) for `D` rollout steps.
    4. Evaluates each resulting board with the learned Value Network `V(s)` (or
       exact terminal `1.0` / `0.0` win/loss) and combines `Q(s, a)` with the
       policy prior into calibrated probabilities.
  """

  alias Preme.Engine
  alias Preme.PaymentPlanner
  alias Preme.Playtest.Policy.Heuristic
  alias Preme.Projection
  alias PremeAgents.ActionDedup
  alias PremeAgents.CoordinatedDecision
  alias PremeAgents.SmartPass
  alias PremeMl.AxonBot
  alias PremeMl.Features

  @doc """
  Wraps an underlying base scorer (e.g., `AxonBot.scorer(runtime)` or
  `BumblebeeBot.scorer(runtime)`) and a state-value evaluator `value_fn` into a
  lookahead-enhanced `:local_scorer`.

  `value_fn` may be either:
    * a 2-arity per-state function `fn proj, viewer_id -> float() end`, OR
    * a 1-arity batched function `fn state_vecs -> [float()] end` (20x faster on EXLA!).

  Options:
    * `:mode` — `:tactical` (default: combat, targets, non-empty stack, and low-life
      lethal checks, stopping rollouts as soon as combat/stack settles so `Heuristic`
      never distorts main-phase sequencing) or `:full` (also searches empty-stack main phase)
    * `:num_worlds` — determinized worlds per contested decision (default `3`)
    * `:max_candidates` — max candidate actions simulated per decision (default `4`)
    * `:rollout_steps` — max engine steps per simulation (default `8`)
    * `:confidence_skip` — skip search when policy top-1 prob >= this (default `0.90`)
    * `:prior_weight` — weight on `log(pi(a))` (default `1.0`)
    * `:value_weight` — weight on centered `logit(Q(s, a))` (default `0.85`)
  """
  def scorer(base_scorer, value_fn, opts \\ []) do
    cfg = %{
      mode: Keyword.get(opts, :mode, :tactical),
      num_worlds: Keyword.get(opts, :num_worlds, 3),
      max_candidates: Keyword.get(opts, :max_candidates, 4),
      rollout_steps: Keyword.get(opts, :rollout_steps, 8),
      confidence_skip: Keyword.get(opts, :confidence_skip, 0.90),
      prior_weight: Keyword.get(opts, :prior_weight, 1.0),
      value_weight: Keyword.get(opts, :value_weight, 0.85),
      proj_batch?: Keyword.get(opts, :proj_batch?, false),
      low_life_main?: Keyword.get(opts, :low_life_main?, true),
      combat_minimax?: Keyword.get(opts, :combat_minimax?, false),
      minimax_blocks: Keyword.get(opts, :minimax_blocks, 4),
      opp_axon_rt: Keyword.get(opts, :opp_axon_rt, nil)
    }

    fn req ->
      case base_scorer.(req) do
        {:ok, base_answers} ->
          if should_search?(req, base_answers, cfg) do
            {:ok, enhance_with_lookahead(req, base_answers, value_fn, cfg)}
          else
            {:ok, base_answers}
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

    eligible_kind? =
      case cfg.mode do
        :full ->
          kind in [:priority, :attackers, :blockers, :targets]

        :tactical ->
          cond do
            kind in [:attackers, :blockers, :targets] ->
              true

            kind == :priority ->
              stack_nonempty? = (Map.get(proj, :stack, []) || []) != []
              in_combat? = Map.get(proj, :phase) == :combat
              low_life? = cfg.low_life_main? and low_life_position?(proj)
              stack_nonempty? or in_combat? or low_life?

            true ->
              false
          end
      end

    eligible_kind? and
      is_function(det_fn, 1) and
      is_list(items) and length(items) >= 2 and
      map_size(req.questions) == 1 and
      case Map.to_list(base_answers) do
        [{_qk, %{"probabilities" => probs}}] when is_map(probs) ->
          max_p = probs |> Map.values() |> Enum.max(fn -> 1.0 end)
          # Never skip lethal/life-or-death tactical combat checks even if prior is confident
          in_combat_or_low? =
            kind in [:attackers, :blockers] or low_life_position?(proj)

          max_p < cfg.confidence_skip or (in_combat_or_low? and max_p < 0.98)

        _ ->
          false
      end
  end

  defp low_life_position?(proj) do
    players = Map.get(proj, :players, %{})

    Enum.any?(Map.values(players), fn p ->
      life = Map.get(p, :life, 20)
      is_number(life) and life <= 6
    end)
  end

  defp enhance_with_lookahead(req, base_answers, value_fn, cfg) do
    [{qk, %{"probabilities" => prior_probs}}] = Map.to_list(base_answers)
    viewer_id = req.proj.viewer_id
    card_store = req.ctx.card_store

    # Build item lookup by option key ("o000", ...)
    items_by_key = Map.new(req.items, fn {k, val, _api, _pretty} -> {k, val} end)

    # Pick top-B candidates by policy prior, always including passive option if within top B+1
    sorted_keys =
      prior_probs
      |> Enum.sort_by(fn {_k, p} -> -p end)
      |> Enum.map(&elem(&1, 0))

    top_keys = Enum.take(sorted_keys, cfg.max_candidates)

    passive_key =
      Enum.find(sorted_keys, fn k ->
        val = Map.get(items_by_key, k)
        val == :pass_priority or val == %{}
      end)

    cand_keys =
      if passive_key && passive_key not in top_keys do
        Enum.take(top_keys, max(cfg.max_candidates - 1, 1)) ++ [passive_key]
      else
        top_keys
      end

    # Determinize M worlds cleanly using a reproducible hash of the turn + phase + step
    base_seed =
      :erlang.phash2(
        {req.proj.turn_number, req.proj.phase, req.proj.step, viewer_id, map_size(prior_probs)}
      )

    worlds =
      Enum.map(1..cfg.num_worlds, fn w ->
        req.determinize_fn.(base_seed + w * 7919) |> normalize_determinized_zones()
      end)

    # Simulate all (candidate, world) rollouts to get leaf GameStates, then batch-evaluate!
    # In :combat_minimax mode on :attackers, each (k, w_idx) expands across up to minimax_blocks
    # distinct legal opponent blocker plans so Q(k, w) = min_b V(leaf(k, w, b))!
    sim_leaves =
      for k <- cand_keys,
          val = Map.get(items_by_key, k),
          {gs, w_idx} <- Enum.with_index(worlds),
          leaf <- simulate_to_leaves(gs, viewer_id, req.kind, val, card_store, cfg) do
        {k, w_idx, leaf}
      end

    # Split terminal leaves vs non-terminal leaves for 1 single batched neural evaluation!
    {term_vals, non_term} =
      Enum.reduce(sim_leaves, {[], []}, fn
        {_k, _w, nil}, acc ->
          acc

        {k, w, %{status: :finished, outcome: {:win, winner}}}, {tv, nt} ->
          {[{k, w, if(winner == viewer_id, do: 1.0, else: 0.0)} | tv], nt}

        {k, w, %{status: :finished}}, {tv, nt} ->
          {[{k, w, 0.5} | tv], nt}

        {k, w, leaf_gs}, {tv, nt} ->
          {tv, [{k, w, Projection.for_player(leaf_gs, viewer_id)} | nt]}
      end)

    non_term_vals =
      case non_term do
        [] ->
          []

        triples ->
          cond do
            is_function(value_fn, 1) and cfg.proj_batch? ->
              proj_pairs = Enum.map(triples, fn {_k, _w, p} -> {p, viewer_id} end)
              scores = value_fn.(proj_pairs)
              Enum.zip_with(triples, scores, fn {k, w, _p}, sc -> {k, w, sc} end)

            is_function(value_fn, 1) ->
              vecs =
                Enum.map(triples, fn {_k, _w, p} -> Features.state_features(p, viewer_id) end)

              scores = value_fn.(vecs)
              Enum.zip_with(triples, scores, fn {k, w, _p}, sc -> {k, w, sc} end)

            true ->
              Enum.map(triples, fn {k, w, p} -> {k, w, value_fn.(p, viewer_id)} end)
          end
      end

    # Minimax across opponent blocker branches within each (k, w), then average across worlds w!
    q_by_key =
      (term_vals ++ non_term_vals)
      |> Enum.group_by(fn {k, w, _v} -> {k, w} end, &elem(&1, 2))
      |> Enum.map(fn {{k, _w}, vs} -> {k, Enum.min(vs)} end)
      |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
      |> Map.new(fn {k, w_vals} -> {k, Enum.sum(w_vals) / length(w_vals)} end)

    valid_qs = q_by_key |> Map.values() |> Enum.reject(&is_nil/1)

    if length(valid_qs) < 2 do
      base_answers
    else
      min_q = Enum.min(valid_qs)

      # Combine policy log-prior + value logit advantage for every key;
      # unsimulated tail options inherit min_q so search never promotes an unsearched option.
      logits =
        Map.new(prior_probs, fn {k, p} ->
          q = Map.get(q_by_key, k, min_q)
          q_clamped = q |> max(0.01) |> min(0.99)
          v_logit = :math.log(q_clamped / (1.0 - q_clamped))

          terminal_bonus =
            cond do
              Map.has_key?(q_by_key, k) and q >= 0.99 -> 6.0
              Map.has_key?(q_by_key, k) and q <= 0.01 -> -6.0
              true -> 0.0
            end

          p_logit = :math.log(max(p, 1.0e-4))
          {k, cfg.prior_weight * p_logit + cfg.value_weight * v_logit + terminal_bonus}
        end)

      max_l = logits |> Map.values() |> Enum.max()
      exps = Map.new(logits, fn {k, l} -> {k, :math.exp(max(l - max_l, -30.0))} end)
      sum_e = exps |> Map.values() |> Enum.sum()
      probs = Map.new(exps, fn {k, e} -> {k, e / sum_e} end)

      %{qk => %{"probabilities" => probs}}
    end
  end

  defp simulate_to_leaves(%Preme.GameState{} = gs, viewer_id, kind, item_val, card_store, cfg) do
    action = build_engine_action(gs, kind, item_val)

    if is_nil(action) do
      []
    else
      stop_rule =
        cond do
          cfg.mode == :tactical and kind in [:attackers, :blockers] -> :post_combat
          cfg.mode == :tactical and (kind == :targets or not stack_empty?(gs)) -> :stack_clear
          true -> :turn_advance
        end

      case step_engine(gs, viewer_id, action, card_store) do
        {:ok, gs1} ->
          if cfg.combat_minimax? and kind == :attackers and map_size(item_val) > 0 do
            simulate_minimax_blockers(
              gs1,
              viewer_id,
              card_store,
              cfg.rollout_steps,
              gs.turn_number,
              stop_rule,
              cfg
            )
          else
            [
              rollout(
                gs1,
                viewer_id,
                card_store,
                cfg.rollout_steps,
                gs.turn_number,
                stop_rule,
                cfg
              )
            ]
          end

        :error ->
          []
      end
    end
  rescue
    _ -> []
  end

  # Advance until opponent's :declare_blockers prompt (if reached), then branch across
  # up to `cfg.minimax_blocks` distinct smart legal blocker assignments so attacker
  # evaluation computes exact min_b V(post_combat)!
  defp simulate_minimax_blockers(gs, viewer, store, rem, start_turn, stop_rule, cfg) do
    case advance_to_opp_blockers(gs, viewer, store, rem, start_turn, cfg) do
      {:blockers, gs_blk, %{id: prompt_id, player_id: opp_id, options: opts} = prompt, rem_left} ->
        opp_proj = Projection.for_player(gs_blk, opp_id)
        {heur_blk, _} = Heuristic.answer_prompt(opp_proj, prompt, [], %{})

        cands = Map.get(opts, :blockers) || Map.get(opts, :candidates) || []
        atks = Map.get(opts, :attackers, []) || []

        planned =
          case CoordinatedDecision.plan_blockers(opp_proj, cands, atks) do
            {:joint, list} -> Enum.map(list, &elem(&1, 0))
            {:auto, m} -> [m]
            _ -> []
          end

        blk_options =
          ([heur_blk] ++ planned ++ [%{}])
          |> Enum.filter(&is_map/1)
          |> Enum.uniq()
          |> Enum.take(cfg.minimax_blocks)

        leaves =
          Enum.flat_map(blk_options, fn blk_map ->
            case step_engine(gs_blk, opp_id, {:respond, prompt_id, blk_map}, store) do
              {:ok, gs2} ->
                [rollout(gs2, viewer, store, max(rem_left - 1, 1), start_turn, stop_rule, cfg)]

              :error ->
                []
            end
          end)

        if leaves == [] do
          [rollout(gs_blk, viewer, store, rem_left, start_turn, stop_rule, cfg)]
        else
          leaves
        end

      {:done, leaf_gs} ->
        [leaf_gs]
    end
  end

  defp advance_to_opp_blockers(%Preme.GameState{status: :finished} = gs, _, _, _, _, _),
    do: {:done, gs}

  defp advance_to_opp_blockers(%Preme.GameState{} = gs, _, _, 0, _, _), do: {:done, gs}

  defp advance_to_opp_blockers(gs, viewer, store, rem, start_turn, cfg) do
    cond do
      stack_empty?(gs) and gs.pending_prompt == nil and
          (gs.phase != :combat or gs.turn_number > start_turn) ->
        {:done, gs}

      match?(%{kind: :declare_blockers, player_id: p} when p != viewer, gs.pending_prompt) ->
        {:blockers, gs, gs.pending_prompt, rem}

      match?(%{kind: :pay_mana}, gs.pending_prompt) ->
        {:ok, gs2} = drain_pay_mana(gs, store, 10)

        if gs2 == gs,
          do: {:done, gs},
          else: advance_to_opp_blockers(gs2, viewer, store, rem - 1, start_turn, cfg)

      is_map(gs.pending_prompt) ->
        %{id: prompt_id, player_id: pid} = prompt = gs.pending_prompt

        ans =
          case SmartPass.trivial_prompt_answer(prompt) do
            {:ok, a} ->
              a

            :none ->
              proj = Projection.for_player(gs, pid)
              {a, _} = Heuristic.answer_prompt(proj, prompt, [], %{})
              a
          end

        case step_engine(gs, pid, {:respond, prompt_id, ans}, store) do
          {:ok, gs2} -> advance_to_opp_blockers(gs2, viewer, store, rem - 1, start_turn, cfg)
          :error -> {:done, gs}
        end

      is_binary(gs.priority_player_id) ->
        pid = gs.priority_player_id
        act = choose_rollout_priority(gs, pid, viewer, rem, cfg)

        if is_nil(act) do
          {:done, gs}
        else
          case step_engine(gs, pid, act, store) do
            {:ok, gs2} ->
              advance_to_opp_blockers(gs2, viewer, store, rem - 1, start_turn, cfg)

            :error ->
              case step_engine(gs, pid, :pass_priority, store) do
                {:ok, gs2} ->
                  advance_to_opp_blockers(gs2, viewer, store, rem - 1, start_turn, cfg)

                :error ->
                  {:done, gs}
              end
          end
        end

      true ->
        {:done, gs}
    end
  end

  defp stack_empty?(%Preme.GameState{zones: zones}), do: Map.get(zones, :stack, []) == []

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

  defp build_engine_action(_gs, :priority, action), do: action

  defp build_engine_action(%{pending_prompt: %{id: pid}}, :attackers, atk_map)
       when is_map(atk_map),
       do: {:respond, pid, atk_map}

  defp build_engine_action(%{pending_prompt: %{id: pid}}, :blockers, blk_map)
       when is_map(blk_map),
       do: {:respond, pid, blk_map}

  defp build_engine_action(
         %{pending_prompt: %{id: pid, options: %{min_targets: min_t, max_targets: 1}}},
         :targets,
         tgt
       )
       when min_t in [0, 1] do
    if tgt in [nil, :none, []], do: {:respond, pid, []}, else: {:respond, pid, [tgt]}
  end

  defp build_engine_action(_, _, _), do: nil

  defp step_engine(gs, pid, action, card_store) do
    case Engine.handle_action(gs, pid, action, card_store: card_store) do
      {:ok, next_gs, _evs} -> drain_pay_mana(next_gs, card_store, 12)
      {:awaiting_input, _np, _npr, next_gs, _evs} -> drain_pay_mana(next_gs, card_store, 12)
      {:error, _} -> :error
    end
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

  # Fast bounded rollout through stack resolution + combat with zero main-phase distortion
  defp rollout(
         %Preme.GameState{status: :finished} = gs,
         _viewer,
         _store,
         _rem,
         _start_turn,
         _stop_rule,
         _cfg
       ),
       do: gs

  defp rollout(%Preme.GameState{} = gs, _viewer, _store, 0, _start_turn, _stop_rule, _cfg), do: gs

  defp rollout(%Preme.GameState{} = gs, viewer, store, rem, start_turn, stop_rule, cfg) do
    settled? =
      stack_empty?(gs) and gs.pending_prompt == nil and
        case stop_rule do
          :stack_clear -> true
          :post_combat -> gs.phase != :combat or gs.turn_number > start_turn
          :turn_advance -> gs.turn_number > start_turn
        end

    if settled? do
      gs
    else
      case gs.pending_prompt do
        %{kind: :pay_mana} ->
          {:ok, gs2} = drain_pay_mana(gs, store, 10)

          if gs2 == gs,
            do: gs,
            else: rollout(gs2, viewer, store, rem - 1, start_turn, stop_rule, cfg)

        %{id: prompt_id, player_id: pid} = prompt ->
          ans =
            case SmartPass.trivial_prompt_answer(prompt) do
              {:ok, a} ->
                a

              :none ->
                proj = Projection.for_player(gs, pid)
                {a, _} = Heuristic.answer_prompt(proj, prompt, [], %{})
                a
            end

          case step_engine(gs, pid, {:respond, prompt_id, ans}, store) do
            {:ok, gs2} -> rollout(gs2, viewer, store, rem - 1, start_turn, stop_rule, cfg)
            :error -> gs
          end

        nil ->
          pid = gs.priority_player_id

          if is_binary(pid) do
            act = choose_rollout_priority(gs, pid, viewer, rem, cfg)

            if is_nil(act) do
              gs
            else
              case step_engine(gs, pid, act, store) do
                {:ok, gs2} ->
                  rollout(gs2, viewer, store, rem - 1, start_turn, stop_rule, cfg)

                :error ->
                  case step_engine(gs, pid, :pass_priority, store) do
                    {:ok, gs2} -> rollout(gs2, viewer, store, rem - 1, start_turn, stop_rule, cfg)
                    :error -> gs
                  end
              end
            end
          else
            gs
          end
      end
    end
  end

  defp choose_rollout_priority(gs, pid, viewer, rem, cfg) do
    # Viewer passes during tactical resolution so Heuristic never rescues a skipped main-phase spell
    if pid == viewer do
      :pass_priority
    else
      legal = Engine.legal_actions(gs, pid)

      cond do
        legal == [] ->
          nil

        legal == [:pass_priority] or legal == [:pass_priority, :concede] ->
          :pass_priority

        cfg.opp_axon_rt != nil ->
          choose_neural_opp_action(gs, pid, legal, rem, cfg.opp_axon_rt)

        true ->
          proj = Projection.for_player(gs, pid)
          {a, _} = Heuristic.choose_action(proj, legal, [], %{steps_this_turn: 12 - rem})
          a
      end
    end
  end

  defp choose_neural_opp_action(gs, pid, legal, rem, axon_rt) do
    proj = Projection.for_player(gs, pid)
    clean_legal = Enum.reject(legal, &(&1 == :concede))
    by_id = index_proj_objects(proj)

    case ActionDedup.dedup_legal_actions(clean_legal, proj, fn act, _p ->
           pretty_opp_action(act, by_id)
         end) do
      [{only_act, _label}] ->
        only_act

      items when is_list(items) and length(items) >= 2 ->
        limited = Enum.take(items, 16)
        texts = Enum.map(limited, fn {_act, label} -> to_string(label) end)
        probs = AxonBot.score_choice(axon_rt, proj, pid, :priority, texts)

        limited
        |> Enum.zip(probs)
        |> Enum.max_by(&elem(&1, 1))
        |> elem(0)
        |> elem(0)

      _ ->
        {a, _} = Heuristic.choose_action(proj, legal, [], %{steps_this_turn: 12 - rem})
        a
    end
  rescue
    _ ->
      proj = Projection.for_player(gs, pid)
      {a, _} = Heuristic.choose_action(proj, legal, [], %{steps_this_turn: 12 - rem})
      a
  end

  defp index_proj_objects(proj) do
    bf = Map.get(proj, :battlefield, []) || []
    stack = Map.get(proj, :stack, []) || []
    vid = Map.get(proj, :viewer_id)
    hand = get_in(proj, [:players, vid, :hand]) || []
    gy = get_in(proj, [:players, vid, :graveyard]) || []

    (bf ++ stack ++ hand ++ gy)
    |> Enum.reduce(%{}, fn obj, acc ->
      case Map.get(obj, :object_id) do
        oid when is_integer(oid) -> Map.put(acc, oid, Map.get(obj, :name, "##{oid}"))
        _ -> acc
      end
    end)
  end

  defp pretty_opp_action(:pass_priority, _by_id), do: "Pass priority"
  defp pretty_opp_action({:play_land, oid}, by_id), do: "Play #{Map.get(by_id, oid, "land")}"
  defp pretty_opp_action({:cast_spell, oid}, by_id), do: "Cast #{Map.get(by_id, oid, "spell")}"
  defp pretty_opp_action({:cast_spell, oid, _}, by_id), do: "Cast #{Map.get(by_id, oid, "spell")}"

  defp pretty_opp_action({:activate_ability, oid, _}, by_id),
    do: "Activate #{Map.get(by_id, oid, "ability")}"

  defp pretty_opp_action(other, _by_id), do: inspect(other)
end

defmodule PremeMl.Features do
  @moduledoc """
  Universal, hidden-information-safe Magic: The Gathering feature extraction
  shared identically across offline replay dataset extraction and live game
  inference.

  All features are deck-agnostic (zero card-name memorization) and strictly
  respect hidden information: only the acting player's own hand contents and
  public zones (battlefield, stack, graveyards, exile, life totals, opponent
  hand *count*) are inspected.
  """

  @state_dim 58
  @option_dim 48
  @rel_dim 16
  @combined_dim @state_dim + @option_dim + @rel_dim

  @evasion_keywords [
    :flying,
    :shadow,
    :menace,
    :unblockable,
    :fear,
    :intimidate,
    :trample,
    :horsemanship,
    :skulk
  ]

  @spec state_dim() :: pos_integer()
  def state_dim, do: @state_dim

  @spec option_dim() :: pos_integer()
  def option_dim, do: @option_dim

  @spec combined_dim() :: pos_integer()
  def combined_dim, do: @combined_dim

  @doc """
  Extracts a fixed-length (#{@state_dim}) normalized float vector from a
  `Preme.Projection` (either player-scoped or broadcast) strictly from
  `viewer_id`'s legal perspective.
  """
  @spec state_features(map(), String.t()) :: [float()]
  def state_features(proj, viewer_id) when is_map(proj) and is_binary(viewer_id) do
    players = Map.get(proj, :players, %{})
    opp_id = opponent_id(players, viewer_id)
    me = Map.get(players, viewer_id, %{})
    opp = Map.get(players, opp_id, %{})

    my_life = to_f(Map.get(me, :life, 20))
    opp_life = to_f(Map.get(opp, :life, 20))
    turn = to_f(Map.get(proj, :turn_number, 1))

    bf = Map.get(proj, :battlefield, [])
    {my_bf, opp_bf} = Enum.split_with(bf, &(Map.get(&1, :controller_id) == viewer_id))

    my_c = board_stats(my_bf)
    opp_c = board_stats(opp_bf)

    # Strictly legal hand info: ONLY inspect viewer's hand cards; ONLY count opp's hand
    my_hand = viewer_hand_cards(me)
    my_hand_n = length(my_hand)
    opp_hand_n = player_hand_count(opp)

    {h_lands, h_creats, h_insts, h_sorcs, h_nonland_mv, h_nonland_n} = hand_stats(my_hand)
    h_avg_mv = if h_nonland_n > 0, do: h_nonland_mv / h_nonland_n, else: 0.0

    my_gy = Map.get(me, :graveyard, []) || []
    opp_gy = Map.get(opp, :graveyard, []) || []
    my_gy_inst_sorc = Enum.count(my_gy, &(has_type?(&1, :instant) or has_type?(&1, :sorcery)))
    my_gy_max_pow = max_creature_power(my_gy)

    my_lib_n = library_count(me)
    opp_lib_n = library_count(opp)

    stack = Map.get(proj, :stack, []) || []
    stack_n = length(stack)

    opp_on_stack =
      if Enum.any?(stack, &(Map.get(&1, :controller_id) == opp_id)), do: 1.0, else: 0.0

    my_on_stack =
      if Enum.any?(stack, &(Map.get(&1, :controller_id) == viewer_id)), do: 1.0, else: 0.0

    is_my_turn = if Map.get(proj, :active_player_id) == viewer_id, do: 1.0, else: 0.0
    phase = Map.get(proj, :phase)
    step = Map.get(proj, :step)
    p_main1 = if phase == :precombat_main, do: 1.0, else: 0.0
    p_combat = if phase == :combat, do: 1.0, else: 0.0
    p_main2 = if phase == :postcombat_main, do: 1.0, else: 0.0
    p_end = if phase == :ending or step == :end_step, do: 1.0, else: 0.0

    attackers_n = combat_attackers_count(proj)

    my_lethal = if my_c.untapped_power >= opp_life and opp_life > 0, do: 1.0, else: 0.0
    opp_lethal = if opp_c.power >= my_life and my_life > 0, do: 1.0, else: 0.0

    [
      # 1-8: Life, urgency, turn
      clamp(my_life / 20.0, -0.5, 2.5),
      clamp(opp_life / 20.0, -0.5, 2.5),
      clamp((my_life - opp_life) / 20.0, -2.0, 2.0),
      low_life_flag(my_life),
      low_life_flag(opp_life),
      clamp(turn / 20.0, 0.0, 2.5),
      my_lethal,
      opp_lethal,
      # 9-26: Creature combat board (18)
      clamp(my_c.creatures / 8.0, 0.0, 2.5),
      clamp(opp_c.creatures / 8.0, 0.0, 2.5),
      clamp((my_c.creatures - opp_c.creatures) / 8.0, -2.0, 2.0),
      clamp(my_c.power / 15.0, 0.0, 2.5),
      clamp(opp_c.power / 15.0, 0.0, 2.5),
      clamp((my_c.power - opp_c.power) / 15.0, -2.0, 2.0),
      clamp(my_c.tough / 15.0, 0.0, 2.5),
      clamp(opp_c.tough / 15.0, 0.0, 2.5),
      clamp(my_c.untapped_power / 15.0, 0.0, 2.5),
      clamp(opp_c.untapped_power / 15.0, 0.0, 2.5),
      clamp(my_c.evasive_power / 12.0, 0.0, 2.5),
      clamp(opp_c.evasive_power / 12.0, 0.0, 2.5),
      clamp(my_c.max_power / 10.0, 0.0, 2.5),
      clamp(opp_c.max_power / 10.0, 0.0, 2.5),
      clamp(my_c.lifelink_power / 8.0, 0.0, 2.0),
      clamp(opp_c.lifelink_power / 8.0, 0.0, 2.0),
      clamp(my_c.untapped_creatures / 6.0, 0.0, 2.5),
      clamp(opp_c.untapped_creatures / 6.0, 0.0, 2.5),
      # 27-39: Lands, mana, noncreature permanents (13)
      clamp(my_c.lands / 10.0, 0.0, 2.0),
      clamp(opp_c.lands / 10.0, 0.0, 2.0),
      clamp((my_c.lands - opp_c.lands) / 8.0, -2.0, 2.0),
      clamp(my_c.untapped_lands / 8.0, 0.0, 2.0),
      clamp(opp_c.untapped_lands / 8.0, 0.0, 2.0),
      clamp(my_c.artifacts / 8.0, 0.0, 2.0),
      clamp(opp_c.artifacts / 8.0, 0.0, 2.0),
      clamp(my_c.enchantments / 4.0, 0.0, 2.0),
      clamp(opp_c.enchantments / 4.0, 0.0, 2.0),
      clamp(my_c.planeswalkers / 3.0, 0.0, 2.0),
      clamp(opp_c.planeswalkers / 3.0, 0.0, 2.0),
      clamp(my_c.pw_loyalty / 10.0, 0.0, 2.5),
      clamp(opp_c.pw_loyalty / 10.0, 0.0, 2.5),
      # 40-48: Hand, graveyard, library (9)
      clamp(my_hand_n / 7.0, 0.0, 2.0),
      clamp(opp_hand_n / 7.0, 0.0, 2.0),
      clamp((my_hand_n - opp_hand_n) / 7.0, -2.0, 2.0),
      clamp(h_lands / 5.0, 0.0, 2.0),
      clamp(h_creats / 5.0, 0.0, 2.0),
      clamp((h_insts + h_sorcs) / 5.0, 0.0, 2.0),
      clamp(h_avg_mv / 5.0, 0.0, 2.0),
      clamp(length(my_gy) / 15.0, 0.0, 2.5),
      clamp(my_gy_inst_sorc / 10.0, 0.0, 2.5),
      # 49-58: GY/lib + turn/phase/stack/combat (10)
      clamp(my_gy_max_pow / 8.0, 0.0, 2.0),
      clamp(length(opp_gy) / 15.0, 0.0, 2.5),
      clamp((my_lib_n - opp_lib_n) / 30.0, -2.0, 2.0),
      is_my_turn,
      p_main1,
      p_combat,
      p_main2,
      p_end,
      clamp(stack_n / 4.0, 0.0, 2.0) * if(opp_on_stack > 0.5, do: -1.0, else: 1.0) +
        0.5 * my_on_stack,
      clamp(attackers_n / 6.0, 0.0, 2.0)
    ]
  end

  @doc """
  Extracts a fixed-length (#{@option_dim}) normalized float vector describing a
  single candidate option string for decision `kind`, enriched with exact
  object metadata (type, mana value, P/T, keywords) looked up via `[#oid]` from
  `by_id` (viewer's own hand + public zones only — 100% hidden-info safe).
  """
  @spec option_features(atom() | String.t(), String.t(), [float()], pos_integer(), map()) ::
          [float()]
  def option_features(kind, opt_text, state_vec, n_options, by_id \\ %{})
      when is_binary(opt_text) do
    k = normalize_kind(kind)
    down = String.downcase(opt_text)
    obj = lookup_option_object(opt_text, by_id)

    # Untapped lands feature is index 29 (0-based) in state_vec: my_c.untapped_lands / 8.0
    my_untapped_lands = Enum.at(state_vec, 29, 0.0) * 8.0
    my_life = Enum.at(state_vec, 0, 1.0) * 20.0

    # 1. Decision kind one-hot (10)
    k_priority = bool_f(k == :priority)
    k_attackers = bool_f(k == :attackers)
    k_blockers = bool_f(k == :blockers)
    k_targets = bool_f(k == :targets)
    k_mull_bot = bool_f(k == :mulligan_bottom)
    k_scry = bool_f(k in [:scry, :surveil])
    k_pay_opt = bool_f(k == :pay_optional_cost)
    k_modes = bool_f(k in [:modes, :choose_modes, :choose_x])
    k_discard = bool_f(k in [:discard, :cleanup_discard, :pay_cost_objects])

    k_other =
      bool_f(
        k not in [
          :priority,
          :attackers,
          :blockers,
          :targets,
          :mulligan_bottom,
          :scry,
          :surveil,
          :pay_optional_cost,
          :modes,
          :choose_modes,
          :choose_x,
          :discard,
          :cleanup_discard,
          :pay_cost_objects
        ]
      )

    # 2. Action class flags (14) — handles BOTH "Cast: [#id]" and "Cast ..." + exact object types!
    is_pass = bool_f(down == "pass priority" or String.starts_with?(down, "pass priority"))

    is_play_land =
      bool_f(String.starts_with?(down, "play land:") or String.starts_with?(down, "play "))

    is_cast = bool_f(String.starts_with?(down, "cast:") or String.starts_with?(down, "cast "))

    is_cast_creat =
      bool_f(
        is_cast > 0.5 and (obj_has_type?(obj, :creature) or String.contains?(down, "(creature"))
      )

    is_cast_inst =
      bool_f(
        is_cast > 0.5 and (obj_has_type?(obj, :instant) or String.contains?(down, "(instant"))
      )

    is_cast_sorc =
      bool_f(
        is_cast > 0.5 and (obj_has_type?(obj, :sorcery) or String.contains?(down, "(sorcery"))
      )

    is_cast_perm =
      bool_f(
        is_cast > 0.5 and
          (obj_has_type?(obj, :artifact) or obj_has_type?(obj, :enchantment) or
             obj_has_type?(obj, :planeswalker) or String.contains?(down, "(artifact") or
             String.contains?(down, "(enchantment") or String.contains?(down, "(planeswalker"))
      )

    is_activate =
      bool_f(String.starts_with?(down, "activate ") or String.starts_with?(down, "activate:"))

    is_equip = bool_f(String.contains?(down, "equip "))
    is_morph = bool_f(String.contains?(down, "face up") or String.contains?(down, "face-down"))
    is_hold_attack = bool_f(String.starts_with?(down, "do not attack"))
    is_no_block = bool_f(String.starts_with?(down, "do not block"))

    is_pos_choice =
      bool_f(
        String.starts_with?(down, "keep on top") or String.starts_with?(down, "pay ") or
          String.starts_with?(down, "play first")
      )

    is_neg_choice =
      bool_f(
        String.starts_with?(down, "put on bottom") or String.starts_with?(down, "decline") or
          String.starts_with?(down, "draw first")
      )

    # 3. Quantitative parsed signals (8) — enriched directly from Preme object!
    mv = effective_mv(opt_text, obj)

    mana_eff =
      if mv > 0.0 and my_untapped_lands > 0.0,
        do: clamp(mv / my_untapped_lands, 0.0, 2.0),
        else: 0.0

    {pow, tough} = effective_pt(opt_text, obj)
    atk_pow = parse_total_attack_power(down)
    dmg_taken = parse_damage_taken(down)
    surv_life = parse_survives_life(down, my_life)
    copies = parse_copy_count(down)

    # 4. Universal tactical tags computed by PremeAgents (16)
    t_lethal_win =
      bool_f(
        String.contains?(opt_text, "LETHAL — WINS") or String.contains?(opt_text, "LETHAL ATTACK") or
          String.contains?(opt_text, "COMBINED LETHAL") or
          String.contains?(opt_text, "LETHAL INCOMING")
      )

    t_lethal_lose =
      bool_f(String.contains?(opt_text, "YOU LOSE") or String.contains?(opt_text, "LETHAL at "))

    t_free_kill = bool_f(String.contains?(opt_text, "FREE KILL"))

    t_kills_it =
      bool_f(
        String.contains?(opt_text, "KILLS IT") or
          String.contains?(opt_text, "PERMANENTLY DESTROYS TOKEN")
      )

    t_no_kill = bool_f(String.contains?(opt_text, "does NOT kill"))
    t_trades = bool_f(String.contains?(opt_text, "trades 1-for-1"))
    t_chump = bool_f(String.contains?(opt_text, "CHUMP"))
    t_hard_counter = bool_f(String.contains?(opt_text, "HARD COUNTER"))
    t_can_pay = bool_f(String.contains?(opt_text, "opp CAN pay"))

    t_caution =
      bool_f(
        String.contains?(opt_text, "CAUTION:") or String.contains?(opt_text, "WARNING:") or
          String.contains?(opt_text, "DO NOT")
      )

    t_recommended =
      bool_f(
        String.contains?(opt_text, "RECOMMENDED") or String.contains?(opt_text, "GOOD TAPLAND") or
          String.contains?(opt_text, "GOOD SHOCKLAND") or
          String.contains?(opt_text, "STRONGEST REANIMATION") or
          String.contains?(opt_text, "TARGET YOURSELF") or
          String.contains?(opt_text, "on curve right now")
      )

    t_high_pri =
      bool_f(
        String.contains?(opt_text, "HIGH-PRIORITY") or String.contains?(opt_text, "HIGH-VALUE") or
          String.contains?(opt_text, "EXILES opp")
      )

    t_cost_red =
      bool_f(
        String.contains?(opt_text, "COST-REDUCED") or String.contains?(opt_text, "FREE 0-mana")
      )

    obj_evasive? =
      is_map(obj) and Enum.any?(Map.get(obj, :keywords, []) || [], &evasion_kw?/1)

    t_evasive =
      bool_f(
        obj_evasive? or String.contains?(down, "evasive") or String.contains?(down, "vigilance") or
          String.contains?(down, "flying") or String.contains?(down, "shadow") or
          String.contains?(down, "lifelink") or String.contains?(down, "trample")
      )

    t_opp_target =
      bool_f(String.contains?(opt_text, "OPP's") or String.contains?(opt_text, "OPPONENT"))

    t_your_target = bool_f(String.contains?(opt_text, "YOUR "))

    [
      # 10 kind
      k_priority,
      k_attackers,
      k_blockers,
      k_targets,
      k_mull_bot,
      k_scry,
      k_pay_opt,
      k_modes,
      k_discard,
      k_other,
      # 14 action class
      is_pass,
      is_play_land,
      is_cast,
      is_cast_creat,
      is_cast_inst,
      is_cast_sorc,
      is_cast_perm,
      is_activate,
      is_equip,
      is_morph,
      is_hold_attack,
      is_no_block,
      is_pos_choice,
      is_neg_choice,
      # 8 quantitative
      clamp(mv / 6.0, 0.0, 2.0),
      mana_eff,
      clamp(pow / 8.0, 0.0, 2.0),
      clamp(tough / 8.0, 0.0, 2.0),
      clamp(atk_pow / 12.0, 0.0, 2.5),
      clamp(dmg_taken / 15.0, 0.0, 2.5),
      clamp(surv_life / 20.0, -0.5, 2.0),
      clamp(copies / 4.0, 0.0, 2.0) + 0.0 * n_options,
      # 16 tactical tags
      t_lethal_win,
      t_lethal_lose,
      t_free_kill,
      t_kills_it,
      t_no_kill,
      t_trades,
      t_chump,
      t_hard_counter,
      t_can_pay,
      t_caution,
      t_recommended,
      t_high_pri,
      t_cost_red,
      t_evasive,
      t_opp_target,
      t_your_target
    ]
  end

  @doc """
  Computes full per-option combined feature rows (`K x #{@combined_dim}`) for
  a choice decision, including #{@rel_dim} within-decision relative comparison
  features (option value minus decision mean/max) so both linear Scholar models
  and Axon MLPs can directly compare competing candidates.
  """
  @spec featurize_options(map(), String.t(), atom() | String.t(), [String.t()]) ::
          {[float()], [[float()]]}
  def featurize_options(proj, viewer_id, kind, opt_texts) when is_list(opt_texts) do
    s_vec = state_features(proj, viewer_id)
    by_id = index_visible_objects(proj, viewer_id)
    n = max(length(opt_texts), 1)
    opt_vecs = Enum.map(opt_texts, &option_features(kind, &1, s_vec, n, by_id))
    rel_vecs = relative_features(opt_vecs, n)

    combined =
      Enum.zip(opt_vecs, rel_vecs)
      |> Enum.map(fn {ov, rv} -> s_vec ++ ov ++ rv end)

    {s_vec, combined}
  end

  @doc """
  Computes features for a binary `yes_no` (`ask_noul`) decision (`state_dim + 8 = 64`).
  """
  @spec noul_features(map(), String.t(), atom() | String.t(), String.t()) :: [float()]
  def noul_features(proj, viewer_id, kind, question_text) do
    s_vec = state_features(proj, viewer_id)
    k = normalize_kind(kind)
    down = String.downcase(question_text || "")

    q_feats = [
      bool_f(k == :mulligan),
      bool_f(k == :confirm_may),
      bool_f(k == :pay_optional_cost),
      bool_f(k == :choose_buyback),
      bool_f(k == :kicker),
      bool_f(k in [:scry, :surveil]),
      bool_f(String.contains?(down, "recommended") or String.contains?(down, "keep")),
      bool_f(
        String.contains?(down, "caution") or String.contains?(down, "decline") or
          String.contains?(down, "mulligan")
      )
    ]

    s_vec ++ q_feats
  end

  # --- Relative Comparison Features (16) ---
  # Selected high-signal indices inside option_features (0-based):
  # 24: mv, 25: mana_eff, 26: pow, 27: tough, 28: atk_pow, 29: dmg_taken, 30: surv_life,
  # 32: lethal_win, 33: lethal_lose, 34: free_kill, 35: kills_it, 39: hard_counter,
  # 41: caution, 42: recommended, 43: high_pri
  @rel_indices [24, 25, 26, 28, 29, 30, 32, 33, 34, 35, 39, 41, 42, 43]

  defp relative_features(opt_vecs, n) do
    nf = n * 1.0

    means =
      Map.new(@rel_indices, fn idx ->
        sum = Enum.reduce(opt_vecs, 0.0, fn v, acc -> acc + Enum.at(v, idx, 0.0) end)
        {idx, sum / nf}
      end)

    max_mv = Enum.reduce(opt_vecs, 0.0, fn v, acc -> max(acc, Enum.at(v, 24, 0.0)) end)

    Enum.map(opt_vecs, fn v ->
      deltas = Enum.map(@rel_indices, fn idx -> Enum.at(v, idx, 0.0) - Map.fetch!(means, idx) end)

      is_highest_mv =
        if max_mv > 0.0 and Enum.at(v, 24, 0.0) >= max_mv - 1.0e-6, do: 1.0, else: 0.0

      n_scaled = clamp(nf / 8.0, 0.0, 2.0)
      deltas ++ [is_highest_mv, n_scaled]
    end)
  end

  # --- Board & Hand Helpers ---

  defp board_stats(objs) do
    Enum.reduce(
      objs,
      %{
        creatures: 0,
        untapped_creatures: 0,
        power: 0.0,
        tough: 0.0,
        untapped_power: 0.0,
        evasive_power: 0.0,
        lifelink_power: 0.0,
        max_power: 0.0,
        lands: 0,
        untapped_lands: 0,
        artifacts: 0,
        enchantments: 0,
        planeswalkers: 0,
        pw_loyalty: 0.0
      },
      fn obj, acc ->
        tapped? = Map.get(obj, :tapped?, false) == true
        is_c = has_type?(obj, :creature)
        is_l = has_type?(obj, :land)
        is_a = has_type?(obj, :artifact)
        is_e = has_type?(obj, :enchantment)
        is_p = has_type?(obj, :planeswalker)

        acc =
          if is_c do
            p = to_f(Map.get(obj, :power, 0))
            t = to_f(Map.get(obj, :toughness, 0))
            kws = Map.get(obj, :keywords, []) || []
            evasive? = Enum.any?(kws, &evasion_kw?/1)
            lifelink? = Enum.any?(kws, &(&1 == :lifelink))

            %{
              acc
              | creatures: acc.creatures + 1,
                untapped_creatures: acc.untapped_creatures + if(tapped?, do: 0, else: 1),
                power: acc.power + p,
                tough: acc.tough + t,
                untapped_power: acc.untapped_power + if(tapped?, do: 0.0, else: p),
                evasive_power: acc.evasive_power + if(evasive?, do: p, else: 0.0),
                lifelink_power: acc.lifelink_power + if(lifelink?, do: p, else: 0.0),
                max_power: max(acc.max_power, p)
            }
          else
            acc
          end

        acc =
          if is_l do
            %{
              acc
              | lands: acc.lands + 1,
                untapped_lands: acc.untapped_lands + if(tapped?, do: 0, else: 1)
            }
          else
            acc
          end

        acc = if is_a, do: %{acc | artifacts: acc.artifacts + 1}, else: acc
        acc = if is_e, do: %{acc | enchantments: acc.enchantments + 1}, else: acc

        if is_p do
          loy = to_f(Map.get(obj, :loyalty) || get_in(obj, [:counters, :loyalty]) || 0)
          %{acc | planeswalkers: acc.planeswalkers + 1, pw_loyalty: acc.pw_loyalty + loy}
        else
          acc
        end
      end
    )
  end

  defp hand_stats(cards) do
    Enum.reduce(cards, {0, 0, 0, 0, 0.0, 0}, fn c, {l, cr, ins, sor, mv_s, nl_n} ->
      if has_type?(c, :land) do
        {l + 1, cr, ins, sor, mv_s, nl_n}
      else
        mv = to_f(Map.get(c, :mana_value, 0))

        {
          l,
          cr + if(has_type?(c, :creature), do: 1, else: 0),
          ins + if(has_type?(c, :instant), do: 1, else: 0),
          sor + if(has_type?(c, :sorcery), do: 1, else: 0),
          mv_s + mv,
          nl_n + 1
        }
      end
    end)
  end

  defp viewer_hand_cards(player) do
    case Map.get(player, :hand) do
      list when is_list(list) -> list
      _ -> []
    end
  end

  defp player_hand_count(player) do
    case Map.get(player, :hand) do
      list when is_list(list) -> length(list)
      %{count: c} when is_integer(c) -> c
      _ -> 0
    end
  end

  defp library_count(player) do
    case Map.get(player, :library) do
      %{count: c} when is_integer(c) -> c
      list when is_list(list) -> length(list)
      _ -> 40
    end
  end

  defp max_creature_power(cards) do
    Enum.reduce(cards, 0.0, fn c, acc ->
      if has_type?(c, :creature), do: max(acc, to_f(Map.get(c, :power, 0))), else: acc
    end)
  end

  defp combat_attackers_count(proj) do
    case Map.get(proj, :combat) do
      %{attackers: atks} when is_list(atks) -> length(atks)
      %{attackers: atks} when is_map(atks) -> map_size(atks)
      _ -> 0
    end
  end

  defp opponent_id(players, viewer_id) do
    players
    |> Map.keys()
    |> Enum.find(&(&1 != viewer_id))
  end

  defp has_type?(obj, target) do
    target in (Map.get(obj, :types, []) || [])
  end

  defp evasion_kw?(kw) when is_atom(kw), do: kw in @evasion_keywords
  defp evasion_kw?({kw, _}) when is_atom(kw), do: kw in @evasion_keywords
  defp evasion_kw?(_), do: false

  defp low_life_flag(life) when life <= 6.0, do: 1.0
  defp low_life_flag(life) when life <= 10.0, do: 0.5
  defp low_life_flag(_), do: 0.0

  # --- Visible Object Indexing (100% hidden-info safe: ONLY viewer hand + public zones) ---

  defp index_visible_objects(proj, viewer_id) do
    players = Map.get(proj, :players, %{})
    me = Map.get(players, viewer_id, %{})

    my_hand = viewer_hand_cards(me)
    bf = Map.get(proj, :battlefield, []) || []
    stack = Map.get(proj, :stack, []) || []
    exile = Map.get(proj, :exile, []) || []

    gys =
      players
      |> Map.values()
      |> Enum.flat_map(&(Map.get(&1, :graveyard, []) || []))

    (my_hand ++ bf ++ stack ++ exile ++ gys)
    |> Enum.reduce(%{}, fn
      %{object_id: oid} = obj, acc when is_integer(oid) -> Map.put(acc, oid, obj)
      _, acc -> acc
    end)
  end

  defp lookup_option_object(text, by_id) when map_size(by_id) > 0 do
    case Regex.run(~r/\[#(\d+)\]/, text) do
      [_, id_str] -> Map.get(by_id, String.to_integer(id_str))
      _ -> nil
    end
  end

  defp lookup_option_object(_text, _by_id), do: nil

  defp obj_has_type?(obj, target) when is_map(obj), do: has_type?(obj, target)
  defp obj_has_type?(_, _), do: false

  defp effective_mv(opt_text, obj) do
    cond do
      String.contains?(opt_text, "FREE 0-mana") ->
        0.0

      match = Regex.run(~r/COST-REDUCED to (\d+) mana/, opt_text) ->
        String.to_integer(Enum.at(match, 1)) * 1.0

      is_map(obj) and is_number(Map.get(obj, :mana_value)) ->
        to_f(Map.get(obj, :mana_value))

      true ->
        parse_effective_mv(opt_text)
    end
  end

  defp effective_pt(opt_text, obj) do
    case parse_pt(opt_text) do
      {p, t} when p > 0.0 or t > 0.0 ->
        {p, t}

      _ ->
        if is_map(obj) and has_type?(obj, :creature),
          do: {to_f(Map.get(obj, :power, 0)), to_f(Map.get(obj, :toughness, 0))},
          else: {0.0, 0.0}
    end
  end

  # --- Option String Parsers ---

  defp parse_effective_mv(text) do
    cond do
      String.contains?(text, "FREE 0-mana") ->
        0.0

      match = Regex.run(~r/COST-REDUCED to (\d+) mana/, text) ->
        String.to_integer(Enum.at(match, 1)) * 1.0

      match = Regex.run(~r/((?:\{[0-9WUBRGXCS\/]+\})+)/, text) ->
        cost_str = Enum.at(match, 1)

        Regex.scan(~r/\{([^}]+)\}/, cost_str)
        |> Enum.reduce(0.0, fn [_, sym], acc ->
          case Integer.parse(sym) do
            {n, ""} -> acc + n
            _ when sym == "X" -> acc
            _ -> acc + 1.0
          end
        end)

      true ->
        0.0
    end
  end

  defp parse_pt(text) do
    case Regex.run(~r/\b(\d+)\/(\d+)\b/, text) do
      [_, p, t] -> {String.to_integer(p) * 1.0, String.to_integer(t) * 1.0}
      _ -> {0.0, 0.0}
    end
  end

  defp parse_total_attack_power(down) do
    case Regex.run(~r/\((\d+) total power\)/, down) do
      [_, n] -> String.to_integer(n) * 1.0
      _ -> 0.0
    end
  end

  defp parse_damage_taken(down) do
    case Regex.run(~r/take (\d+)/, down) do
      [_, n] -> String.to_integer(n) * 1.0
      _ -> 0.0
    end
  end

  defp parse_survives_life(down, default_life) do
    case Regex.run(~r/survives at (-?\d+) life/, down) do
      [_, n] -> String.to_integer(n) * 1.0
      _ -> default_life
    end
  end

  defp parse_copy_count(down) do
    case Regex.run(~r/\((\d+) (?:identical )?copies/, down) do
      [_, n] -> String.to_integer(n) * 1.0
      _ -> 1.0
    end
  end

  defp normalize_kind(k) when is_atom(k), do: k
  defp normalize_kind(k) when is_binary(k), do: String.to_atom(k)
  defp normalize_kind(_), do: :other

  defp bool_f(true), do: 1.0
  defp bool_f(false), do: 0.0

  defp to_f(v) when is_integer(v), do: v * 1.0
  defp to_f(v) when is_float(v), do: v
  defp to_f(_), do: 0.0

  defp clamp(v, lo, hi), do: v |> max(lo) |> min(hi)
end

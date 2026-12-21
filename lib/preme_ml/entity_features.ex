defmodule PremeMl.EntityFeatures do
  @moduledoc """
  Universal, strictly hidden-information-safe per-object entity extractor for
  Rung 5 (`PremeMl.EntityBot`).

  Instead of collapsing the entire Magic board into 58 scalar totals, this
  module extracts up to `24` individual visible game entities (stack spells,
  non-basic battlefield permanents, viewer's hand cards, and key graveyard
  synergy cards), pairing each entity's `24`-dim live state vector with its
  universal rules-text signature (no card names!) so a 2-layer Entity-Attention
  Transformer can reason directly about card-to-card synergies (e.g.,
  Equipment + evasive attacker, sacrifice outlet + artifacts + drain, graveyard
  reanimation target + reanimation spell in hand, board wipe in hand vs.
  opponent's creature board).

  Hidden-information guarantees:
    * Opponent's hand is NEVER inspected.
    * Face-down opponent permanents are masked to generic 2/2 creatures so
      hidden morph identities can never leak.
    * Zero card-name lookup tables — every text signature describes types,
      subtypes, keywords, and rules text so unseen cards generalize natively.
  """

  @max_entities 24
  @entity_stat_dim 24
  @max_entities_v2 32
  @entity_stat_dim_v2 28
  @link_dim 4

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

  @combat_keywords [
    :lifelink,
    :deathtouch,
    :first_strike,
    :double_strike,
    :vigilance,
    :indestructible,
    :hexproof,
    :ward,
    :haste,
    :prowess,
    :flash
  ]

  @spec max_entities() :: pos_integer()
  def max_entities, do: @max_entities

  @spec entity_stat_dim() :: pos_integer()
  def entity_stat_dim, do: @entity_stat_dim

  @spec max_entities_v2() :: pos_integer()
  def max_entities_v2, do: @max_entities_v2

  @spec entity_stat_dim_v2() :: pos_integer()
  def entity_stat_dim_v2, do: @entity_stat_dim_v2

  @spec link_dim() :: pos_integer()
  def link_dim, do: @link_dim

  @doc """
  Extracts up to `#{@max_entities}` prioritized visible entities from `proj`
  strictly from `viewer_id`'s legal perspective.

  Returns `{entity_stats, entity_texts, entity_mask}` where:
    * `entity_stats` is a list of `K <= #{@max_entities}` float vectors of length `#{@entity_stat_dim}`
    * `entity_texts` is a list of `K` normalized universal rules-text strings
    * `entity_count` is `K` (caller pads to `#{@max_entities}` with zeros + mask)
  """
  @spec extract_entities(map(), String.t()) :: {[[float()]], [String.t()]}
  def extract_entities(proj, viewer_id) when is_map(proj) and is_binary(viewer_id) do
    players = Map.get(proj, :players, %{})
    me = Map.get(players, viewer_id, %{})

    bf = Map.get(proj, :battlefield, []) || []
    stack = Map.get(proj, :stack, []) || []
    my_hand = viewer_hand_cards(me)
    my_gy = Map.get(me, :graveyard, []) || []

    # Track which battlefield object_ids have an equipment/aura attached to them
    equipped_targets =
      bf
      |> Enum.reduce(MapSet.new(), fn obj, acc ->
        case Map.get(obj, :attached_to) do
          tid when is_integer(tid) -> MapSet.put(acc, tid)
          _ -> acc
        end
      end)

    {attacking_ids, blocking_ids} = combat_participant_ids(proj)

    # 1. Stack items (highest priority — active threats / responses on stack)
    stack_ents =
      stack
      |> Enum.take(4)
      |> Enum.map(fn obj ->
        zone_tag = if Map.get(obj, :controller_id) == viewer_id, do: :stack_mine, else: :stack_opp
        {zone_tag, obj}
      end)

    # 2. Battlefield permanents — keep all nonlands + artifact/creature/activated lands (e.g. Blinkmoth, Darksteel Citadel)
    bf_interesting =
      bf
      |> Enum.filter(&interesting_permanent?/1)
      |> Enum.sort_by(&bf_priority(&1, viewer_id, equipped_targets))
      |> Enum.take(14)
      |> Enum.map(fn obj ->
        zone_tag = if Map.get(obj, :controller_id) == viewer_id, do: :my_bf, else: :opp_bf
        {zone_tag, obj}
      end)

    # 3. Viewer's own hand — prioritize nonland spells (threats, removal, wipes, reanimation, counters)
    hand_ents =
      my_hand
      |> Enum.reject(&pure_basic_land?/1)
      |> Enum.sort_by(fn obj ->
        is_land = if has_type?(obj, :land), do: 1, else: 0
        mv = to_f(Map.get(obj, :mana_value, 0))
        {is_land, -mv}
      end)
      |> Enum.take(6)
      |> Enum.map(fn obj -> {:my_hand, obj} end)

    # 4. Top graveyard synergy cards in viewer's graveyard (biggest creatures for Reanimator + key spells)
    gy_ents =
      my_gy
      |> Enum.filter(
        &(has_type?(&1, :creature) or has_type?(&1, :instant) or has_type?(&1, :sorcery))
      )
      |> Enum.sort_by(fn obj ->
        is_c = if has_type?(obj, :creature), do: 0, else: 1
        pow = to_f(Map.get(obj, :power, 0))
        mv = to_f(Map.get(obj, :mana_value, 0))
        {is_c, -pow, -mv}
      end)
      |> Enum.take(3)
      |> Enum.map(fn obj -> {:my_gy, obj} end)

    selected =
      (stack_ents ++ bf_interesting ++ hand_ents ++ gy_ents)
      |> Enum.take(@max_entities)

    stats =
      Enum.map(selected, fn {ztag, obj} ->
        entity_stat_vec(ztag, obj, viewer_id, equipped_targets, attacking_ids, blocking_ids)
      end)

    texts =
      Enum.map(selected, fn {ztag, obj} ->
        entity_text(ztag, obj, viewer_id)
      end)

    {stats, texts}
  end

  @doc """
  Rung 7 expanded entity extractor (`#{@max_entities_v2}` entities × `#{@entity_stat_dim_v2}` stats),
  adding opponent graveyard synergy targets (`:opp_gy`), `+1/+1` counters,
  summoning sickness, legendary status, and hidden-info-safe runtime `safe_names`
  (strictly `""` for opponent face-down morphs, never inspecting opponent hand)
  for zero-memorization structural Option-to-Entity Linking.

  Returns `{entity_stats, entity_texts, safe_names, zone_tags}`.
  """
  @spec extract_entities_v2(map(), String.t()) ::
          {[[float()]], [String.t()], [String.t()], [atom()]}
  def extract_entities_v2(proj, viewer_id) when is_map(proj) and is_binary(viewer_id) do
    {stats, texts, names, zones, _} = indexed_entities(proj, viewer_id)
    {stats, texts, names, zones}
  end

  @doc "Return v2 inputs with parallel object IDs for joins only. IDs are never embedded."
  def indexed_entities(proj, viewer_id) do
    players = Map.get(proj, :players, %{})
    me = Map.get(players, viewer_id, %{})

    opp =
      players
      |> Enum.find_value(%{}, fn {pid, p} -> if pid != viewer_id, do: p, else: nil end)

    bf = Map.get(proj, :battlefield, []) || []
    stack = Map.get(proj, :stack, []) || []
    my_hand = viewer_hand_cards(me)
    my_gy = Map.get(me, :graveyard, []) || []
    opp_gy = Map.get(opp, :graveyard, []) || []

    equipped_targets =
      bf
      |> Enum.reduce(MapSet.new(), fn obj, acc ->
        case Map.get(obj, :attached_to) do
          tid when is_integer(tid) -> MapSet.put(acc, tid)
          _ -> acc
        end
      end)

    {attacking_ids, blocking_ids} = combat_participant_ids(proj)

    stack_ents =
      stack
      |> Enum.take(4)
      |> Enum.map(fn obj ->
        zone_tag = if Map.get(obj, :controller_id) == viewer_id, do: :stack_mine, else: :stack_opp
        {zone_tag, obj}
      end)

    bf_interesting =
      bf
      |> Enum.filter(&interesting_permanent?/1)
      |> Enum.sort_by(&bf_priority(&1, viewer_id, equipped_targets))
      |> Enum.take(16)
      |> Enum.map(fn obj ->
        zone_tag = if Map.get(obj, :controller_id) == viewer_id, do: :my_bf, else: :opp_bf
        {zone_tag, obj}
      end)

    hand_ents =
      my_hand
      |> Enum.reject(&pure_basic_land?/1)
      |> Enum.sort_by(fn obj ->
        is_land = if has_type?(obj, :land), do: 1, else: 0
        mv = to_f(Map.get(obj, :mana_value, 0))
        {is_land, -mv}
      end)
      |> Enum.take(6)
      |> Enum.map(fn obj -> {:my_hand, obj} end)

    gy_sort = fn obj ->
      is_c = if has_type?(obj, :creature), do: 0, else: 1
      pow = to_f(Map.get(obj, :power, 0))
      mv = to_f(Map.get(obj, :mana_value, 0))
      {is_c, -pow, -mv}
    end

    my_gy_ents =
      my_gy
      |> Enum.filter(
        &(has_type?(&1, :creature) or has_type?(&1, :instant) or has_type?(&1, :sorcery))
      )
      |> Enum.sort_by(gy_sort)
      |> Enum.take(3)
      |> Enum.map(fn obj -> {:my_gy, obj} end)

    opp_gy_ents =
      opp_gy
      |> Enum.filter(
        &(has_type?(&1, :creature) or has_type?(&1, :instant) or has_type?(&1, :sorcery))
      )
      |> Enum.sort_by(gy_sort)
      |> Enum.take(3)
      |> Enum.map(fn obj -> {:opp_gy, obj} end)

    selected =
      (stack_ents ++ bf_interesting ++ hand_ents ++ my_gy_ents ++ opp_gy_ents)
      |> Enum.take(@max_entities_v2)

    stats =
      Enum.map(selected, fn {ztag, obj} ->
        entity_stat_vec_v2(ztag, obj, viewer_id, equipped_targets, attacking_ids, blocking_ids)
      end)

    texts = Enum.map(selected, fn {ztag, obj} -> entity_text(ztag, obj, viewer_id) end)

    safe_names =
      Enum.map(selected, fn {ztag, obj} ->
        if hidden_morph?(ztag, obj, viewer_id) do
          ""
        else
          to_string(Map.get(obj, :name, ""))
        end
      end)

    zone_tags = Enum.map(selected, &elem(&1, 0))

    ids =
      Enum.map(selected, fn {zone, c} ->
        if not hidden_morph?(zone, c, viewer_id), do: c[:object_id]
      end)

    {stats, texts, safe_names, zone_tags, ids}
  end

  @doc """
  Bind a cast, activation or land drop to its explicit source ID when present.
  If the source was truncated, do not substitute a same-named card.
  Preserve distinct target links and the legacy path for unindexed options.
  """
  def indexed_links(texts, names, zones, ids, limit) do
    legacy =
      compute_option_entity_links_sparse(texts, names, zones, limit)
      |> Enum.group_by(&elem(&1, 0))

    texts
    |> Enum.take(limit)
    |> Enum.with_index()
    |> Enum.flat_map(fn {t, k} ->
      links = Map.get(legacy, k, [])

      case Regex.run(~r/^(cast|activate|play land|play):? +\[#(\d+)\]/i, t) do
        [_, verb, id] ->
          oid = String.to_integer(id)
          idx = Enum.find_index(ids, &(&1 == oid))
          targets = for {_, e, m} <- links, e != idx, Bitwise.band(m, 4) > 0, do: {k, e, 5}

          if idx do
            hand = Enum.at(zones, idx) == :my_hand and String.downcase(verb) != "activate"
            [{k, idx, if(hand, do: 11, else: 3)} | targets]
          else
            targets
          end

        _ ->
          links
      end
    end)
  end

  @doc """
  Computes compact sparse Option-to-Entity structural links `[{k_idx, e_idx, bitmask}]`
  strictly via runtime string matching between legal `option_texts` and visible
  `safe_names` (ZERO card-name memorization, 100% OOD-universal, morph-safe!).

  Bitmask flags (4 bits):
    * bit 0 (`1`): `mentioned?` — entity name appears in option text
    * bit 1 (`2`): `is_source?` — entity appears in the source/action prefix
    * bit 2 (`4`): `is_target?` — entity appears as target/defender/recipient
    * bit 3 (`8`): `is_hand_cast?` — entity is in `:my_hand` and option casts/plays it
  """
  @spec compute_option_entity_links_sparse([String.t()], [String.t()], [atom()], pos_integer()) ::
          [{non_neg_integer(), non_neg_integer(), non_neg_integer()}]
  def compute_option_entity_links_sparse(option_texts, safe_names, zone_tags, max_k \\ 16) do
    ent_info =
      safe_names
      |> Enum.zip(zone_tags)
      |> Enum.take(@max_entities_v2)
      |> Enum.with_index()
      |> Enum.flat_map(fn {{name, ztag}, e_idx} ->
        down = name |> String.trim() |> String.downcase()
        if String.length(down) >= 3, do: [{e_idx, down, ztag}], else: []
      end)

    if ent_info == [] do
      []
    else
      option_texts
      |> Enum.take(max_k)
      |> Enum.with_index()
      |> Enum.flat_map(fn {opt_text, k_idx} ->
        opt_down = opt_text |> to_string() |> String.downcase()
        {prefix, suffix, explicit_target_opt?} = split_action_target(opt_down)

        hand_cast_opt? =
          String.starts_with?(opt_down, ["cast ", "cast:", "play ", "play:"])

        Enum.flat_map(ent_info, fn {e_idx, name_down, ztag} ->
          if String.contains?(opt_down, name_down) do
            in_pre? = String.contains?(prefix, name_down)
            in_suf? = String.contains?(suffix, name_down)

            is_tgt? = in_suf? or (explicit_target_opt? and in_pre?)
            is_src? = in_pre? and not explicit_target_opt?
            is_hcast? = ztag == :my_hand and is_src? and hand_cast_opt?

            mask =
              1 +
                if(is_src?, do: 2, else: 0) +
                if(is_tgt?, do: 4, else: 0) +
                if(is_hcast?, do: 8, else: 0)

            [{k_idx, e_idx, mask}]
          else
            []
          end
        end)
      end)
    end
  end

  defp split_action_target(opt_down) do
    cond do
      String.starts_with?(opt_down, "target:") or String.starts_with?(opt_down, "target ") or
          String.starts_with?(opt_down, "choose ") ->
        {opt_down, opt_down, true}

      true ->
        case Regex.split(
               ~r/\s+(?:targeting|target|->|blocking|block|onto|with|on)\s+/,
               opt_down,
               parts: 2
             ) do
          [pre, suf] -> {pre, suf, false}
          _ -> {opt_down, "", false}
        end
    end
  end

  @doc """
  Builds a universal, card-name-free rules-text signature for an object so
  `all-MiniLM-L6-v2` embeds its mechanics cleanly and caches 100% in ETS.
  """
  @spec entity_text(atom(), map(), String.t()) :: String.t()
  def entity_text(zone_tag, obj, viewer_id) do
    hidden_morph? =
      Map.get(obj, :face_down?, false) == true and
        zone_tag in [:opp_bf, :stack_opp] and
        Map.get(obj, :controller_id) != viewer_id

    if hidden_morph? do
      "creature face-down 2/2"
    else
      types =
        (Map.get(obj, :types, []) || [])
        |> Enum.map(&to_string/1)
        |> Enum.join(" ")

      subtypes =
        (Map.get(obj, :subtypes, []) || [])
        |> Enum.take(3)
        |> Enum.map(&to_string/1)
        |> Enum.join(" ")

      kws =
        (Map.get(obj, :keywords, []) || [])
        |> Enum.map(&kw_name/1)
        |> Enum.uniq()
        |> Enum.sort()
        |> Enum.join(" ")

      ab_text =
        (Map.get(obj, :abilities, []) || [])
        |> Enum.reject(&Map.get(&1, :from_keyword?, false))
        |> Enum.map(&to_string(Map.get(&1, :text, "")))
        |> Enum.reject(&(&1 == ""))
        |> Enum.join(" / ")

      # Strip card's own name from its rules text so identical mechanics across cards share embeddings!
      card_name = to_string(Map.get(obj, :name, ""))

      clean_ab =
        if card_name != "" and String.length(card_name) >= 3 do
          String.replace(ab_text, card_name, "CARD")
        else
          ab_text
        end

      [types, subtypes, kws, clean_ab]
      |> Enum.reject(&(&1 == ""))
      |> Enum.join(" | ")
      |> String.replace(~r/\s+/, " ")
      |> String.trim()
      |> String.slice(0, 220)
    end
  end

  # --- Per-Entity Stat Vector (24 floats) ---

  defp entity_stat_vec(zone_tag, obj, viewer_id, equipped_targets, attacking_ids, blocking_ids) do
    hidden_morph? =
      Map.get(obj, :face_down?, false) == true and
        zone_tag in [:opp_bf, :stack_opp] and
        Map.get(obj, :controller_id) != viewer_id

    oid = Map.get(obj, :object_id)

    # 1. Zone/controller one-hot (6)
    z_my_bf = bool_f(zone_tag == :my_bf)
    z_opp_bf = bool_f(zone_tag == :opp_bf)
    z_my_hand = bool_f(zone_tag == :my_hand)
    z_st_mine = bool_f(zone_tag == :stack_mine)
    z_st_opp = bool_f(zone_tag == :stack_opp)
    z_my_gy = bool_f(zone_tag == :my_gy)

    # 2. Types (6)
    t_creat = bool_f(hidden_morph? or has_type?(obj, :creature))
    t_art = bool_f(not hidden_morph? and has_type?(obj, :artifact))
    t_ench = bool_f(not hidden_morph? and has_type?(obj, :enchantment))
    t_pw = bool_f(not hidden_morph? and has_type?(obj, :planeswalker))
    t_spell = bool_f(not hidden_morph? and (has_type?(obj, :instant) or has_type?(obj, :sorcery)))
    t_land = bool_f(not hidden_morph? and has_type?(obj, :land))

    # 3. Combat / numeric stats (7)
    pow = if hidden_morph?, do: 2.0, else: to_f(Map.get(obj, :power, 0))
    tough = if hidden_morph?, do: 2.0, else: to_f(Map.get(obj, :toughness, 0))
    mv = if hidden_morph?, do: 0.0, else: to_f(Map.get(obj, :mana_value, 0))
    tapped = bool_f(Map.get(obj, :tapped?, false) == true)
    attacking = bool_f(is_integer(oid) and MapSet.member?(attacking_ids, oid))
    blocking = bool_f(is_integer(oid) and MapSet.member?(blocking_ids, oid))
    dmg = to_f(Map.get(obj, :damage_marked, 0))

    # 4. Keywords, counters, attachment, activated abilities (5)
    kws = if hidden_morph?, do: [], else: Map.get(obj, :keywords, []) || []
    evasive = bool_f(Enum.any?(kws, &evasion_kw?/1))
    combat_kw = bool_f(Enum.any?(kws, &combat_kw?/1))

    counters_sum = total_counters(obj)

    attached_or_equipped =
      bool_f(
        Map.get(obj, :attached_to) != nil or
          (is_integer(oid) and MapSet.member?(equipped_targets, oid))
      )

    has_activated =
      bool_f(
        not hidden_morph? and
          Enum.any?(Map.get(obj, :abilities, []) || [], fn ab ->
            Map.get(ab, :kind) == :activated and
              not String.contains?(to_string(Map.get(ab, :text, "")), "Add {")
          end)
      )

    [
      # 6 zone
      z_my_bf,
      z_opp_bf,
      z_my_hand,
      z_st_mine,
      z_st_opp,
      z_my_gy,
      # 6 type
      t_creat,
      t_art,
      t_ench,
      t_pw,
      t_spell,
      t_land,
      # 7 stats
      clamp(pow / 8.0, 0.0, 2.5),
      clamp(tough / 8.0, 0.0, 2.5),
      clamp(mv / 8.0, 0.0, 2.0),
      tapped,
      attacking,
      blocking,
      clamp(dmg / 6.0, 0.0, 2.0),
      # 5 synergy / abilities
      evasive,
      combat_kw,
      clamp(counters_sum / 6.0, 0.0, 2.5),
      attached_or_equipped,
      has_activated
    ]
  end

  defp hidden_morph?(zone_tag, obj, viewer_id) do
    Map.get(obj, :face_down?, false) == true and
      zone_tag in [:opp_bf, :stack_opp] and
      Map.get(obj, :controller_id) != viewer_id
  end

  defp entity_stat_vec_v2(zone_tag, obj, viewer_id, equipped_targets, attacking_ids, blocking_ids) do
    base24 =
      entity_stat_vec(zone_tag, obj, viewer_id, equipped_targets, attacking_ids, blocking_ids)

    hm? = hidden_morph?(zone_tag, obj, viewer_id)
    z_opp_gy = bool_f(zone_tag == :opp_gy)
    plus1 = if hm?, do: 0.0, else: plus1_counters(obj)
    sick = bool_f(not hm? and Map.get(obj, :summoning_sick?, false) == true)

    legendary =
      bool_f(not hm? and :legendary in (Map.get(obj, :supertypes, []) || []))

    base24 ++ [z_opp_gy, clamp(plus1 / 4.0, 0.0, 2.5), sick, legendary]
  end

  defp plus1_counters(obj) do
    case Map.get(obj, :counters) do
      m when is_map(m) ->
        to_f(
          Map.get(m, :plus_one_plus_one) ||
            Map.get(m, "+1/+1") ||
            Map.get(m, :p1p1) ||
            0
        )

      _ ->
        0.0
    end
  end

  # --- Helpers ---

  defp interesting_permanent?(obj) do
    not has_type?(obj, :land) or
      has_type?(obj, :creature) or
      has_type?(obj, :artifact) or
      Enum.any?(Map.get(obj, :abilities, []) || [], fn ab ->
        txt = to_string(Map.get(ab, :text, ""))
        Map.get(ab, :kind) == :activated and not String.contains?(txt, "Add {")
      end)
  end

  defp pure_basic_land?(obj) do
    has_type?(obj, :land) and
      not has_type?(obj, :artifact) and
      not Enum.any?(Map.get(obj, :keywords, []) || [], &(&1 == :cycling)) and
      not Enum.any?(Map.get(obj, :abilities, []) || [], fn ab ->
        txt = to_string(Map.get(ab, :text, ""))
        Map.get(ab, :kind) == :activated and not String.contains?(txt, "Add {")
      end)
  end

  defp bf_priority(obj, viewer_id, equipped_targets) do
    oid = Map.get(obj, :object_id)
    mine = if Map.get(obj, :controller_id) == viewer_id, do: 0, else: 1
    hm? = Map.get(obj, :face_down?, false) == true and mine == 1

    is_land_only =
      if not hm? and has_type?(obj, :land) and not has_type?(obj, :creature), do: 1, else: 0

    is_pw = if not hm? and has_type?(obj, :planeswalker), do: 0, else: 1

    is_eq =
      if Map.get(obj, :attached_to) != nil or MapSet.member?(equipped_targets, oid),
        do: 0,
        else: 1

    pow = if hm?, do: 2.0, else: to_f(Map.get(obj, :power, 0))
    mv = if hm?, do: 0.0, else: to_f(Map.get(obj, :mana_value, 0))
    {is_land_only, is_pw, is_eq, -pow, -mv, mine}
  end

  defp combat_participant_ids(proj) do
    case Map.get(proj, :combat) do
      %{attackers: atks} = combat ->
        atk_ids =
          cond do
            is_list(atks) ->
              Enum.reduce(atks, MapSet.new(), fn
                %{attacker_id: id}, acc -> MapSet.put(acc, id)
                %{object_id: id}, acc -> MapSet.put(acc, id)
                id, acc when is_integer(id) -> MapSet.put(acc, id)
                _, acc -> acc
              end)

            is_map(atks) ->
              atks |> Map.keys() |> Enum.filter(&is_integer/1) |> MapSet.new()

            true ->
              MapSet.new()
          end

        blks = Map.get(combat, :blockers, [])

        blk_ids =
          cond do
            is_list(blks) ->
              Enum.reduce(blks, MapSet.new(), fn
                %{blocker_id: id}, acc -> MapSet.put(acc, id)
                %{object_id: id}, acc -> MapSet.put(acc, id)
                id, acc when is_integer(id) -> MapSet.put(acc, id)
                _, acc -> acc
              end)

            is_map(blks) ->
              blks |> Map.keys() |> Enum.filter(&is_integer/1) |> MapSet.new()

            true ->
              MapSet.new()
          end

        {atk_ids, blk_ids}

      _ ->
        {MapSet.new(), MapSet.new()}
    end
  end

  defp total_counters(obj) do
    loy = to_f(Map.get(obj, :loyalty, 0))

    c_sum =
      case Map.get(obj, :counters) do
        m when is_map(m) ->
          Enum.reduce(m, 0.0, fn {_k, v}, acc -> acc + to_f(v) end)

        _ ->
          0.0
      end

    max(loy, c_sum)
  end

  defp viewer_hand_cards(player) do
    case Map.get(player, :hand) do
      list when is_list(list) -> list
      _ -> []
    end
  end

  defp has_type?(obj, target), do: target in (Map.get(obj, :types, []) || [])

  defp evasion_kw?(kw) when is_atom(kw), do: kw in @evasion_keywords
  defp evasion_kw?({kw, _}) when is_atom(kw), do: kw in @evasion_keywords
  defp evasion_kw?(_), do: false

  defp combat_kw?(kw) when is_atom(kw), do: kw in @combat_keywords
  defp combat_kw?({kw, _}) when is_atom(kw), do: kw in @combat_keywords
  defp combat_kw?(_), do: false

  defp kw_name(kw) when is_atom(kw), do: Atom.to_string(kw)
  defp kw_name({kw, _}) when is_atom(kw), do: Atom.to_string(kw)
  defp kw_name(other), do: to_string(other)

  defp bool_f(true), do: 1.0
  defp bool_f(false), do: 0.0

  defp to_f(v) when is_integer(v), do: v * 1.0
  defp to_f(v) when is_float(v), do: v
  defp to_f(_), do: 0.0

  defp clamp(v, lo, hi), do: v |> max(lo) |> min(hi)
end

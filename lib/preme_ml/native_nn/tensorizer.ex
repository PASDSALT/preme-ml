defmodule PremeMl.NativeNN.Tensorizer do
  @moduledoc """
  Converts `PremeMl.Native` structured requests (or player states for value
  evaluation) into fixed-schema dense `Nx.BinaryBackend` tensors suitable for
  the `PremeMl.NativeNN.Model` Relational Entity Graph-Transformer.

  Guarantees:
    * Zero card names, zero oracle prose, zero object-ID magnitudes.
    * Strictly object-ID permutation invariant (canonical sort never uses raw IDs).
    * Action-referenced, source, assigned, and stack endpoints are pinned before
      any node truncation (`N_bucket` up to `128`).
    * Both `{:object, oid}` and `{:player, pid}` map into uniform node slots
      (slots `1` = viewer, `2` = opponent) for exact edge biases and gathers.
    * Pairwise directed edges are packed as `:u16` bitmasks (14 directed channels)
      to keep host RAM compact.
  """

  alias PremeMl.Native.{IR, Roles}

  @node_dim 172
  @global_dim 64
  @act_dim 68
  @edge_dim 14

  @node_buckets [32, 64, 128]
  @action_buckets [16, 32, 64]

  def node_dim, do: @node_dim
  def global_dim, do: @global_dim
  def act_dim, do: @act_dim
  def edge_dim, do: @edge_dim
  def node_buckets, do: @node_buckets
  def action_buckets, do: @action_buckets

  @zones [
    :battlefield,
    :hand,
    :stack,
    :graveyard,
    :exile,
    :command,
    :prompt,
    :library_top,
    :entering_battlefield
  ]

  @zone_priority %{
    stack: 0,
    prompt: 1,
    battlefield: 2,
    hand: 3,
    library_top: 4,
    entering_battlefield: 5,
    command: 6,
    exile: 7,
    graveyard: 8
  }

  @types [:land, :creature, :artifact, :enchantment, :planeswalker, :instant, :sorcery, :battle]
  @supertypes [:basic, :legendary, :snow]
  @colors [:white, :blue, :black, :red, :green]
  @mana_cost_keys [:W, :U, :B, :R, :G, :C]
  @mana_prod_keys [:W, :U, :B, :R, :G, :C, :any]

  @keyword_slots [
    :flying,
    :reach,
    :first_strike,
    :double_strike,
    :deathtouch,
    :lifelink,
    :trample,
    :vigilance,
    :haste,
    :menace,
    :flash,
    :hexproof,
    :indestructible,
    :shroud,
    :defender,
    :shadow,
    :fear,
    :intimidate,
    :ward
  ]

  @ability_kinds [:spell, :activated, :triggered, :static, :replacement, :mana]
  @trigger_events [
    :etb,
    :dies,
    :attacks,
    :combat_damage,
    :cast_spell,
    :leaves_battlefield,
    :blocks,
    :upkeep,
    :end_step,
    :beginning_of_combat,
    {:upkeep, :controller},
    {:upkeep, :opponent},
    {:upkeep, :any},
    {:end_step, :controller},
    {:end_step, :opponent},
    {:end_step, :any},
    {:beginning_of_combat, :controller},
    {:beginning_of_combat, :opponent},
    {:beginning_of_combat, :any},
    :other_trigger
  ]
  @non_mana_costs [
    :tap,
    :sacrifice,
    :discard,
    :pay_life,
    :exile_gy,
    :loyalty_plus,
    :loyalty_minus
  ]

  @card_effects [
    :damage_small,
    :damage_big,
    :destroy,
    :exile,
    :bounce,
    :reanimate,
    :counter_spell,
    :draw_cards,
    :scry_surveil,
    :tutor,
    :discard_opp,
    :mill,
    :create_token,
    :life_gain,
    :life_loss,
    :pump_pt,
    :debuff_pt,
    :grant_keyword,
    :grant_ability,
    :anthem_static,
    :lock_rule,
    :tap_effect,
    :untap_effect,
    :add_p1p1,
    :attach,
    :ramp_mana,
    :modal,
    :alt_cast,
    :replacement_tap,
    :replacement_prevent
  ]

  @action_ir_effects [
    :damage_small,
    :damage_big,
    :destroy,
    :exile,
    :bounce,
    :reanimate,
    :counter_spell,
    :draw_cards,
    :scry_surveil,
    :tutor,
    :discard_opp,
    :create_token,
    :life_gain,
    :pump_pt,
    :debuff_pt,
    :tap_effect,
    :add_p1p1,
    :attach
  ]

  @decision_kinds [
    :priority,
    :declare_attackers,
    :declare_blockers,
    :choose_targets,
    :choose_modes,
    :mulligan_decision,
    :mulligan_bottom,
    :confirm_may,
    :choose_kicker,
    :choose_buyback,
    :pay_optional_cost,
    :choose_x,
    :scry,
    :surveil,
    :discard,
    :cleanup_discard,
    :sacrifice_objects,
    :pay_cost_objects,
    :choose_objects,
    :search_library,
    :choose_player,
    :choose_starting_player
  ]

  @phases [:beginning, :precombat_main, :combat, :postcombat_main, :ending]

  @steps [
    :untap,
    :upkeep,
    :draw,
    :main,
    :begin_combat,
    :declare_attackers,
    :declare_blockers,
    :combat_damage,
    :end_of_combat,
    :end_step,
    :cleanup
  ]

  @verb_index %{
    :pass_priority => 0,
    {:play_land, nil} => 1,
    {:cast_spell, :normal} => 2,
    {:cast_spell, :flashback} => 3,
    {:cast_spell, :alternative} => 4,
    {:cast_spell, :morph} => 5,
    {:cast_spell, nil} => 2,
    {:activate_ability, nil} => 6,
    {:special_action, :turn_face_up} => 7,
    {:special_action, :suspend} => 8,
    :attack => 9,
    :block => 10,
    :target => 11,
    :select => 12,
    :hold => 13,
    :keep => 14,
    :mulligan => 15,
    true => 16,
    false => 17,
    :top => 18,
    :bury => 19,
    :mode => 20,
    :choose_x => 21,
    :choose => 22,
    :cast => 23,
    :done => 24
  }

  @edge_bits %{
    attached_to: {0, 1},
    targets: {2, 3},
    source: {4, 5},
    attacks: {6, 7},
    blocks: {8, 9},
    assigned: {10, 11},
    chosen: {12, 13}
  }

  @object_assigned_kinds [
    :discard,
    :cleanup_discard,
    :mulligan_bottom,
    :pay_cost_objects,
    :sacrifice_objects,
    :choose_objects,
    :search_library,
    :order_library_cards,
    :order_graveyard_cards
  ]

  @doc "Choose the smallest power-of-2 bucket >= `count`, capped at max bucket."
  def node_bucket(count) when is_integer(count) do
    Enum.find(@node_buckets, List.last(@node_buckets), &(&1 >= count))
  end

  def action_bucket(count) when is_integer(count) do
    Enum.find(@action_buckets, List.last(@action_buckets), &(&1 >= count))
  end

  @doc """
  Encodes a single `PremeMl.Native` request into plain Erlang lists/maps
  ready for batching into `Nx.BinaryBackend` tensors.

  Pass `n_bucket` and `a_bucket` (or omit to auto-pick).
  If `length(req.actions) > a_bucket`, pass `action_slice: {offset, len}`
  to encode a chunk of actions (used by `Runtime` for >64 actions).
  """
  def encode_request(%{state: %{version: v} = s} = req, opts \\ []) when v in [1, 2] do
    raw_actions =
      case opts[:action_slice] do
        {offset, len} -> Enum.slice(req.actions, offset, len)
        nil -> req.actions
      end

    n_cards = map_size(s.nodes)
    n_bucket = Keyword.get(opts, :n_bucket) || node_bucket(n_cards + 3)
    a_bucket = Keyword.get(opts, :a_bucket) || action_bucket(max(1, length(raw_actions)))

    # Pin endpoints across ALL req.actions (even when action_slice is active) so
    # node truncation and board representation stay invariant across chunks.
    board = encode_board(s, req.kind, req.source, req.assigned, req.actions, n_bucket)
    acts = encode_actions(req, raw_actions, s, board.slot_map, n_bucket, a_bucket)

    Map.merge(board, acts)
    |> Map.put(:n_bucket, n_bucket)
    |> Map.put(:a_bucket, a_bucket)
    |> Map.put(:num_actions, length(raw_actions))
  end

  @doc """
  Encodes a state alone (without actions) for Value-only inference or training.
  """
  def encode_state(%{version: v} = s, opts \\ []) when v in [1, 2] do
    n_bucket = Keyword.get(opts, :n_bucket) || node_bucket(map_size(s.nodes) + 3)
    kind = Keyword.get(opts, :kind, :priority)
    board = encode_board(s, kind, nil, %{}, [], n_bucket)
    Map.put(board, :n_bucket, n_bucket)
  end

  @doc """
  Packs a list of encoded examples (all sharing the same `n_bucket` and `a_bucket`)
  into a map of `Nx.BinaryBackend` tensors with leading batch dimension `B`.
  """
  def batch_policy_examples(encoded_list, opts \\ [])
      when is_list(encoded_list) and encoded_list != [] do
    first = hd(encoded_list)
    n = first.n_bucket
    a = first.a_bucket
    pad_to = Keyword.get(opts, :pad_to, length(encoded_list))
    b_real = length(encoded_list)
    pad_count = max(0, pad_to - b_real)

    items =
      if pad_count > 0 do
        encoded_list ++ List.duplicate(zero_policy_item(n, a), pad_count)
      else
        encoded_list
      end

    b = length(items)

    %{
      "global_x" => pack_f32(Enum.map(items, & &1.global_x), {b, @global_dim}),
      "node_x" => pack_f32(Enum.map(items, & &1.node_x), {b, n, @node_dim}),
      "node_mask" => pack_f32(Enum.map(items, & &1.node_mask), {b, n}),
      "active_mask" => pack_f32(Enum.map(items, & &1.active_mask), {b, n}),
      "hand_mask" => pack_f32(Enum.map(items, & &1.hand_mask), {b, n}),
      "gy_mask" => pack_f32(Enum.map(items, & &1.gy_mask), {b, n}),
      "edge_u16" => pack_u16(Enum.map(items, & &1.edge_u16), {b, n, n}),
      "act_x" => pack_f32(Enum.map(items, & &1.act_x), {b, a, @act_dim}),
      "act_mask" => pack_f32(Enum.map(items, & &1.act_mask), {b, a}),
      "src_idx" => pack_s32(Enum.map(items, & &1.src_idx), {b, a}),
      "src_valid" => pack_f32(Enum.map(items, & &1.src_valid), {b, a}),
      "dst_idx" => pack_s32(Enum.map(items, & &1.dst_idx), {b, a}),
      "dst_valid" => pack_f32(Enum.map(items, & &1.dst_valid), {b, a})
    }
  end

  @doc """
  Packs a list of encoded states (sharing `n_bucket`) into Value-only `Nx.BinaryBackend` tensors.
  """
  def batch_value_examples(encoded_list, opts \\ [])
      when is_list(encoded_list) and encoded_list != [] do
    first = hd(encoded_list)
    n = first.n_bucket
    pad_to = Keyword.get(opts, :pad_to, length(encoded_list))
    b_real = length(encoded_list)
    pad_count = max(0, pad_to - b_real)

    items =
      if pad_count > 0 do
        encoded_list ++ List.duplicate(zero_value_item(n), pad_count)
      else
        encoded_list
      end

    b = length(items)

    %{
      "global_x" => pack_f32(Enum.map(items, & &1.global_x), {b, @global_dim}),
      "node_x" => pack_f32(Enum.map(items, & &1.node_x), {b, n, @node_dim}),
      "node_mask" => pack_f32(Enum.map(items, & &1.node_mask), {b, n}),
      "active_mask" => pack_f32(Enum.map(items, & &1.active_mask), {b, n}),
      "hand_mask" => pack_f32(Enum.map(items, & &1.hand_mask), {b, n}),
      "gy_mask" => pack_f32(Enum.map(items, & &1.gy_mask), {b, n}),
      "edge_u16" => pack_u16(Enum.map(items, & &1.edge_u16), {b, n, n})
    }
  end

  @doc """
  Pads a target probability list `probs` to length `a_bucket` (matching `batch_policy_examples`).
  """
  def pad_probs(probs, a_bucket) when is_list(probs) do
    len = length(probs)

    if len >= a_bucket do
      Enum.take(probs, a_bucket)
    else
      probs ++ List.duplicate(0.0, a_bucket - len)
    end
  end

  # --- Board Encoding ---

  defp encode_board(s, kind, source, assigned, raw_actions, n_bucket) do
    me = s.viewer
    opp = Enum.find(Map.keys(s.players), &(&1 != me)) || me
    all_edges = normalize_edges(s[:edges] || [], assigned_edges(kind, assigned, me))

    # Precompute public structural degree and attachment/combat indicators per object
    {out_deg, in_deg, attached_set, attacking_set, blocking_set} =
      Enum.reduce(all_edges, {%{}, %{}, MapSet.new(), MapSet.new(), MapSet.new()}, fn {u, rel, v},
                                                                                      {od, idg,
                                                                                       att, atk,
                                                                                       blk} ->
        od2 = Map.update(od, u, 1, &(&1 + 1))
        id2 = Map.update(idg, v, 1, &(&1 + 1))

        att2 =
          if rel == :attached_to do
            att |> maybe_put_oid(u) |> maybe_put_oid(v)
          else
            att
          end

        atk2 = if rel == :attacks, do: maybe_put_oid(atk, u), else: atk
        blk2 = if rel == :blocks, do: maybe_put_oid(blk, u), else: blk
        {od2, id2, att2, atk2, blk2}
      end)

    blocked_set = MapSet.new(s[:blocked] || [])

    # Collect pinned object IDs (action endpoints, source, assigned, stack targets/sources)
    pinned = collect_pinned(source, kind, assigned, raw_actions, s[:edges] || [])

    # Precompute IR and full public card vector per card, and sort canonically WITHOUT
    # ever consulting raw object_id (including full card_vec in sort_key breaks ties on
    # counters, keywords, damage_marked, summoning_sick?, mana_cost, etc. identically).
    card_entries =
      for {oid, c} <- s.nodes do
        ir = IR.extract_card(c)
        od = Map.get(out_deg, {:object, oid}, 0)
        idg = Map.get(in_deg, {:object, oid}, 0)
        deg = od + idg
        pin = if MapSet.member?(pinned, oid), do: 0, else: 1
        zp = Map.get(@zone_priority, c[:zone], 9)
        pos = -(c[:position] || 0)
        mine = if c[:controller_id] == me, do: 0, else: 1

        vec =
          card_node_vec(
            c,
            ir,
            me,
            MapSet.member?(attached_set, oid),
            MapSet.member?(attacking_set, oid),
            MapSet.member?(blocking_set, oid),
            MapSet.member?(blocked_set, oid)
          )

        sort_key = {
          pin,
          zp,
          pos,
          mine,
          -(c[:mana_value] || 0),
          -num_or_zero(c[:power]),
          -num_or_zero(c[:toughness]),
          if(c[:tapped?] == true, do: 1, else: 0),
          -deg,
          -od,
          -idg,
          Enum.sort(c[:subtypes] || []),
          vec
        }

        {sort_key, oid, c, vec}
      end

    max_cards = max(0, n_bucket - 3)
    kept_cards = card_entries |> Enum.sort_by(&elem(&1, 0)) |> Enum.take(max_cards)

    slot_map =
      kept_cards
      |> Enum.with_index(3)
      |> Enum.reduce(%{{:player, me} => 1, {:player, opp} => 2}, fn {{_, oid, _, _}, slot}, acc ->
        Map.put(acc, {:object, oid}, slot)
      end)

    global_node = global_node_vec()
    me_node = player_node_vec(s.players[me], true, s.active == me)
    opp_node = player_node_vec(s.players[opp], false, s.active == opp)
    card_nodes = Enum.map(kept_cards, &elem(&1, 3))

    real_count = 3 + length(kept_cards)
    pad_n = max(0, n_bucket - real_count)
    zero_node = List.duplicate(0.0, @node_dim)
    node_x = [global_node, me_node, opp_node | card_nodes] ++ List.duplicate(zero_node, pad_n)
    node_mask = List.duplicate(1.0, real_count) ++ List.duplicate(0.0, pad_n)

    {active_m, hand_m, gy_m} = build_zone_masks(kept_cards, pad_n)
    edge_u16 = build_edge_matrix(all_edges, slot_map, n_bucket)
    global_x = encode_global(s, kind, me, opp)

    %{
      global_x: global_x,
      node_x: node_x,
      node_mask: node_mask,
      active_mask: active_m,
      hand_mask: hand_m,
      gy_mask: gy_m,
      edge_u16: edge_u16,
      slot_map: slot_map
    }
  end

  defp collect_pinned(source, kind, assigned, raw_actions, edges) do
    acc = if is_integer(source), do: MapSet.new([source]), else: MapSet.new()

    acc =
      Enum.reduce(raw_actions, acc, fn a, set ->
        {_verb, src, dst} = Roles.resolve(%{kind: kind, source: source}, a)
        set = if is_integer(src), do: MapSet.put(set, src), else: set
        maybe_put_oid(set, dst)
      end)

    acc =
      case assigned do
        xs when is_list(xs) ->
          Enum.reduce(xs, acc, fn
            id, set when is_integer(id) and kind in @object_assigned_kinds -> MapSet.put(set, id)
            {:object, id}, set -> MapSet.put(set, id)
            _, set -> set
          end)

        m when is_map(m) ->
          Enum.reduce(m, acc, fn {k, v}, set ->
            set = if is_integer(k), do: MapSet.put(set, k), else: set

            Enum.reduce(List.wrap(v), set, fn
              id, s2 when is_integer(id) -> MapSet.put(s2, id)
              {:object, id}, s2 -> MapSet.put(s2, id)
              _, s2 -> s2
            end)
          end)

        _ ->
          acc
      end

    # Also pin stack targets & sources
    Enum.reduce(edges, acc, fn {u, rel, v}, set ->
      if rel in [:targets, :source, :attacks, :blocks] do
        set |> maybe_put_oid(u) |> maybe_put_oid(v)
      else
        set
      end
    end)
  end

  defp maybe_put_oid(set, {:object, id}) when is_integer(id), do: MapSet.put(set, id)
  defp maybe_put_oid(set, id) when is_integer(id), do: MapSet.put(set, id)
  defp maybe_put_oid(set, _), do: set

  defp normalize_edges(state_edges, assign_edges) do
    Enum.map(state_edges, fn {id, rel, dst} ->
      from = if match?({_, _}, id), do: id, else: {:object, id}
      {from, rel, dst}
    end) ++ assign_edges
  end

  defp assigned_edges(kind, xs, viewer) when is_list(xs) do
    cond do
      kind in @object_assigned_kinds ->
        for id <- xs, is_integer(id), do: {{:object, id}, :chosen, {:player, viewer}}

      kind == :choose_targets ->
        for t <- xs,
            match?({k, _} when k in [:object, :player], t),
            do: {t, :chosen, {:player, viewer}}

      true ->
        []
    end
  end

  defp assigned_edges(kind, m, viewer) when is_map(m) and kind in [:scry, :surveil] do
    top =
      for id <- Map.get(m, :top, []),
          is_integer(id),
          do: {{:object, id}, :chosen, {:player, viewer}}

    other_key = if kind == :scry, do: :bottom, else: :graveyard

    bury =
      for id <- Map.get(m, other_key, []),
          is_integer(id),
          do: {{:object, id}, :assigned, {:player, viewer}}

    top ++ bury
  end

  defp assigned_edges(_kind, m, _viewer) when is_map(m) do
    for {id, t} <- m,
        is_integer(id),
        dest <- List.wrap(t),
        dest_ref = if(is_integer(dest), do: {:object, dest}, else: dest),
        match?({k, _} when k in [:object, :player], dest_ref),
        do: {{:object, id}, :assigned, dest_ref}
  end

  defp assigned_edges(_, _, _), do: []

  defp build_zone_masks(kept_cards, pad_n) do
    # Slots 0, 1, 2 (global, me, opp) are pooled explicitly via CLS+player slice, not zone pools
    {act, hnd, gy} =
      Enum.reduce(kept_cards, {[], [], []}, fn {_, _, c, _}, {a, h, g} ->
        z = c[:zone]
        a_bit = if z in [:stack, :battlefield, :prompt, :entering_battlefield], do: 1.0, else: 0.0
        h_bit = if z in [:hand, :library_top], do: 1.0, else: 0.0
        g_bit = if z in [:graveyard, :exile, :command], do: 1.0, else: 0.0
        {[a_bit | a], [h_bit | h], [g_bit | g]}
      end)

    pad = List.duplicate(0.0, pad_n)
    prefix = [0.0, 0.0, 0.0]

    {prefix ++ Enum.reverse(act) ++ pad, prefix ++ Enum.reverse(hnd) ++ pad,
     prefix ++ Enum.reverse(gy) ++ pad}
  end

  defp build_edge_matrix(edges, slot_map, n_bucket) do
    edge_map =
      Enum.reduce(edges, %{}, fn {u, rel, v}, acc ->
        case {Map.get(slot_map, u), Map.get(slot_map, v), Map.get(@edge_bits, rel)} do
          {si, sj, {fwd_bit, rev_bit}} when is_integer(si) and is_integer(sj) ->
            acc
            |> Map.update(
              {si, sj},
              Bitwise.bsl(1, fwd_bit),
              &Bitwise.bor(&1, Bitwise.bsl(1, fwd_bit))
            )
            |> Map.update(
              {sj, si},
              Bitwise.bsl(1, rev_bit),
              &Bitwise.bor(&1, Bitwise.bsl(1, rev_bit))
            )

          _ ->
            acc
        end
      end)

    for i <- 0..(n_bucket - 1) do
      for j <- 0..(n_bucket - 1) do
        Map.get(edge_map, {i, j}, 0)
      end
    end
  end

  # --- Node Vectors (exact length = @node_dim = 172) ---

  defp global_node_vec do
    [1.0, 0.0, 0.0, 0.0] ++ List.duplicate(0.0, @node_dim - 4)
  end

  defp player_node_vec(p, is_me?, is_active?) do
    p = p || %{}
    supply = p[:mana_supply] || %{}
    pool = p[:mana_pool] || %{}
    ctrs = p[:counters] || %{}
    pool_sum = Enum.sum(for {_, v} <- pool, is_number(v), do: v)
    poison = Map.get(ctrs, "poison") || Map.get(ctrs, :poison) || 0

    kind_oh = if is_me?, do: [0.0, 1.0, 0.0, 0.0], else: [0.0, 0.0, 1.0, 0.0]
    zone_oh = List.duplicate(0.0, 9)
    own = [bool_f(is_me?), bool_f(is_me?)]
    card_stats = List.duplicate(0.0, 13)

    player_stats = [
      clamp((p[:life] || 20) / 20.0, -1.0, 3.0),
      clamp((p[:hand_size] || 0) / 7.0, 0.0, 2.5),
      clamp((p[:library_size] || 0) / 60.0, 0.0, 2.0),
      clamp((supply[:total_lands] || 0) / 8.0, 0.0, 2.5),
      clamp((supply[:untapped_lands] || 0) / 8.0, 0.0, 2.5),
      clamp((supply[:untapped_sources] || 0) / 8.0, 0.0, 2.5),
      clamp((supply[:W] || 0) / 4.0, 0.0, 2.5),
      clamp((supply[:U] || 0) / 4.0, 0.0, 2.5),
      clamp((supply[:B] || 0) / 4.0, 0.0, 2.5),
      clamp((supply[:R] || 0) / 4.0, 0.0, 2.5),
      clamp((supply[:G] || 0) / 4.0, 0.0, 2.5),
      clamp((supply[:C] || 0) / 4.0, 0.0, 2.5),
      clamp((supply[:any] || 0) / 4.0, 0.0, 2.5),
      clamp(pool_sum / 6.0, 0.0, 2.5),
      clamp(poison / 10.0, 0.0, 2.0),
      bool_f(is_active?)
    ]

    rest = List.duplicate(0.0, @node_dim - 44)
    kind_oh ++ zone_oh ++ own ++ card_stats ++ player_stats ++ rest
  end

  defp card_node_vec(c, ir, me, attached?, attacking?, blocking?, blocked?) do
    ctrs = c[:counters] || %{}
    p1p1 = Map.get(ctrs, "+1/+1", 0) + Map.get(ctrs, :plus_one_plus_one, 0)
    m1m1 = Map.get(ctrs, "-1/-1", 0) + Map.get(ctrs, :minus_one_minus_one, 0)

    other_c =
      Enum.sum(
        for {k, v} <- ctrs,
            k not in ["+1/+1", "-1/-1", :plus_one_plus_one, :minus_one_minus_one],
            is_number(v),
            do: v
      )

    mc = c[:mana_cost] || %{}
    stack = c[:stack] || %{}
    types = c[:types] || []
    supers = c[:supertypes] || []
    colors = c[:colors] || []

    kind_oh = [0.0, 0.0, 0.0, 1.0]
    zone_oh = Enum.map(@zones, &bool_f(c[:zone] == &1))
    own = [bool_f(c[:controller_id] == me), bool_f(c[:owner_id] == me)]

    card_stats = [
      clamp(num_or_zero(c[:power]) / 6.0, -1.0, 3.0),
      clamp(num_or_zero(c[:toughness]) / 6.0, -1.0, 3.0),
      clamp(num_or_zero(c[:damage_marked]) / 6.0, 0.0, 3.0),
      clamp(num_or_zero(c[:mana_value]) / 6.0, 0.0, 2.5),
      clamp(num_or_zero(c[:loyalty]) / 6.0, 0.0, 2.5),
      clamp(num_or_zero(c[:defense]) / 6.0, 0.0, 2.5),
      clamp(num_or_zero(c[:position]) / 12.0, 0.0, 2.5),
      clamp(p1p1 / 4.0, 0.0, 3.0),
      clamp(m1m1 / 4.0, 0.0, 3.0),
      clamp(other_c / 4.0, 0.0, 3.0),
      bool_f(is_number(c[:power]) and is_number(c[:toughness])),
      clamp(num_or_zero(stack[:x_value]) / 6.0, 0.0, 2.5),
      bool_f(attached?)
    ]

    player_stats = List.duplicate(0.0, 16)

    flags = [
      bool_f(c[:tapped?] == true),
      bool_f(c[:summoning_sick?] == true),
      bool_f(c[:face_down?] == true),
      bool_f(c[:token?] == true),
      bool_f(c[:renowned?] == true),
      bool_f(attacking?),
      bool_f(blocking?),
      bool_f(blocked?)
    ]

    type_bits = Enum.map(@types, &bool_f(&1 in types))
    super_bits = Enum.map(@supertypes, &bool_f(&1 in supers))
    color_bits = Enum.map(@colors, &bool_f(&1 in colors))

    mc_bits =
      Enum.map(@mana_cost_keys, &clamp(num_or_zero(mc[&1]) / 3.0, 0.0, 2.0)) ++
        [clamp(num_or_zero(mc[:generic]) / 6.0, 0.0, 2.5), bool_f(num_or_zero(mc[:X]) > 0)]

    prod_bits = Enum.map(@mana_prod_keys, &bool_f(MapSet.member?(ir.mana_colors, &1)))

    kws = ir.keywords
    landwalk_any? = Enum.any?(IR.landwalk_keywords(), &MapSet.member?(kws, &1))

    kw_bits =
      Enum.map(@keyword_slots, &bool_f(MapSet.member?(kws, &1))) ++
        [
          bool_f(landwalk_any?),
          bool_f(MapSet.member?(kws, :protection)),
          bool_f(
            MapSet.member?(kws, {:protection, :white}) or
              MapSet.member?(kws, {:protection, :everything})
          ),
          bool_f(
            MapSet.member?(kws, {:protection, :blue}) or
              MapSet.member?(kws, {:protection, :everything})
          ),
          bool_f(
            MapSet.member?(kws, {:protection, :black}) or
              MapSet.member?(kws, {:protection, :everything})
          ),
          bool_f(
            MapSet.member?(kws, {:protection, :red}) or
              MapSet.member?(kws, {:protection, :everything})
          ),
          bool_f(
            MapSet.member?(kws, {:protection, :green}) or
              MapSet.member?(kws, {:protection, :everything})
          )
        ]

    ab_bits = Enum.map(@ability_kinds, &bool_f(MapSet.member?(ir.ability_kinds, &1)))
    trig_bits = Enum.map(@trigger_events, &bool_f(MapSet.member?(ir.trigger_events, &1)))
    cost_bits = Enum.map(@non_mana_costs, &bool_f(MapSet.member?(ir.costs, &1)))
    eff_bits = Enum.map(@card_effects, &bool_f(MapSet.member?(ir.effects, &1)))

    kind_oh ++
      zone_oh ++
      own ++
      card_stats ++
      player_stats ++
      flags ++
      type_bits ++
      super_bits ++
      color_bits ++
      mc_bits ++
      prod_bits ++
      kw_bits ++
      ab_bits ++
      trig_bits ++
      cost_bits ++
      eff_bits
  end

  # --- Global Context Vector (exact length = @global_dim = 64) ---

  defp encode_global(s, kind, me, opp) do
    kind_oh = one_hot_with_other(kind, @decision_kinds)
    phase_oh = Enum.map(@phases, &bool_f(s[:phase] == &1))
    step_oh = one_hot_with_other(s[:step], @steps)

    p_me = s.players[me] || %{}
    p_opp = s.players[opp] || %{}
    sup_me = p_me[:mana_supply] || %{}
    sup_opp = p_opp[:mana_supply] || %{}

    {my_pow, opp_pow, stack_n} =
      Enum.reduce(s.nodes, {0, 0, 0}, fn {_, c}, {mp, op, st} ->
        cond do
          c[:zone] == :stack ->
            {mp, op, st + 1}

          c[:zone] == :battlefield and :creature in (c[:types] || []) and is_number(c[:power]) ->
            if c[:controller_id] == me, do: {mp + c.power, op, st}, else: {mp, op + c.power, st}

          true ->
            {mp, op, st}
        end
      end)

    atk_n = Enum.count(s[:edges] || [], fn {_, rel, _} -> rel == :attacks end)
    prompt = s[:prompt] || %{}

    scalars = [
      clamp((s[:turn] || 1) / 15.0, 0.0, 2.5),
      bool_f(s[:active] == me),
      bool_f(s[:priority] == me),
      bool_f(me in List.wrap(s[:passed])),
      clamp(((p_me[:life] || 20) - (p_opp[:life] || 20)) / 20.0, -2.0, 2.0),
      clamp(((p_me[:hand_size] || 0) - (p_opp[:hand_size] || 0)) / 7.0, -2.0, 2.0),
      clamp((my_pow - opp_pow) / 10.0, -2.0, 2.0),
      clamp(
        ((sup_me[:untapped_sources] || 0) - (sup_opp[:untapped_sources] || 0)) / 8.0,
        -2.0,
        2.0
      ),
      clamp(stack_n / 4.0, 0.0, 2.5),
      clamp(atk_n / 6.0, 0.0, 2.5),
      clamp(num_or_zero(prompt[:min] || prompt[:min_targets]) / 4.0, 0.0, 2.0),
      clamp(num_or_zero(prompt[:max] || prompt[:max_targets] || prompt[:count]) / 4.0, 0.0, 2.0),
      bool_f(prompt[:optional?] == true),
      bool_f(prompt[:has_x?] == true)
    ]

    ev_vec = encode_events(s[:events] || [], me, opp)
    kind_oh ++ phase_oh ++ step_oh ++ scalars ++ ev_vec
  end

  defp encode_events(events, me, opp) do
    init = List.duplicate(0.0, 10)

    Enum.reduce(events, init, fn e, acc ->
      bucket =
        case e[:type] do
          t when t in [:cast_spell, :play_land] -> 0
          t when t in [:declare_attackers, :declare_blockers] -> 1
          t when t in [:deal_damage, :life_change] -> 2
          t when t in [:destroy_permanent, :move_zone, :create_token, :control_changed] -> 3
          t when t in [:draw_card, :counter_stack_object, :discard_card] -> 4
          _ -> nil
        end

      if bucket != nil do
        actor =
          e[:actor_player_id] || e[:player_id] || e[:controller_id] || e[:active_player_id] ||
            e[:target_player_id] ||
            if(e[:type] == :control_changed, do: e[:to], else: nil)

        cond do
          actor == me ->
            List.update_at(acc, bucket, &min(&1 + 0.25, 2.0))

          actor == opp ->
            List.update_at(acc, bucket + 5, &min(&1 + 0.25, 2.0))

          true ->
            # Actorless public events (e.g. destroy_permanent / counter_stack_object / creature damage)
            # are split symmetrically instead of being misattributed to the opponent.
            acc
            |> List.update_at(bucket, &min(&1 + 0.125, 2.0))
            |> List.update_at(bucket + 5, &min(&1 + 0.125, 2.0))
        end
      else
        acc
      end
    end)
  end

  # --- Action Encoding (exact length = @act_dim = 68) ---

  defp encode_actions(req, raw_actions, s, slot_map, _n_bucket, a_bucket) do
    encoded =
      raw_actions
      |> Enum.take(a_bucket)
      |> Enum.map(fn a ->
        {verb, src_oid, dst_ref} = Roles.resolve(req, a)
        vec = action_vec(req, a, verb, s)

        {src_slot, src_ok} =
          lookup_slot(slot_map, if(is_integer(src_oid), do: {:object, src_oid}, else: nil))

        {dst_slot, dst_ok} = lookup_slot(slot_map, dst_ref)
        {vec, src_slot, src_ok, dst_slot, dst_ok}
      end)

    real_a = length(encoded)
    pad_a = max(0, a_bucket - real_a)
    zero_act = List.duplicate(0.0, @act_dim)

    %{
      act_x: Enum.map(encoded, &elem(&1, 0)) ++ List.duplicate(zero_act, pad_a),
      act_mask: List.duplicate(1.0, real_a) ++ List.duplicate(0.0, pad_a),
      src_idx: Enum.map(encoded, &elem(&1, 1)) ++ List.duplicate(0, pad_a),
      src_valid: Enum.map(encoded, &elem(&1, 2)) ++ List.duplicate(0.0, pad_a),
      dst_idx: Enum.map(encoded, &elem(&1, 3)) ++ List.duplicate(0, pad_a),
      dst_valid: Enum.map(encoded, &elem(&1, 4)) ++ List.duplicate(0.0, pad_a)
    }
  end

  defp lookup_slot(slot_map, ref) when not is_nil(ref) do
    case Map.get(slot_map, ref) do
      slot when is_integer(slot) -> {slot, 1.0}
      _ -> {0, 0.0}
    end
  end

  defp lookup_slot(_slot_map, _), do: {0, 0.0}

  defp action_vec(req, a, verb, s) do
    v_idx = Map.get(@verb_index, verb, 25)
    verb_oh = for i <- 0..25, do: if(i == v_idx, do: 1.0, else: 0.0)

    is_passive? = verb in [:pass_priority, :hold, :done, false]
    face_alt? = match?({:cast_spell, _, %{face: f}} when f != 1, a)
    x_val = if req.kind == :choose_x and is_integer(a), do: clamp(a / 6.0, 0.0, 3.0), else: 0.0
    x_zero = bool_f(req.kind == :choose_x and a == 0)

    mode_id =
      case {req.kind, a} do
        {:choose_modes, [m]} when is_integer(m) -> m
        {:choose_modes, m} when is_integer(m) -> m
        _ -> nil
      end

    mode_f = if is_integer(mode_id), do: clamp(mode_id / 4.0, 0.0, 2.0), else: 0.0

    choice_f =
      if req.kind in [:choose_additional_cost, :choose_cast_plan, :choose_option] and
           is_integer(a),
         do: clamp((a + 1) / 4.0, 0.0, 2.0),
         else: 0.0

    mods = [bool_f(is_passive?), bool_f(face_alt?), x_val, x_zero, mode_f, choice_f]
    prompt_choice_vec = encode_prompt_choice(req, a)
    ir_vec = action_ir_vec(req, a, mode_id, s)

    verb_oh ++ mods ++ prompt_choice_vec ++ ir_vec
  end

  # 8 features: 5 color indicators (W/U/B/R/G) + pile face_up/face_down + normalized option idx
  defp encode_prompt_choice(req, a) do
    color_atom =
      case a do
        c when c in [:white, :W] -> :white
        c when c in [:blue, :U] -> :blue
        c when c in [:black, :B] -> :black
        c when c in [:red, :R] -> :red
        c when c in [:green, :G] -> :green
        {:mana, c} -> Map.get(%{W: :white, U: :blue, B: :black, R: :red, G: :green}, c)
        _ -> nil
      end

    color_bits =
      if req.kind in [:choose_color, :choose_mana, :choose_hybrid] do
        Enum.map(@colors, &bool_f(color_atom == &1))
      else
        [0.0, 0.0, 0.0, 0.0, 0.0]
      end

    pile_up = bool_f(req.kind == :choose_pile and a == :face_up)
    pile_down = bool_f(req.kind == :choose_pile and a == :face_down)

    opt_idx_f =
      if req.kind in [:choose_hybrid, :choose_option, :choose_additional_cost, :choose_cast_plan] do
        idx = Enum.find_index(req.actions || [], &(&1 == a)) || 0
        clamp((idx + 1) / max(1, length(req.actions || [])), 0.0, 1.0)
      else
        0.0
      end

    color_bits ++ [pile_up, pile_down, opt_idx_f]
  end

  defp action_ir_vec(_req, {:activate_ability, oid, ab_id}, _mode_id, s) do
    node = s.nodes[oid] || %{}
    ab = Enum.find(node[:printed] || [], &(&1[:id] == ab_id))
    encode_ability_ir(ab)
  end

  defp action_ir_vec(%{kind: :choose_modes, source: src}, _a, mode_id, s)
       when is_integer(mode_id) do
    node = s.nodes[src] || %{}

    mode_spec =
      Enum.find_value(node[:printed] || [], fn ab ->
        Enum.find(List.wrap(ab[:modes]), &(&1[:id] == mode_id))
      end)

    encode_ability_ir(mode_spec)
  end

  defp action_ir_vec(_, _, _, _), do: List.duplicate(0.0, 28)

  defp encode_ability_ir(nil), do: List.duplicate(0.0, 28)

  defp encode_ability_ir(ab) do
    ir = IR.extract_ability(ab)
    mv = if map_size(ir.mana_cost) > 0, do: Preme.ManaCost.mana_value(ir.mana_cost), else: 0

    eff_bits = Enum.map(@action_ir_effects, &bool_f(MapSet.member?(ir.effects, &1)))

    cost_bits = [
      bool_f(MapSet.member?(ir.costs, :tap)),
      bool_f(MapSet.member?(ir.costs, :sacrifice)),
      bool_f(MapSet.member?(ir.costs, :discard)),
      bool_f(MapSet.member?(ir.costs, :pay_life)),
      bool_f(MapSet.member?(ir.costs, :exile_gy)),
      bool_f(MapSet.member?(ir.costs, :loyalty_plus)),
      bool_f(MapSet.member?(ir.costs, :loyalty_minus)),
      clamp(mv / 6.0, 0.0, 2.5)
    ]

    mana_bits = [
      bool_f(MapSet.size(ir.mana_colors) > 0),
      bool_f(MapSet.member?(ir.mana_colors, :any))
    ]

    eff_bits ++ cost_bits ++ mana_bits
  end

  # --- Binary Packing & Helpers ---

  defp zero_policy_item(n, a) do
    Map.merge(zero_value_item(n), %{
      act_x: List.duplicate(List.duplicate(0.0, @act_dim), a),
      act_mask: List.duplicate(0.0, a),
      src_idx: List.duplicate(0, a),
      src_valid: List.duplicate(0.0, a),
      dst_idx: List.duplicate(0, a),
      dst_valid: List.duplicate(0.0, a)
    })
  end

  defp zero_value_item(n) do
    %{
      global_x: List.duplicate(0.0, @global_dim),
      node_x: List.duplicate(List.duplicate(0.0, @node_dim), n),
      node_mask: List.duplicate(0.0, n),
      active_mask: List.duplicate(0.0, n),
      hand_mask: List.duplicate(0.0, n),
      gy_mask: List.duplicate(0.0, n),
      edge_u16: List.duplicate(List.duplicate(0, n), n)
    }
  end

  defp pack_f32(nested, shape) do
    bin =
      nested
      |> List.flatten()
      |> Enum.map(&<<&1::float-32-native>>)
      |> IO.iodata_to_binary()

    Nx.from_binary(bin, :f32, backend: Nx.BinaryBackend) |> Nx.reshape(shape)
  end

  defp pack_s32(nested, shape) do
    bin =
      nested
      |> List.flatten()
      |> Enum.map(&<<&1::signed-32-native>>)
      |> IO.iodata_to_binary()

    Nx.from_binary(bin, :s32, backend: Nx.BinaryBackend) |> Nx.reshape(shape)
  end

  defp pack_u16(nested, shape) do
    bin =
      nested
      |> List.flatten()
      |> Enum.map(&<<&1::unsigned-16-native>>)
      |> IO.iodata_to_binary()

    Nx.from_binary(bin, :u16, backend: Nx.BinaryBackend) |> Nx.reshape(shape)
  end

  defp one_hot_with_other(val, list) do
    hits = Enum.map(list, &bool_f(val == &1))
    other = if Enum.any?(hits, &(&1 > 0.5)), do: 0.0, else: 1.0
    hits ++ [other]
  end

  defp bool_f(true), do: 1.0
  defp bool_f(_), do: 0.0

  defp num_or_zero(x) when is_number(x), do: x
  defp num_or_zero(_), do: 0

  defp clamp(v, lo, hi), do: v |> max(lo) |> min(hi)
end

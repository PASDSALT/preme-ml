defmodule PremeMl.NativeState do
  @moduledoc """
  Engine-native observation for the local decision callback.

  Object IDs are join keys only. Cards come from the viewer projection,
  never the determinized world. A caller may additionally supply public
  deltas from NativeTransition. No opponent hand or library is inspected.
  The graph retains the hand, board, graveyards, stack and exile.
  The rows/2 function pools the graph for a
  fixed-size ranker. Unsupported decisions should use the original policy.
  """
  alias PremeMl.NativeTransition
  @colors [:W, :U, :B, :R, :G]
  @kinds [:priority, :targets, :attackers, :blockers, :mulligan_bottom, :mulligan]
  def supported?(%{kind: :mulligan}), do: true
  def supported?(%{kind: k, items: xs}) when k in @kinds and is_list(xs), do: true
  def supported?(_), do: false

  @doc """
  Recover probabilities by option key from `choice_probabilities` using the
  original indexed engine items. Handles duplicate display labels and decisions
  with more than 8 options. Refuses partial, malformed, negative, or zero-sum maps.
  """
  def choice_probabilities(items, probs) when is_list(items) and is_map(probs) do
    keys = Enum.map(items, &elem(&1, 0))

    if length(items) > 1 and
         length(Enum.uniq(keys)) == length(items) and
         map_size(probs) == length(items) and
         Enum.all?(keys, fn k ->
           p = Map.get(probs, k)
           is_number(p) and p >= 0 and p <= 1
         end) and
         Enum.sum(Map.values(probs)) > 0 do
      {:ok, Map.take(probs, keys)}
    else
      :ambiguous
    end
  end

  def choice_probabilities(_, _), do: :ambiguous

  @doc """
  Legacy display-label recovery kept only for backwards compatibility in tests.
  Do not use for training labels; use `choice_probabilities/2` instead.
  """
  def labels(items, options) do
    labels = Map.new(options, &{&1.label, &1.prob})
    keys = Enum.map(items, &elem(&1, 0))
    descriptions = Enum.map(items, &elem(&1, 3))

    if length(items) > 1 and length(items) == length(options) and
         length(Enum.uniq(keys)) == length(items) and
         length(Enum.uniq(descriptions)) == length(items) and
         Enum.sort(descriptions) == Enum.sort(Map.keys(labels)) and
         Enum.all?(Map.values(labels), &(is_number(&1) and &1 >= 0 and &1 <= 1)) and
         Enum.sum(Map.values(labels)) > 0 do
      {:ok, Map.new(items, fn {key, _, _, label} -> {key, labels[label]} end)}
    else
      :ambiguous
    end
  end

  def graph(%{proj: p, ctx: ctx} = req) do
    me = p.viewer_id
    other = Enum.find(p.turn_order, &(&1 != me))
    hand = p.players[me].hand

    zones = [
      hand: hand,
      battlefield: p.battlefield,
      stack: p.stack,
      graveyard: p.players[me].graveyard ++ p.players[other].graveyard,
      exile: Map.get(p, :exile, []) || []
    ]

    nodes =
      for {zone, cards} <- zones, c <- cards, is_map(c), is_integer(c[:object_id]), into: %{} do
        # Explicit allowlist. Even a broadcast test fixture cannot supply hidden text.
        attrs =
          Map.take(c, [
            :owner_id,
            :controller_id,
            :tapped?,
            :summoning_sick?,
            :damage_marked,
            :attached_to,
            :face_down?,
            :counters
          ])

        visible =
          if c[:face_down?] do
            Map.merge(attrs, %{
              name: "",
              power: 2,
              toughness: 2,
              types: [:creature],
              abilities: [],
              keywords: []
            })
          else
            Map.merge(
              attrs,
              Map.take(c, [
                :name,
                :types,
                :mana_cost,
                :mana_value,
                :power,
                :toughness,
                :abilities,
                :keywords,
                :loyalty
              ])
            )
          end

        {c.object_id, Map.put(visible, :zone, zone)}
      end

    attached =
      for {id, %{attached_to: target}} <- nodes,
          is_integer(target),
          do: {id, :attached_to, target}

    targeting =
      for c <- p.stack,
          not (c[:face_down?] || false),
          t <- List.wrap(get_in(c, [:stack_info, :targets])),
          do: {c.object_id, :targets, ref(t)}

    attacks =
      for a <- get_in(p, [:combat, :attackers]) || [],
          is_map(a),
          do: {a.attacker_id, :attacks, ref(a[:target])}

    blocks =
      for a <- get_in(p, [:combat, :attackers]) || [],
          is_map(a),
          b <- a[:blocked_by] || [],
          do: {b, :blocks, a.attacker_id}

    choices = Map.new(req.items || [], fn {key, v, _, _} -> {key, action(req.kind, v)} end)
    seen = for {_, c} <- nodes, c.owner_id == other and c.name != "", do: c.name
    known = Map.get(ctx, :known_opp_hand, [])
    unseen = counts(ctx[:opponent_deck_cards] || [], seen ++ known)
    library = counts(ctx[:deck_cards] || [], for({_, c} <- nodes, c.owner_id == me, do: c.name))

    recent =
      case String.split(req.observation || "", "RECENT PLAYS:\n", parts: 2) do
        [_, events] -> events
        _ -> ""
      end

    %{
      nodes: nodes,
      edges: attached ++ targeting ++ attacks ++ blocks,
      actions: choices,
      me: me,
      opponent: other,
      players:
        Map.new(p.players, fn {id, pl} ->
          {id, %{life: pl.life, hand_size: hand_size(pl.hand)}}
        end),
      active: p.active_player_id,
      turn: p.turn_number,
      phase: p.phase,
      step: p.step,
      known: known,
      unseen: unseen,
      library: library,
      recent: recent
    }
  end

  defp hand_size(%{count: n}), do: n
  defp hand_size(list) when is_list(list), do: length(list)
  defp hand_size(_), do: 0

  defp counts(cards, seen) do
    counts = Enum.frequencies(seen)
    Map.new(cards, fn c -> {c.card, max(0, c.count - Map.get(counts, c.card, 0))} end)
  end

  defp ref({:object, id}), do: id
  defp ref({:player, id}), do: id
  defp ref(%{object_id: id}), do: id
  defp ref(%{player_id: id}), do: id
  defp ref(id) when is_integer(id) or is_binary(id), do: id
  defp ref(_), do: nil

  def action(:priority, :pass_priority), do: {:pass, [], [], nil}
  def action(:priority, {type, id}), do: {type, [id], [], nil}
  def action(:priority, {type, id, opts}), do: {type, [id], [], opts}
  def action(:targets, t), do: {:target, [], [ref(t)], nil}
  def action(:mulligan_bottom, id), do: {:bottom, [id], [], nil}

  def action(:attackers, map) when is_map(map),
    do: {:attack, Map.keys(map), Enum.map(Map.values(map), &ref/1), map}

  def action(:blockers, map) when is_map(map),
    do: {:block, Map.keys(map), List.flatten(Map.values(map)), map}

  def action(_, _), do: {:other, [], [], nil}

  defp bit(true), do: 1
  defp bit(_), do: 0
  defp type?(c, k), do: k in (c[:types] || [])

  defp cost(c, k) do
    v = Map.get(c[:mana_cost] || %{}, k, 0)
    if is_integer(v), do: v, else: 0
  end

  defp power(c), do: if(is_integer(c[:power]), do: c.power, else: 0)
  defp text(c), do: Enum.map_join(c[:abilities] || [], " ", &(&1[:text] || ""))
  defp sum(xs, f), do: Enum.sum(Enum.map(xs, f))

  defp cards(g, ids),
    do: Enum.flat_map(ids, fn id -> if g.nodes[id], do: [g.nodes[id]], else: [] end)

  defp profile(cs) do
    [
      length(cs),
      sum(cs, &power/1),
      sum(cs, &(&1[:toughness] || 0)),
      sum(cs, &(&1[:mana_value] || 0)),
      sum(cs, &bit(&1[:tapped?])),
      sum(cs, &(&1[:damage_marked] || 0)),
      sum(cs, &(&1[:loyalty] || 0))
    ] ++
      for(
        t <- [:land, :creature, :artifact, :instant, :sorcery, :enchantment, :planeswalker],
        do: Enum.count(cs, &type?(&1, t))
      ) ++
      for(
        k <- [:flying, :haste, :trample, :lifelink, :first_strike, :deathtouch, :vigilance],
        do: Enum.count(cs, &(k in (&1[:keywords] || [])))
      ) ++
      for k <- @colors, do: sum(cs, &cost(&1, k))
  end

  # Fixed feature hashing shares a vocabulary across hand and open-list counts.
  defp sketch(counts) do
    map =
      Enum.reduce(counts, %{}, fn {name, n}, acc ->
        Map.update(acc, :erlang.phash2(name, 32), n, &(&1 + n))
      end)

    for i <- 0..31, do: Map.get(map, i, 0)
  end

  defp context(g) do
    hand = for {_, c} <- g.nodes, c.zone == :hand, do: c

    lands =
      for {_, c} <- g.nodes,
          c.controller_id == g.me,
          type?(c, :land),
          c.zone in [:hand, :battlefield],
          do: c

    sources =
      for c <- lands,
          do: Enum.map_join(Enum.filter(c.abilities, &(&1.kind == :mana)), " ", & &1.text)

    supply =
      for k <- @colors, do: Enum.count(sources, &String.contains?(&1, ["{#{k}}", "any color"]))

    cheap = for c <- hand, not type?(c, :land), (c[:mana_value] || 0) <= 2, do: c

    ready =
      Enum.count(cheap, fn c ->
        Enum.zip(@colors, supply) |> Enum.all?(fn {k, n} -> cost(c, k) <= n end)
      end)

    [bit(g.active == g.me), length(cheap), ready, length(g.known), length(g.edges)] ++
      supply ++
      profile(hand) ++
      sketch(Enum.frequencies(Enum.map(hand, & &1.name))) ++
      sketch(g.unseen) ++
      sketch(g.library) ++
      sketch(Enum.frequencies(g.known)) ++
      for(
        s <- ["cast", "attack", "destroy", "draw", "counter", "discard"],
        do: length(:binary.matches(String.downcase(g.recent), s))
      ) ++
      for s <- [
            :upkeep,
            :draw,
            :begin_combat,
            :declare_attackers,
            :declare_blockers,
            :combat_damage,
            :end_step
          ],
          do: bit(g.step == s)
  end

  defp local(g, {op, src, tgt, opts}) do
    source = cards(g, src)
    targets = cards(g, tgt)

    ability =
      if op == :activate_ability do
        Enum.map_join(source, " ", fn c ->
          Enum.find_value(c.abilities, "", fn a -> if a.id == opts, do: a.text end)
        end)
      else
        Enum.map_join(source, " ", &text/1)
      end
      |> String.downcase()

    for(
      t <- [:pass, :cast_spell, :play_land, :activate_ability, :target, :attack, :block, :bottom],
      do: bit(t == op)
    ) ++
      [
        bit(g.me in tgt),
        bit(g.opponent in tgt),
        bit(is_map(opts) and Map.get(opts, :using, :normal) != :normal),
        Enum.count(source, &(&1.zone == :hand)),
        Enum.count(targets, &(&1.controller_id == g.me))
      ] ++
      for(
        role <- [:targets, :attached_to, :attacks, :blocks],
        ids <- [src, tgt],
        do: Enum.count(g.edges, fn {a, r, b} -> r == role and (a in ids or b in ids) end)
      ) ++
      profile(source) ++
      profile(targets) ++
      for word <- [
            "draw",
            "damage",
            "counter",
            "destroy",
            "sacrifice",
            "return",
            "create",
            "exile",
            "life",
            "discard",
            "until end",
            "enters tapped"
          ],
          do: bit(String.contains?(ability, word))
  end

  def rows(req, previews \\ %{}) do
    g = graph(req)
    ctx = context(g)

    if req.kind == :mulligan do
      %{"keep" => ctx}
    else
      Map.new(g.actions, fn {id, action} ->
        {id, ctx ++ local(g, action) ++ Map.get(previews, id, NativeTransition.missing())}
      end)
    end
  end
end

defmodule PremeMl.Native.IR do
  @moduledoc """
  Card-name-free, prose-free mechanical feature extractor over PREME's
  compiled IR abilities, live projected keywords, and basic land subtypes.
  Shared by CPU sparse encoders (`Native.Graph`) and GPU dense tensorizers.
  """

  @max_depth 8

  @basic_land_mana %{
    "Plains" => :W,
    "Island" => :U,
    "Swamp" => :B,
    "Mountain" => :R,
    "Forest" => :G
  }

  @color_words %{
    "white" => :white,
    "blue" => :blue,
    "black" => :black,
    "red" => :red,
    "green" => :green
  }

  @mana_color_atoms %{
    white: :W,
    blue: :U,
    black: :B,
    red: :R,
    green: :G,
    W: :W,
    U: :U,
    B: :B,
    R: :R,
    G: :G,
    C: :C
  }

  @landwalk_keywords [
    :plainswalk,
    :islandwalk,
    :swampwalk,
    :mountainwalk,
    :forestwalk,
    :artifact_landwalk,
    :nonbasic_landwalk,
    :legendary_landwalk,
    :snow_forestwalk,
    :snow_swampwalk
  ]

  def basic_land_mana, do: @basic_land_mana
  def landwalk_keywords, do: @landwalk_keywords

  @doc """
  Normalizes live projected keywords (which may include string-parameterized
  tuples like `{:protection, "red and from white"}`, `{:ward, "{2}"}`,
  `{:hexproof_from, "blue"}`) and raw IR keyword entries into canonical tags.
  """
  def parse_keywords(keywords) when is_list(keywords) do
    keywords
    |> Enum.flat_map(&parse_keyword/1)
    |> Enum.uniq()
  end

  def parse_keywords(_), do: []

  @doc """
  Parses PREME's structured `keyword_spec` entries (`%{kind: :protection, predicate: ...}`,
  `%{kind: :ward, costs: ...}`) emitted by `Preme.Projection.Facts` into canonical
  keyword tags without relying on display-string regexes.
  """
  def parse_keyword_spec(specs) when is_list(specs) do
    specs
    |> Enum.flat_map(fn
      %{kind: :protection, predicate: pred} -> parse_spec_predicate(pred)
      %{kind: :ward} -> [:ward]
      _ -> []
    end)
    |> Enum.uniq()
  end

  def parse_keyword_spec(_), do: []

  defp parse_spec_predicate(:everything), do: [:protection, {:protection, :everything}]
  defp parse_spec_predicate(:multicolored), do: [:protection, {:protection, :multicolored}]
  defp parse_spec_predicate(:monocolored), do: [:protection, {:protection, :monocolored}]
  defp parse_spec_predicate(:colorless), do: [:protection, {:protection, :colorless}]
  defp parse_spec_predicate(:colored), do: [:protection, {:protection, :colored}]

  defp parse_spec_predicate(%{op: :color, args: [c]}) when is_atom(c),
    do: [:protection, {:protection, c}]

  defp parse_spec_predicate(%{op: :type, args: [t]}) when is_atom(t),
    do: [:protection, {:protection, t}]

  defp parse_spec_predicate(%{op: op, args: [xs]}) when op in [:or, :and] and is_list(xs) do
    [:protection | Enum.flat_map(xs, &parse_spec_predicate/1)] |> Enum.uniq()
  end

  defp parse_spec_predicate(%{op: op, args: xs}) when op in [:or, :and] and is_list(xs) do
    [:protection | Enum.flat_map(xs, &parse_spec_predicate/1)] |> Enum.uniq()
  end

  defp parse_spec_predicate(_), do: [:protection]

  defp parse_keyword(kw) when is_atom(kw), do: [kw]

  defp parse_keyword({:protection, :everything}), do: [:protection, {:protection, :everything}]

  defp parse_keyword({:protection, spec}) when is_binary(spec) do
    qualities =
      spec
      |> String.downcase()
      |> String.split(~r/\s+and\s+from\s+|\s*,\s*from\s+|\s*,\s*/, trim: true)
      |> Enum.map(&String.trim/1)
      |> Enum.map(&normalize_protection_str/1)
      |> Enum.reject(&is_nil/1)

    [:protection | Enum.map(qualities, &{:protection, &1})]
  end

  defp parse_keyword({:protection, pred}), do: parse_ir_protection(pred)
  defp parse_keyword({:protection, pred, {:exempt, _}}), do: parse_ir_protection(pred)

  defp parse_keyword({:ward, _}), do: [:ward]

  defp parse_keyword({:hexproof_from, spec}) when is_binary(spec),
    do: [:hexproof_from, {:hexproof_from, normalize_protection_str(String.downcase(spec))}]

  defp parse_keyword({:hexproof_from, pred}), do: [:hexproof_from | parse_ir_protection(pred)]

  defp parse_keyword({tag, _}) when is_atom(tag), do: [tag]
  defp parse_keyword(_), do: []

  defp parse_ir_protection(:everything), do: [:protection, {:protection, :everything}]
  defp parse_ir_protection({:color, c}) when is_atom(c), do: [:protection, {:protection, c}]
  defp parse_ir_protection({:type, t}) when is_atom(t), do: [:protection, {:protection, t}]
  defp parse_ir_protection(:multicolored), do: [:protection, {:protection, :multicolored}]
  defp parse_ir_protection(:monocolored), do: [:protection, {:protection, :monocolored}]
  defp parse_ir_protection(:colorless), do: [:protection, {:protection, :colorless}]
  defp parse_ir_protection(:colored), do: [:protection, {:protection, :colored}]

  defp parse_ir_protection({:or, xs}) when is_list(xs) do
    [:protection | Enum.flat_map(xs, &parse_ir_protection/1)] |> Enum.uniq()
  end

  defp parse_ir_protection({:and, xs}) when is_list(xs) do
    [:protection | Enum.flat_map(xs, &parse_ir_protection/1)] |> Enum.uniq()
  end

  defp parse_ir_protection(_), do: [:protection]

  defp normalize_protection_str("white"), do: :white
  defp normalize_protection_str("blue"), do: :blue
  defp normalize_protection_str("black"), do: :black
  defp normalize_protection_str("red"), do: :red
  defp normalize_protection_str("green"), do: :green
  defp normalize_protection_str("everything"), do: :everything
  defp normalize_protection_str("all colors"), do: :colored
  defp normalize_protection_str("colored"), do: :colored
  defp normalize_protection_str("colorless"), do: :colorless
  defp normalize_protection_str("multicolored"), do: :multicolored
  defp normalize_protection_str("monocolored"), do: :monocolored
  defp normalize_protection_str("artifacts"), do: :artifact
  defp normalize_protection_str("artifact"), do: :artifact
  defp normalize_protection_str("creatures"), do: :creature
  defp normalize_protection_str("creature"), do: :creature
  defp normalize_protection_str("enchantments"), do: :enchantment
  defp normalize_protection_str("instants"), do: :instant
  defp normalize_protection_str("sorceries"), do: :sorcery
  defp normalize_protection_str("planeswalkers"), do: :planeswalker
  defp normalize_protection_str("lands"), do: :land
  defp normalize_protection_str("artifact creatures"), do: :artifact_creature
  defp normalize_protection_str("legendary creatures"), do: :legendary_creature
  defp normalize_protection_str("all"), do: :everything
  defp normalize_protection_str(_), do: :other

  @doc """
  Checks whether an attacker with live projected `attacker_keywords` has
  protection from `blocker` (a projected node map with `:colors`, `:types`,
  `:supertypes`, `:subtypes`, `:token?`).
  """
  def protected_from_blocker?(attacker_keywords, blocker) when is_list(attacker_keywords) do
    colors = blocker[:colors] || []
    types = blocker[:types] || []
    supertypes = blocker[:supertypes] || []
    subtypes = Enum.map(blocker[:subtypes] || [], &String.downcase(to_string(&1)))
    token? = blocker[:token?] == true

    Enum.any?(attacker_keywords, fn
      {:protection, :everything} ->
        true

      {:protection, spec} when is_binary(spec) ->
        spec
        |> String.downcase()
        |> String.split(~r/\s+and\s+from\s+|\s*,\s*from\s+|\s*,\s*/, trim: true)
        |> Enum.any?(fn part ->
          match_protection_quality?(
            String.trim(part),
            colors,
            types,
            supertypes,
            subtypes,
            token?
          )
        end)

      {:protection, pred} ->
        match_ir_protection_pred?(pred, colors, types, supertypes, subtypes, token?)

      {:protection, pred, {:exempt, _}} ->
        match_ir_protection_pred?(pred, colors, types, supertypes, subtypes, token?)

      _ ->
        false
    end)
  end

  def protected_from_blocker?(_, _), do: false

  defp match_protection_quality?("everything", _, _, _, _, _), do: true
  defp match_protection_quality?("all", _, _, _, _, _), do: true
  defp match_protection_quality?("all colors", colors, _, _, _, _), do: colors != []
  defp match_protection_quality?("colored", colors, _, _, _, _), do: colors != []
  defp match_protection_quality?("colorless", colors, _, _, _, _), do: colors == []
  defp match_protection_quality?("multicolored", colors, _, _, _, _), do: length(colors) >= 2
  defp match_protection_quality?("monocolored", colors, _, _, _, _), do: length(colors) == 1
  defp match_protection_quality?("artifacts", _, types, _, _, _), do: :artifact in types
  defp match_protection_quality?("artifact", _, types, _, _, _), do: :artifact in types
  defp match_protection_quality?("creatures", _, types, _, _, _), do: :creature in types
  defp match_protection_quality?("creature", _, types, _, _, _), do: :creature in types
  defp match_protection_quality?("enchantments", _, types, _, _, _), do: :enchantment in types
  defp match_protection_quality?("lands", _, types, _, _, _), do: :land in types
  defp match_protection_quality?("tokens", _, _, _, _, token?), do: token?
  defp match_protection_quality?("token", _, _, _, _, token?), do: token?
  defp match_protection_quality?("snow", _, _, supertypes, _, _), do: :snow in supertypes

  defp match_protection_quality?("snow permanents", _, _, supertypes, _, _),
    do: :snow in supertypes

  defp match_protection_quality?("artifact creatures", _, types, _, _, _),
    do: :artifact in types and :creature in types

  defp match_protection_quality?("legendary creatures", _, types, supertypes, _, _),
    do: :legendary in supertypes and :creature in types

  defp match_protection_quality?(str, colors, _, _, subtypes, _) do
    case Map.get(@color_words, str) do
      nil -> match_subtype_word?(str, subtypes)
      c -> c in colors
    end
  end

  defp match_subtype_word?(_str, []), do: false

  defp match_subtype_word?(str, subtypes) do
    singular =
      cond do
        str == "elves" -> "elf"
        str == "wolves" -> "wolf"
        str == "dwarves" -> "dwarf"
        String.ends_with?(str, "ies") -> String.slice(str, 0..-4//1) <> "y"
        String.ends_with?(str, "es") -> String.slice(str, 0..-3//1)
        String.ends_with?(str, "s") -> String.slice(str, 0..-2//1)
        true -> str
      end

    str in subtypes or singular in subtypes
  end

  defp match_ir_protection_pred?(:everything, _, _, _, _, _), do: true
  defp match_ir_protection_pred?({:color, c}, colors, _, _, _, _), do: c in colors
  defp match_ir_protection_pred?({:type, t}, _, types, _, _, _), do: t in types
  defp match_ir_protection_pred?({:supertype, s}, _, _, supertypes, _, _), do: s in supertypes

  defp match_ir_protection_pred?({:subtype, sub}, _, _, _, subtypes, _),
    do: String.downcase(to_string(sub)) in subtypes

  defp match_ir_protection_pred?(:token, _, _, _, _, token?), do: token?
  defp match_ir_protection_pred?(:snow, _, _, supertypes, _, _), do: :snow in supertypes
  defp match_ir_protection_pred?(:multicolored, colors, _, _, _, _), do: length(colors) >= 2
  defp match_ir_protection_pred?(:monocolored, colors, _, _, _, _), do: length(colors) == 1
  defp match_ir_protection_pred?(:colorless, colors, _, _, _, _), do: colors == []
  defp match_ir_protection_pred?(:colored, colors, _, _, _, _), do: colors != []

  defp match_ir_protection_pred?({:not, inner}, c, t, s, sub, tok),
    do: not match_ir_protection_pred?(inner, c, t, s, sub, tok)

  defp match_ir_protection_pred?({:and, xs}, c, t, s, sub, tok) when is_list(xs),
    do: Enum.all?(xs, &match_ir_protection_pred?(&1, c, t, s, sub, tok))

  defp match_ir_protection_pred?({:or, xs}, c, t, s, sub, tok) when is_list(xs),
    do: Enum.any?(xs, &match_ir_protection_pred?(&1, c, t, s, sub, tok))

  defp match_ir_protection_pred?(_, _, _, _, _, _), do: false

  @doc """
  Checks whether a visible battlefield land node matches a landwalk keyword.
  Matches `Preme.Characteristics.matches_landwalk?/2` across all 10 keywords.
  """
  def land_matches_landwalk?(land_node, kw) do
    types = land_node[:types] || []
    subtypes = land_node[:subtypes] || []
    supertypes = land_node[:supertypes] || []

    :land in types and
      case kw do
        :plainswalk -> "Plains" in subtypes
        :islandwalk -> "Island" in subtypes
        :swampwalk -> "Swamp" in subtypes
        :mountainwalk -> "Mountain" in subtypes
        :forestwalk -> "Forest" in subtypes
        :artifact_landwalk -> :artifact in types
        :nonbasic_landwalk -> :basic not in supertypes
        :legendary_landwalk -> :legendary in supertypes
        :snow_forestwalk -> :snow in supertypes and "Forest" in subtypes
        :snow_swampwalk -> :snow in supertypes and "Swamp" in subtypes
        _ -> false
      end
  end

  @doc """
  Extracts a structured semantic summary for a single card node (printed IR,
  basic land subtypes, live keywords and live ability kinds).
  """
  def extract_card(card) when is_map(card) do
    basic_colors =
      for sub <- card[:subtypes] || [],
          c = Map.get(@basic_land_mana, sub),
          c != nil,
          into: MapSet.new(),
          do: c

    acc0 = %{
      mana_colors: basic_colors,
      repeatable_mana_colors: basic_colors,
      ability_kinds: MapSet.new(),
      trigger_events: MapSet.new(),
      costs: MapSet.new(),
      effects: MapSet.new(),
      keywords:
        MapSet.new(
          parse_keywords(card[:keywords] || []) ++ parse_keyword_spec(card[:keyword_spec] || [])
        )
    }

    acc =
      Enum.reduce(card[:printed] || [], acc0, fn ab, a ->
        merge_ability(a, ab, 0)
      end)

    # Prefer PREME Projection.Facts live `repeatable_mana_colors` when present
    # (captures Blood Moon / Urborg / layer-6 granted & lost mana abilities).
    acc =
      case card[:repeatable_mana_colors] do
        live_colors when is_list(live_colors) ->
          live_set = MapSet.new(live_colors)

          %{
            acc
            | repeatable_mana_colors: live_set,
              mana_colors:
                if(card[:zone] == :battlefield and MapSet.size(live_set) > 0,
                  do: live_set,
                  else: MapSet.union(acc.mana_colors, live_set)
                ),
              effects:
                if(MapSet.size(live_set) > 0,
                  do: MapSet.put(acc.effects, :ramp_mana),
                  else: acc.effects
                )
          }

        _ ->
          # Fallback when synthetic card maps lack `repeatable_mana_colors`:
          # if live abilities include a granted :mana ability not reflected in printed IR,
          # mark :any mana color so granted mana abilities show up.
          has_live_mana? = Enum.any?(card[:abilities] || [], &(&1[:kind] == :mana))

          if has_live_mana? and MapSet.size(acc.repeatable_mana_colors) == 0 do
            %{
              acc
              | mana_colors: MapSet.put(acc.mana_colors, :any),
                repeatable_mana_colors: MapSet.put(acc.repeatable_mana_colors, :any)
            }
          else
            acc
          end
      end

    # Basic lands also function as mana sources even when printed abilities are empty
    if MapSet.size(basic_colors) > 0 do
      %{acc | effects: MapSet.put(acc.effects, :ramp_mana)}
    else
      acc
    end
  end

  @doc """
  Extracts a structured semantic summary for a single printed ability or mode map.
  Used for action-specific features (`{:activate_ability, oid, ab_id}` and `:choose_modes`).
  """
  def extract_ability(ab) when is_map(ab) do
    acc0 = %{
      mana_colors: MapSet.new(),
      repeatable_mana_colors: MapSet.new(),
      ability_kinds: MapSet.new(),
      trigger_events: MapSet.new(),
      costs: MapSet.new(),
      effects: MapSet.new(),
      keywords: MapSet.new(),
      mana_cost: %{}
    }

    acc = merge_ability(acc0, ab, 0)

    mana_cost =
      Enum.reduce(List.wrap(ab[:cost]), %{}, fn
        {:mana, m}, mc when is_map(m) -> Map.merge(mc, m, fn _, v1, v2 -> v1 + v2 end)
        _, mc -> mc
      end)

    %{acc | mana_cost: mana_cost}
  end

  def extract_ability(_),
    do: %{
      mana_colors: MapSet.new(),
      repeatable_mana_colors: MapSet.new(),
      ability_kinds: MapSet.new(),
      trigger_events: MapSet.new(),
      costs: MapSet.new(),
      effects: MapSet.new(),
      keywords: MapSet.new(),
      mana_cost: %{}
    }

  @doc """
  Computes strictly public battlefield mana supply for `player_id` from `nodes`.
  Counts only untapped battlefield permanents controlled by `player_id` with
  repeatable mana production (basic land subtypes or activated/mana abilities
  without prohibitive mana/non-self-sacrifice costs), respecting summoning sickness
  on non-haste creatures.
  """
  def mana_supply(nodes, player_id) when is_map(nodes) do
    init = %{
      total_lands: 0,
      untapped_lands: 0,
      untapped_sources: 0,
      W: 0,
      U: 0,
      B: 0,
      R: 0,
      G: 0,
      C: 0,
      any: 0
    }

    Enum.reduce(nodes, init, fn {_id, c}, acc ->
      if c[:zone] == :battlefield and c[:controller_id] == player_id do
        is_land? = :land in (c[:types] || [])
        untapped? = not (c[:tapped?] == true)

        acc =
          if is_land? do
            acc
            |> Map.update!(:total_lands, &(&1 + 1))
            |> Map.update!(:untapped_lands, &(&1 + if(untapped?, do: 1, else: 0)))
          else
            acc
          end

        sick_blocker? =
          :creature in (c[:types] || []) and c[:summoning_sick?] == true and
            :haste not in (c[:keywords] || [])

        if untapped? and not sick_blocker? do
          colors = repeatable_mana_colors(c)

          if MapSet.size(colors) > 0 do
            acc = Map.update!(acc, :untapped_sources, &(&1 + 1))

            Enum.reduce(colors, acc, fn col, a ->
              if Map.has_key?(a, col), do: Map.update!(a, col, &(&1 + 1)), else: a
            end)
          else
            acc
          end
        else
          acc
        end
      else
        acc
      end
    end)
  end

  defp repeatable_mana_colors(%{repeatable_mana_colors: live}) when is_list(live) do
    MapSet.new(live)
  end

  defp repeatable_mana_colors(card) do
    basic_colors =
      for sub <- card[:subtypes] || [],
          c = Map.get(@basic_land_mana, sub),
          c != nil,
          into: MapSet.new(),
          do: c

    from_printed =
      Enum.reduce(card[:printed] || [], basic_colors, fn ab, acc ->
        if repeatable_mana_ability?(ab) do
          walk_mana_effect(ab[:effect], acc, 0)
        else
          acc
        end
      end)

    if MapSet.size(from_printed) == 0 and
         Enum.any?(card[:abilities] || [], &(&1[:kind] == :mana)) do
      MapSet.put(from_printed, :any)
    else
      from_printed
    end
  end

  defp repeatable_mana_ability?(%{kind: kind} = ab) when kind in [:activated, :mana] do
    costs = List.wrap(ab[:cost])
    # Exclude abilities that require spending mana or sacrificing OTHER permanents
    not Enum.any?(costs, fn
      {:mana, m} when is_map(m) -> map_size(m) > 0
      {:sacrifice, target} when target != :self -> true
      {:sacrifice_objects, _, _} -> true
      _ -> false
    end)
  end

  defp repeatable_mana_ability?(_), do: false

  defp walk_mana_effect(_, acc, d) when d >= @max_depth, do: acc

  defp walk_mana_effect({:seq, ops}, acc, d) when is_list(ops),
    do: Enum.reduce(ops, acc, &walk_mana_effect(&1, &2, d + 1))

  defp walk_mana_effect({:add_mana, spec, _, _}, acc, _d), do: add_mana_spec(spec, acc)
  defp walk_mana_effect({:add_mana, spec, _}, acc, _d), do: add_mana_spec(spec, acc)
  defp walk_mana_effect({:add_mana, spec}, acc, _d), do: add_mana_spec(spec, acc)

  defp walk_mana_effect({:add_mana_tracked, spec, _, _}, acc, _d), do: add_mana_spec(spec, acc)

  defp walk_mana_effect({:add_mana_choice, allowed, _, _}, acc, _d),
    do: add_mana_choice(allowed, acc)

  defp walk_mana_effect({:add_mana_choice, allowed, _}, acc, _d),
    do: add_mana_choice(allowed, acc)

  defp walk_mana_effect({:add_mana_choice, allowed}, acc, _d),
    do: add_mana_choice(allowed, acc)

  defp walk_mana_effect({:may, _, inner}, acc, d), do: walk_mana_effect(inner, acc, d + 1)
  defp walk_mana_effect({:let, _, _, inner}, acc, d), do: walk_mana_effect(inner, acc, d + 1)
  defp walk_mana_effect(_, acc, _d), do: acc

  defp add_mana_spec(spec, acc) when is_map(spec) do
    Enum.reduce(spec, acc, fn {k, v}, a ->
      c = Map.get(@mana_color_atoms, k)

      if c != nil and ((is_number(v) and v > 0) or not is_number(v)),
        do: MapSet.put(a, c),
        else: a
    end)
  end

  defp add_mana_spec({:chosen, :color}, acc), do: MapSet.put(acc, :any)

  defp add_mana_spec(k, acc) when is_atom(k) do
    case Map.get(@mana_color_atoms, k) do
      nil -> acc
      c -> MapSet.put(acc, c)
    end
  end

  defp add_mana_spec(_, acc), do: acc

  defp add_mana_choice(allowed, acc) when is_list(allowed) do
    colors =
      allowed
      |> Enum.map(&Map.get(@mana_color_atoms, &1))
      |> Enum.reject(&is_nil/1)

    acc = Enum.reduce(colors, acc, &MapSet.put(&2, &1))
    if length(Enum.uniq(colors)) >= 5, do: MapSet.put(acc, :any), else: acc
  end

  defp add_mana_choice(:any_color, acc), do: MapSet.put(acc, :any)
  defp add_mana_choice(_, acc), do: MapSet.put(acc, :any)

  # --- Ability & Recursive IR Walker ---

  defp merge_ability(acc, _ab, d) when d >= @max_depth, do: acc

  defp merge_ability(acc, ab, d) when is_map(ab) do
    kind = ab[:kind]
    acc = if is_atom(kind) and kind != nil, do: put_in_set(acc, :ability_kinds, kind), else: acc

    acc =
      if ab[:event],
        do: add_event(ab[:event], acc, kind, ab[:filter]),
        else: acc

    acc =
      Enum.reduce(List.wrap(ab[:keywords]), acc, fn kw, a ->
        Enum.reduce(parse_keyword(kw), a, &put_in_set(&2, :keywords, &1))
      end)

    acc = Enum.reduce(List.wrap(ab[:cost]), acc, &merge_cost(&2, &1))

    acc =
      if ab[:modes] && ab[:modes] != [] do
        acc = put_in_set(acc, :effects, :modal)
        Enum.reduce(List.wrap(ab[:modes]), acc, &merge_ability(&2, &1, d + 1))
      else
        acc
      end

    acc =
      if ab[:statics] && ab[:statics] != [] do
        Enum.reduce(List.wrap(ab[:statics]), acc, &merge_ability(&2, &1, d + 1))
      else
        acc
      end

    acc =
      if ab[:modifications] && ab[:modifications] != [] do
        merge_modifications(acc, ab[:modifications], kind == :static, ab[:filter], d + 1)
      else
        acc
      end

    acc =
      if kind in [:replacement, :prevention] or ab[:applies_to] != nil or ab[:replace_with] != nil or
           ab[:pattern] != nil or ab[:modification] != nil do
        merge_replacement(acc, ab, d + 1)
      else
        acc
      end

    acc =
      if ab[:cycling?] || ab[:unearth?] || ab[:encore?] || ab[:ninjutsu?] || ab[:affinity?] ||
           kind in [:flashback, :buyback, :kicker, :suspend, :escape, :madness, :foretell] do
        put_in_set(acc, :effects, :alt_cast)
      else
        acc
      end

    acc = if ab[:equip?], do: put_in_set(acc, :effects, :attach), else: acc

    acc =
      if ab[:effect] != nil do
        acc = walk_op(ab[:effect], acc, d + 1)

        if repeatable_mana_ability?(ab) do
          rep = walk_mana_effect(ab[:effect], acc.repeatable_mana_colors, 0)
          %{acc | repeatable_mana_colors: rep}
        else
          acc
        end
      else
        acc
      end

    acc
  end

  defp merge_ability(acc, _, _), do: acc

  defp merge_cost(acc, :tap), do: put_in_set(acc, :costs, :tap)
  defp merge_cost(acc, :untap), do: put_in_set(acc, :costs, :tap)
  defp merge_cost(acc, {:sacrifice, _}), do: put_in_set(acc, :costs, :sacrifice)
  defp merge_cost(acc, {:sacrifice_objects, _, _}), do: put_in_set(acc, :costs, :sacrifice)
  defp merge_cost(acc, {:discard, _, _}), do: put_in_set(acc, :costs, :discard)
  defp merge_cost(acc, {:discard, _}), do: put_in_set(acc, :costs, :discard)
  defp merge_cost(acc, {:pay_life, _}), do: put_in_set(acc, :costs, :pay_life)
  defp merge_cost(acc, {:exile_from_graveyard, _}), do: put_in_set(acc, :costs, :exile_gy)
  defp merge_cost(acc, {:exile_from_graveyard, _, _}), do: put_in_set(acc, :costs, :exile_gy)

  defp merge_cost(acc, {:loyalty, n}) when is_number(n) and n >= 0,
    do: put_in_set(acc, :costs, :loyalty_plus)

  defp merge_cost(acc, {:loyalty, n}) when is_number(n) and n < 0,
    do: put_in_set(acc, :costs, :loyalty_minus)

  defp merge_cost(acc, {:loyalty, _}), do: put_in_set(acc, :costs, :loyalty_minus)
  defp merge_cost(acc, {:tap_objects, _, _}), do: put_in_set(acc, :costs, :tap)
  defp merge_cost(acc, _), do: acc

  defp add_event({:any_of, events}, acc, kind, who),
    do: Enum.reduce(events, acc, &add_event(&1, &2, kind, who))

  defp add_event(:enters_battlefield, acc, kind, _) when kind != :triggered, do: acc

  defp add_event(event, acc, _, who) do
    tag = classify_event(event)
    acc = put_in_set(acc, :trigger_events, tag)

    if tag in [:upkeep, :end_step, :beginning_of_combat] and who in [:controller, :opponent, :any],
      do: put_in_set(acc, :trigger_events, {tag, who}),
      else: acc
  end

  defp classify_event({:step_begins, step})
       when step in [:upkeep, :end_step, :beginning_of_combat], do: step

  defp classify_event(:enters_battlefield), do: :etb
  defp classify_event(:dies), do: :dies
  defp classify_event(:leaves_battlefield), do: :leaves_battlefield
  defp classify_event(:attacks), do: :attacks
  defp classify_event(:blocks), do: :blocks
  defp classify_event(:deals_combat_damage_to_player), do: :combat_damage
  defp classify_event(:deals_combat_damage), do: :combat_damage
  defp classify_event(:deals_damage), do: :combat_damage
  defp classify_event(:cast_spell), do: :cast_spell
  defp classify_event(:beginning_of_upkeep), do: :upkeep
  defp classify_event(:beginning_of_end_step), do: :end_step
  defp classify_event(:beginning_of_combat), do: :beginning_of_combat

  defp classify_event({:damage, pair})
       when pair in [{:either, :any}, {:combat, :any}, {:combat, :player}], do: :combat_damage

  defp classify_event({:damage, pair})
       when pair in [{:combat, :creature}, {:either, :self}, {:noncombat, :opponent}],
       do: :other_trigger

  defp classify_event({kind, _})
       when kind in [:step_begins, :nth_card_drawn, :attacks_with_count], do: :other_trigger

  defp classify_event(event)
       when event in [
              :activates_nonmana_ability,
              :attacks_alone,
              :became_plotted,
              :becomes_blocked,
              :becomes_blocked_by,
              :becomes_tapped,
              :becomes_targeted,
              :becomes_untapped,
              :blocks_creature,
              :counters_put,
              :cycled,
              :discards_card,
              :draws_card,
              :explores,
              :foretold,
              :investigate,
              :last_time_counter_removed,
              :life_gained,
              :life_lost,
              :player_counters_added,
              :sacrificed,
              :sacrificed_batch,
              :state_trigger,
              :time_counter_removed,
              :turned_face_up
            ],
       do: :other_trigger

  defp classify_event(event), do: raise(ArgumentError, "unknown trigger event #{inspect(event)}")

  defp merge_modifications(acc, mods, is_static?, filter, d) when is_list(mods) do
    acc =
      if is_static? and filter not in [nil, :self] do
        put_in_set(acc, :effects, :anthem_static)
      else
        acc
      end

    Enum.reduce(mods, acc, fn mod, a -> merge_mod(a, mod, d) end)
  end

  defp merge_modifications(acc, _, _, _, _), do: acc

  defp merge_mod(acc, {:layer7c, {:modify_pt, {p, t}}}, _d) do
    cond do
      (is_number(p) and p > 0) or (is_number(t) and t > 0) ->
        put_in_set(acc, :effects, :pump_pt)

      (is_number(p) and p < 0) or (is_number(t) and t < 0) ->
        put_in_set(acc, :effects, :debuff_pt)

      true ->
        put_in_set(acc, :effects, :pump_pt)
    end
  end

  defp merge_mod(acc, {:layer7c, {:modify_pt_scaled, {p, t}, _}}, _d) do
    if p < 0 or t < 0,
      do: put_in_set(acc, :effects, :debuff_pt),
      else: put_in_set(acc, :effects, :pump_pt)
  end

  defp merge_mod(acc, {:layer7b, {:set_base_pt, _}}, _d), do: put_in_set(acc, :effects, :pump_pt)

  defp merge_mod(acc, {:layer6, {:grant_keyword, kw}}, _d) do
    acc = put_in_set(acc, :effects, :grant_keyword)
    Enum.reduce(parse_keyword(kw), acc, &put_in_set(&2, :keywords, &1))
  end

  defp merge_mod(acc, {:layer6, {:grant_ability, inner_ab}}, d) when is_map(inner_ab) do
    acc = put_in_set(acc, :effects, :grant_ability)
    merge_ability(acc, inner_ab, d + 1)
  end

  defp merge_mod(acc, {:layer6, :lose_all_abilities}, _d),
    do: put_in_set(acc, :effects, :lock_rule)

  defp merge_mod(acc, {:layer2, _}, _d), do: put_in_set(acc, :effects, :lock_rule)

  defp merge_mod(acc, {:rule, rule}, _d) do
    case rule do
      :doesnt_untap_in_untap_step -> put_in_set(acc, :effects, :lock_rule)
      :cant_attack -> put_in_set(acc, :effects, :lock_rule)
      :cant_block -> put_in_set(acc, :effects, :lock_rule)
      {:cant_be_blocked_by, _} -> put_in_set(acc, :effects, :grant_keyword)
      {:cost_reduction, _} -> put_in_set(acc, :effects, :ramp_mana)
      {:extra_land_plays, _} -> put_in_set(acc, :effects, :ramp_mana)
      _ -> put_in_set(acc, :effects, :lock_rule)
    end
  end

  defp merge_mod(acc, _, _d), do: acc

  defp merge_replacement(acc, ab, _d) do
    rep = ab[:replace_with] || ab[:modification]
    applies = ab[:applies_to] || ab[:pattern]
    merge_replacement_transform(acc, rep, applies, ab[:kind])
  end

  defp merge_replacement_transform(acc, [_ | _] = parts, _applies, _kind) do
    Enum.reduce(parts, acc, &merge_entry_part(&2, &1))
  end

  defp merge_replacement_transform(acc, {:optional, decision, yes, no}, _applies, _kind)
       when is_list(yes) and is_list(no) and (yes != [] or no != []) do
    acc = merge_entry_decision(acc, decision)
    Enum.reduce(yes ++ no, acc, &merge_entry_part(&2, &1))
  end

  defp merge_replacement_transform(
         acc,
         {:enters_with_counters, "+1/+1", _count},
         _applies,
         _kind
       ),
       do: put_in_set(acc, :effects, :add_p1p1)

  defp merge_replacement_transform(acc, {:enters_with_counters, kind, _count}, _applies, _kind)
       when is_binary(kind) or is_atom(kind),
       do: put_in_set(acc, :effects, :add_other_counter)

  defp merge_replacement_transform(acc, {:devour, _n}, _applies, _kind) do
    acc
    |> put_in_set(:effects, :add_p1p1)
    |> put_in_set(:costs, :sacrifice)
  end

  defp merge_replacement_transform(acc, {:enter_as_copy, _, _, _}, _applies, _kind),
    do: put_in_set(acc, :effects, :lock_rule)

  defp merge_replacement_transform(acc, {:look_hand_and_choose_name, _}, _applies, _kind),
    do: put_in_set(acc, :effects, :lock_rule)

  defp merge_replacement_transform(acc, :prevent, _applies, _kind),
    do: put_in_set(acc, :effects, :replacement_prevent)

  defp merge_replacement_transform(acc, {:prevent_amount, _}, _applies, _kind),
    do: put_in_set(acc, :effects, :replacement_prevent)

  defp merge_replacement_transform(acc, {:prevent_damage, _}, _applies, _kind),
    do: put_in_set(acc, :effects, :replacement_prevent)

  defp merge_replacement_transform(acc, {:prevent, _}, _applies, _kind),
    do: put_in_set(acc, :effects, :replacement_prevent)

  defp merge_replacement_transform(acc, :halve_floor, applies, kind) do
    if kind == :prevention or match?({:damage, _}, applies),
      do: put_in_set(acc, :effects, :replacement_prevent),
      else: put_in_set(acc, :effects, :lock_rule)
  end

  defp merge_replacement_transform(acc, {:redirect, :exile}, _applies, _kind),
    do: put_in_set(acc, :effects, :replacement_exile)

  defp merge_replacement_transform(acc, {:move_zone, :exile}, _applies, _kind),
    do: put_in_set(acc, :effects, :replacement_exile)

  defp merge_replacement_transform(acc, {:exile, _}, _applies, _kind),
    do: put_in_set(acc, :effects, :replacement_exile)

  defp merge_replacement_transform(acc, {:redirect, :battlefield, _}, _applies, _kind),
    do: put_in_set(acc, :effects, :reanimate)

  defp merge_replacement_transform(acc, {:redirect, :owner_library, _}, _applies, _kind),
    do: put_in_set(acc, :effects, :to_library)

  defp merge_replacement_transform(acc, {:multiply_amount, _}, _applies, _kind),
    do: put_in_set(acc, :effects, :lock_rule)

  defp merge_replacement_transform(acc, {:add_amount, _}, _applies, _kind),
    do: put_in_set(acc, :effects, :lock_rule)

  defp merge_replacement_transform(acc, nil, _applies, :prevention),
    do: put_in_set(acc, :effects, :replacement_prevent)

  defp merge_replacement_transform(acc, nil, :dies, _kind),
    do: put_in_set(acc, :effects, :replacement_exile)

  defp merge_replacement_transform(_acc, unknown, applies, kind) do
    raise ArgumentError,
          "unknown replacement transform #{inspect(unknown)} (kind=#{inspect(kind)}, applies=#{inspect(applies)})"
  end

  defp merge_entry_decision(acc, choice) when choice in [:riot, :unleash], do: acc

  defp merge_entry_decision(acc, {:pay_life, _n}),
    do: put_in_set(acc, :costs, :pay_life)

  defp merge_entry_decision(acc, {:return, _pred}), do: acc
  defp merge_entry_decision(acc, {:reveal, _pred, _control}), do: acc

  defp merge_entry_decision(_acc, unknown) do
    raise ArgumentError, "unknown optional entry decision: #{inspect(unknown)}"
  end

  defp merge_entry_part(acc, :tapped), do: put_in_set(acc, :effects, :replacement_tap)

  defp merge_entry_part(acc, {:grant, :haste}) do
    acc
    |> put_in_set(:effects, :grant_keyword)
    |> put_in_set(:keywords, :haste)
  end

  defp merge_entry_part(acc, {:choose, kind}) when kind in [:color, :creature_type],
    do: put_in_set(acc, :effects, :lock_rule)

  defp merge_entry_part(acc, {:counters, "+1/+1", _count}),
    do: put_in_set(acc, :effects, :add_p1p1)

  defp merge_entry_part(acc, {:counters, :sunburst, :colors_spent}) do
    acc
    |> put_in_set(:effects, :add_p1p1)
    |> put_in_set(:effects, :add_other_counter)
  end

  defp merge_entry_part(acc, {:counters, kind, _count})
       when is_binary(kind) or is_atom(kind),
       do: put_in_set(acc, :effects, :add_other_counter)

  defp merge_entry_part(_acc, unknown) do
    raise ArgumentError, "unknown entry replacement part: #{inspect(unknown)}"
  end

  # --- Recursive IR.Op Walker ---

  defp walk_op(_, acc, d) when d >= @max_depth, do: acc

  # Combinators
  defp walk_op({:seq, ops}, acc, d) when is_list(ops),
    do: Enum.reduce(ops, acc, &walk_op(&1, &2, d + 1))

  defp walk_op({:may, _, inner}, acc, d), do: walk_op(inner, acc, d + 1)
  defp walk_op({:may_pay_cost, _, _, inner}, acc, d), do: walk_op(inner, acc, d + 1)

  defp walk_op({:may_pay_cost, _, _, inner, alt}, acc, d),
    do: acc |> then(&walk_op(inner, &1, d + 1)) |> then(&walk_op(alt, &1, d + 1))

  defp walk_op({:let, _, _, inner}, acc, d), do: walk_op(inner, acc, d + 1)
  defp walk_op({:let_int, _, _, inner}, acc, d), do: walk_op(inner, acc, d + 1)
  defp walk_op({:let_objects, _, _, inner}, acc, d), do: walk_op(inner, acc, d + 1)

  defp walk_op({:if, _, t_br, f_br}, acc, d),
    do: acc |> then(&walk_op(t_br, &1, d + 1)) |> then(&walk_op(f_br, &1, d + 1))

  defp walk_op({:remove_counter_if_you_do, _, _, _, inner}, acc, d),
    do: acc |> put_in_set(:effects, :remove_counter) |> then(&walk_op(inner, &1, d + 1))

  defp walk_op({:unless_player_acts, _, _, inner}, acc, d), do: walk_op(inner, acc, d + 1)
  defp walk_op({:reflexive_trigger, %{effect: inner}}, acc, d), do: walk_op(inner, acc, d + 1)

  defp walk_op({:queue_reflexive_trigger, %{effect: inner}}, acc, d),
    do: walk_op(inner, acc, d + 1)

  defp walk_op({:create_delayed_trigger, %{body: %{effect: inner}}}, acc, d),
    do: walk_op(inner, acc, d + 1)

  # Mana production
  defp walk_op({:add_mana, spec, _, _}, acc, _d),
    do:
      %{acc | mana_colors: add_mana_spec(spec, acc.mana_colors)}
      |> put_in_set(:effects, :ramp_mana)

  defp walk_op({:add_mana, spec, _}, acc, _d),
    do:
      %{acc | mana_colors: add_mana_spec(spec, acc.mana_colors)}
      |> put_in_set(:effects, :ramp_mana)

  defp walk_op({:add_mana, spec}, acc, _d),
    do:
      %{acc | mana_colors: add_mana_spec(spec, acc.mana_colors)}
      |> put_in_set(:effects, :ramp_mana)

  defp walk_op({:add_mana_tracked, spec, _, body}, acc, d) do
    acc =
      %{acc | mana_colors: add_mana_spec(spec, acc.mana_colors)}
      |> put_in_set(:effects, :ramp_mana)

    if is_map(body) and body[:effect], do: walk_op(body[:effect], acc, d + 1), else: acc
  end

  defp walk_op({:add_mana_choice, allowed, _, _}, acc, _d),
    do:
      %{acc | mana_colors: add_mana_choice(allowed, acc.mana_colors)}
      |> put_in_set(:effects, :ramp_mana)

  defp walk_op({:add_mana_choice, allowed, _}, acc, _d),
    do:
      %{acc | mana_colors: add_mana_choice(allowed, acc.mana_colors)}
      |> put_in_set(:effects, :ramp_mana)

  defp walk_op({:add_mana_choice, allowed}, acc, _d),
    do:
      %{acc | mana_colors: add_mana_choice(allowed, acc.mana_colors)}
      |> put_in_set(:effects, :ramp_mana)

  # Damage
  defp walk_op({:deal_damage, _, amt}, acc, _d), do: tag_damage(acc, amt)
  defp walk_op({:deal_damage, _, amt, _}, acc, _d), do: tag_damage(acc, amt)
  defp walk_op({:deal_damage_from, _, _, amt}, acc, _d), do: tag_damage(acc, amt)
  defp walk_op({:deal_damage_from, _, _, amt, _}, acc, _d), do: tag_damage(acc, amt)
  defp walk_op({:deal_damage_batch, _, amt}, acc, _d), do: tag_damage(acc, amt)
  defp walk_op({:damage, _, amt}, acc, _d), do: tag_damage(acc, amt)

  # Life
  defp walk_op({:change_life, _, amt}, acc, _d) do
    if is_number(amt) and amt < 0,
      do: put_in_set(acc, :effects, :life_loss),
      else: put_in_set(acc, :effects, :life_gain)
  end

  # Removal / stack interaction
  defp walk_op({:destroy, _}, acc, _d), do: put_in_set(acc, :effects, :destroy)
  defp walk_op({:destroy, _, _}, acc, _d), do: put_in_set(acc, :effects, :destroy)
  defp walk_op({:sacrifice, _}, acc, _d), do: put_in_set(acc, :effects, :destroy)
  defp walk_op({:sacrifice, _, _}, acc, _d), do: put_in_set(acc, :effects, :destroy)

  defp walk_op({:choose_keep_per_type_and_sacrifice, _, _}, acc, _d),
    do: put_in_set(acc, :effects, :destroy)

  defp walk_op({:counter_stack_object, _}, acc, _d), do: put_in_set(acc, :effects, :counter_spell)

  defp walk_op({:counter_stack_object, _, _}, acc, _d),
    do: put_in_set(acc, :effects, :counter_spell)

  defp walk_op({:counter_unless_pays, _, _}, acc, _d),
    do: put_in_set(acc, :effects, :counter_spell)

  defp walk_op({:counter_unless_pays, _, _, _}, acc, _d),
    do: put_in_set(acc, :effects, :counter_spell)

  defp walk_op({:counter_and_suspend, _, _}, acc, _d),
    do: put_in_set(acc, :effects, :counter_spell)

  # Zone movements — preserve semantic destination!
  defp walk_op({:move_zone, _, dest}, acc, _d), do: tag_zone_dest(acc, dest)
  defp walk_op({:move_zone, _, dest, _}, acc, _d), do: tag_zone_dest(acc, dest)
  defp walk_op({:choose_and_move, _, _, dest}, acc, _d), do: tag_zone_dest(acc, dest)
  defp walk_op({:choose_and_move, _, _, dest, _}, acc, _d), do: tag_zone_dest(acc, dest)
  defp walk_op({:exile_until, _, _}, acc, _d), do: put_in_set(acc, :effects, :exile)
  defp walk_op({:exile_top, _, _}, acc, _d), do: put_in_set(acc, :effects, :exile)
  defp walk_op({:exile_and_suspend, _, _}, acc, _d), do: put_in_set(acc, :effects, :exile)
  defp walk_op({:unearth_return, _}, acc, _d), do: put_in_set(acc, :effects, :reanimate)

  # Card advantage & selection
  defp walk_op({:draw_cards, _, _}, acc, _d), do: put_in_set(acc, :effects, :draw_cards)
  defp walk_op({:scry, _, _}, acc, _d), do: put_in_set(acc, :effects, :scry_surveil)
  defp walk_op({:surveil, _, _}, acc, _d), do: put_in_set(acc, :effects, :scry_surveil)
  defp walk_op({:look_top_and_pick, _, _, _}, acc, _d), do: put_in_set(acc, :effects, :draw_cards)

  defp walk_op({:look_top_and_pick, _, _, _, _}, acc, _d),
    do: put_in_set(acc, :effects, :draw_cards)

  defp walk_op({:search_library, _, _, _}, acc, _d), do: put_in_set(acc, :effects, :tutor)
  defp walk_op({:search_library, _, _, _, _}, acc, _d), do: put_in_set(acc, :effects, :tutor)
  defp walk_op({:investigate, _, _}, acc, _d), do: put_in_set(acc, :effects, :draw_cards)
  defp walk_op({:mill, _, _}, acc, _d), do: put_in_set(acc, :effects, :mill)

  defp walk_op({tag, _, _}, acc, _d)
       when tag in [:discard_cards, :discard_cards_random, :reveal_hand_and_choose_discard],
       do: put_in_set(acc, :effects, :discard_opp)

  defp walk_op({:discard_hand, _}, acc, _d), do: put_in_set(acc, :effects, :discard_opp)

  defp walk_op({:reveal_hand_and_choose_exile, _, _, _}, acc, _d),
    do: acc |> put_in_set(:effects, :discard_opp) |> put_in_set(:effects, :exile)

  defp walk_op({:reveal_hand_and_choose_exile, _, _}, acc, _d),
    do: acc |> put_in_set(:effects, :discard_opp) |> put_in_set(:effects, :exile)

  # Tokens & counters
  defp walk_op({tag, _, _, _}, acc, _d) when tag in [:create_token, :mobilize, :myriad],
    do: put_in_set(acc, :effects, :create_token)

  defp walk_op({:create_token, _, _}, acc, _d), do: put_in_set(acc, :effects, :create_token)
  defp walk_op({:encore_create_tokens}, acc, _d), do: put_in_set(acc, :effects, :create_token)

  defp walk_op({:modify_counters, :add, _, "+1/+1", _}, acc, _d),
    do: put_in_set(acc, :effects, :add_p1p1)

  defp walk_op({:modify_counters, :add, _, _, _}, acc, _d),
    do: put_in_set(acc, :effects, :add_other_counter)

  defp walk_op({:modify_counters, :remove, _, _, _}, acc, _d),
    do: put_in_set(acc, :effects, :remove_counter)

  # Tap / untap / attach / phase / regenerate
  defp walk_op({:tap, _}, acc, _d), do: put_in_set(acc, :effects, :tap_effect)
  defp walk_op({:skip_next_untap, _}, acc, _d), do: put_in_set(acc, :effects, :tap_effect)
  defp walk_op({:untap, _}, acc, _d), do: put_in_set(acc, :effects, :untap_effect)
  defp walk_op({:choose_and_untap, _, _}, acc, _d), do: put_in_set(acc, :effects, :untap_effect)
  defp walk_op({:attach, _, _}, acc, _d), do: put_in_set(acc, :effects, :attach)
  defp walk_op({:attach_self, _}, acc, _d), do: put_in_set(acc, :effects, :attach)
  defp walk_op({:phase_out, _}, acc, _d), do: put_in_set(acc, :effects, :phase_out)
  defp walk_op({:regenerate, _}, acc, _d), do: put_in_set(acc, :effects, :regenerate)

  # Continuous effects registered at resolution
  defp walk_op({:register_effect, :continuous, %{modifications: mods} = spec}, acc, d) do
    merge_modifications(acc, mods, false, spec[:filter], d + 1)
  end

  defp walk_op({:register_effect, :prevention, _}, acc, _d),
    do: put_in_set(acc, :effects, :replacement_prevent)

  defp walk_op({:register_effect, :replacement, %{modification: mod} = spec}, acc, _d) do
    merge_replacement_transform(acc, mod, spec[:pattern], spec[:kind] || :replacement)
  end

  defp walk_op({:register_effect, _, _}, acc, _d), do: put_in_set(acc, :effects, :pump_pt)

  # Fallback: walk nested tuples/lists/maps in unknown ops up to depth limit
  defp walk_op(op, acc, d) when is_tuple(op) and tuple_size(op) > 1 do
    op
    |> Tuple.to_list()
    |> tl()
    |> Enum.reduce(acc, fn
      sub, a when is_tuple(sub) or is_list(sub) -> walk_op(sub, a, d + 1)
      _, a -> a
    end)
  end

  defp walk_op(ops, acc, d) when is_list(ops),
    do: Enum.reduce(ops, acc, &walk_op(&1, &2, d + 1))

  defp walk_op(_, acc, _d), do: acc

  defp tag_damage(acc, amt) when is_number(amt) and amt <= 2,
    do: put_in_set(acc, :effects, :damage_small)

  defp tag_damage(acc, _amt), do: put_in_set(acc, :effects, :damage_big)

  defp tag_zone_dest(acc, :hand), do: put_in_set(acc, :effects, :bounce)
  defp tag_zone_dest(acc, :exile), do: put_in_set(acc, :effects, :exile)
  defp tag_zone_dest(acc, :battlefield), do: put_in_set(acc, :effects, :reanimate)
  defp tag_zone_dest(acc, :graveyard), do: put_in_set(acc, :effects, :to_graveyard)
  defp tag_zone_dest(acc, :library), do: put_in_set(acc, :effects, :to_library)
  defp tag_zone_dest(acc, {dest, _}) when is_atom(dest), do: tag_zone_dest(acc, dest)
  defp tag_zone_dest(acc, _), do: acc

  defp put_in_set(acc, field, val), do: Map.update!(acc, field, &MapSet.put(&1, val))
end

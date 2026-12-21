defmodule PremeMl.Native.World do
  @moduledoc """
  Offline two-player sampler for open deck lists. Permutes hidden zones
  with a separate RNG while preserving:
    * visible library tops,
    * active library-look prompt reveals (`:scry`, `:surveil`, `:order_library_cards`,
      `:choose_objects`, `:separate_piles` matching library top prefix),
    * opponent hand cards currently revealed by an active prompt (`:revealed_hand`,
      `:looked_hand`, `:candidates`, `:cards` in `{:hand, opp}` — e.g. Duress / Thoughtseize),
    * hand sizes and CR 401.5 `frozen_library_tops` bookkeeping.
  Never pass engine states to a scorer.
  """
  alias Preme.{GameState, Projection}

  def sample(%GameState{turn_order: [_, _]} = state, viewer, seed) do
    view = Projection.for_player(state, viewer)
    [opp] = state.turn_order -- [viewer]
    state = %{state | rng: GameState.init_rng(seed), seed: seed}
    pinned_opp_hand = revealed_prompt_ids(view, MapSet.new(state.zones[{:hand, opp}] || []))

    Enum.reduce([viewer, opp], state, fn p, g ->
      lib = {:library, p}
      hand = {:hand, p}
      pin_n = pinned_library_top_count(view, p, viewer, g.zones[lib])
      {top, rest} = Enum.split(g.zones[lib], pin_n)

      {kept_hand, hidden_hand} =
        if p == viewer do
          {g.zones[hand], []}
        else
          Enum.split_with(g.zones[hand], &MapSet.member?(pinned_opp_hand, &1))
        end

      # Sort before shuffling to remove dependence on the actual split
      # or order, even for a finite number of sampled worlds.
      pool = Enum.sort_by(hidden_hand ++ rest, fn id -> {g.objects[id].definition_id, id} end)
      {shuffled, g} = GameState.shuffle_list(g, pool)
      {new_hidden_hand, new_lib} = Enum.split(shuffled, length(hidden_hand))

      # CR 401.5 tracks whether the top has changed during casting.
      # This marker is private bookkeeping, not proof of a visible top.
      # Preserve the equality test against the newly sampled world.
      g =
        if Map.has_key?(g.frozen_library_tops, p) do
          same = g.frozen_library_tops[p] == List.first(g.zones[lib])
          marker = if same, do: List.first(top ++ new_lib), else: nil
          %{g | frozen_library_tops: Map.put(g.frozen_library_tops, p, marker)}
        else
          g
        end

      g = put_zone(g, lib, top ++ new_lib)
      if p == viewer, do: g, else: put_zone(g, hand, kept_hand ++ new_hidden_hand)
    end)
  end

  defp revealed_prompt_ids(view, hand_set) do
    opts = get_in(view, [:pending_prompt, :options]) || %{}

    [:revealed_hand, :looked_hand, :candidates, :cards]
    |> Enum.flat_map(fn key -> List.wrap(opts[key]) end)
    |> Enum.map(fn
      %{object_id: oid} when is_integer(oid) -> oid
      oid when is_integer(oid) -> oid
      _ -> nil
    end)
    |> Enum.filter(&MapSet.member?(hand_set, &1))
    |> MapSet.new()
  end

  defp pinned_library_top_count(view, p, viewer, lib_ids) do
    top_val = get_in(view, [:players, p, :library, :top])
    top_n = if is_nil(top_val), do: 0, else: length(List.wrap(top_val))

    prompt_n =
      with ^viewer <- p,
           %{kind: k, options: %{cards: cards}}
           when k in [:scry, :surveil, :order_library_cards, :choose_objects, :separate_piles] <-
             view[:pending_prompt],
           true <- is_list(cards) and cards != [] do
        card_ids =
          Enum.map(cards, fn
            %{object_id: oid} -> oid
            oid when is_integer(oid) -> oid
            _ -> nil
          end)

        k = length(card_ids)

        if Enum.take(lib_ids, k) == card_ids do
          k
        else
          0
        end
      else
        _ -> 0
      end

    min(length(lib_ids), max(top_n, prompt_n))
  end

  defp put_zone(g, key, ids) do
    objects = Enum.reduce(ids, g.objects, fn id, m -> Map.update!(m, id, &%{&1 | zone: key}) end)
    %{g | objects: objects, zones: Map.put(g.zones, key, ids)}
  end
end

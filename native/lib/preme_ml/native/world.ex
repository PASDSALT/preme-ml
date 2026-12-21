defmodule PremeMl.Native.World do
  @moduledoc """
  Offline two-player sampler for open deck lists. Permutes hidden zones
  with a separate RNG. Never pass engine states to a scorer.
  """
  alias Preme.{GameState, Projection}

  def sample(%GameState{turn_order: [_, _]} = state, viewer, seed) do
    view = Projection.for_player(state, viewer)
    [opp] = state.turn_order -- [viewer]
    state = %{state | rng: GameState.init_rng(seed), seed: seed}

    Enum.reduce([viewer, opp], state, fn p, g ->
      lib = {:library, p}
      hand = {:hand, p}

      {top, rest} =
        if view.players[p].library[:top],
          do: Enum.split(g.zones[lib], 1),
          else: {[], g.zones[lib]}

      cards = if p == viewer, do: [], else: g.zones[hand]
      # Sort before shuffling to remove dependence on the actual split
      # or order, even for a finite number of sampled worlds.
      pool = Enum.sort_by(cards ++ rest, fn id -> {g.objects[id].definition_id, id} end)
      {shuffled, g} = GameState.shuffle_list(g, pool)
      {new_hand, new_lib} = Enum.split(shuffled, length(cards))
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
      if p == viewer, do: g, else: put_zone(g, hand, new_hand)
    end)
  end

  defp put_zone(g, key, ids) do
    objects = Enum.reduce(ids, g.objects, fn id, m -> Map.update!(m, id, &%{&1 | zone: key}) end)
    %{g | objects: objects, zones: Map.put(g.zones, key, ids)}
  end
end

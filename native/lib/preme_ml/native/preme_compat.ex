defmodule PremeMl.Native.PremeCompat do
  @moduledoc """
  Startup compatibility check verifying that the loaded `preme` dependency
  provides the reviewed P3a engine features (`ae2bb8c` or newer):
    * E28 private mana activation IDs in `Preme.Prompt.StackContext`
    * P3a composed battlefield entry parts (`decode_entry_parts/1`) and departure rechecks
    * Public object IDs with `name: nil` for face-down attackers and blockers in
      `Preme.Projection.filter_events/4`
  """

  @required_preme_commit "ae2bb8c"

  @spec check!() :: :ok
  def check! do
    case check() do
      :ok ->
        :ok

      {:error, missing} ->
        raise """
        Incompatible `preme` dependency: required commit #{@required_preme_commit} or newer \
        (missing: #{Enum.join(missing, ", ")}).
        Point PREME_PATH at a local PREME checkout at #{@required_preme_commit} or later \
        (for example, PREME_PATH=../preme).
        """
    end
  end

  @spec check() :: :ok | {:error, [String.t()]}
  def check do
    checks = [
      {"structured damage triggers", exported?(Preme.IR.DamageTrigger, :validate, 1)},
      {"Preme.Prompt.StackContext.next_activation_id/1 (E28 mana activation IDs)",
       exported?(Preme.Prompt.StackContext, :next_activation_id, 1)},
      {"Preme.Templates.Decoder.Replacements.decode_entry_parts/1 (P3a entry parts)",
       exported?(Preme.Templates.Decoder.Replacements, :decode_entry_parts, 1)},
      {"Preme.Replacements.active_sub_object_departed?/2 (P3a entry payment recheck)",
       exported?(Preme.Replacements, :active_sub_object_departed?, 2)},
      {"public object_id (name: nil) for face-down attackers and blockers in Projection.filter_events/4",
       face_down_combatant_ids?()}
    ]

    case for({label, false} <- checks, do: label) do
      [] -> :ok
      missing -> {:error, missing}
    end
  end

  defp exported?(mod, fun, arity) do
    Code.ensure_loaded?(mod) and function_exported?(mod, fun, arity)
  end

  defp face_down_combatant_ids? do
    bear = %Preme.CardDefinition{
      oracle_id: "compat-bear",
      name: "Compat Bear",
      layout: "normal",
      types: [:creature],
      power: 2,
      toughness: 2,
      supported?: true
    }

    with {:ok, s, _} <-
           Preme.Engine.from_setup(%{
             turn_order: [:a, :b],
             players: %{
               a: %{battlefield: [%{card_def: bear}]},
               b: %{battlefield: [%{card_def: bear}]}
             },
             seed: 1
           }),
         [aid] <- Enum.filter(s.zones[:battlefield], &(s.objects[&1].controller_id == :a)),
         [bid] <- Enum.filter(s.zones[:battlefield], &(s.objects[&1].controller_id == :b)) do
      s =
        s
        |> put_in([Access.key(:objects), aid, Access.key(:face_down?)], true)
        |> put_in([Access.key(:objects), bid, Access.key(:face_down?)], true)

      events = [
        %Preme.Events.DeclareAttackers{player_id: :a, attackers: %{aid => {:player, :b}}},
        %Preme.Events.DeclareBlockers{player_id: :b, blockers: %{bid => [aid]}}
      ]

      atk_ok? =
        match?(
          [
            %{type: :declare_attackers, attackers: [%{attacker: %{object_id: ^aid, name: nil}}]},
            %{type: :declare_blockers, blockers: [%{attacker: %{object_id: ^aid, name: nil}}]}
          ],
          Preme.Projection.filter_events(events, s, s, :b)
        )

      blk_ok? =
        match?(
          [
            %{type: :declare_attackers},
            %{type: :declare_blockers, blockers: [%{blocker: %{object_id: ^bid, name: nil}}]}
          ],
          Preme.Projection.filter_events(events, s, s, :a)
        )

      atk_ok? and blk_ok?
    else
      _ -> false
    end
  end
end

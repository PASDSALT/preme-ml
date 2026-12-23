defmodule PremeMl.Native.IRReplacementTest do
  use ExUnit.Case, async: true

  alias PremeMl.Native.{IR, PremeCompat}

  test "step and combined triggers preserve every distinct feature" do
    features = fn event ->
      IR.extract_ability(%{kind: :triggered, event: event}).trigger_events
    end

    for step <- [:upkeep, :end_step, :beginning_of_combat] do
      assert features.({:step_begins, step}) == MapSet.new([:upkeep_end])
    end

    assert features.({:step_begins, :draw}) == MapSet.new([:other_trigger])
    assert features.({:any_of, [:enters_battlefield, :attacks]}) == MapSet.new([:etb, :attacks])

    assert_raise ArgumentError, ~r/unknown trigger/, fn ->
      features.({:any_of, [:dies, :unknown]})
    end
  end

  test "damage triggers and spell redirects preserve their features" do
    for pair <- [{:either, :any}, {:combat, :any}, {:combat, :player}] do
      assert IR.extract_ability(%{kind: :triggered, event: {:damage, pair}}).trigger_events ==
               MapSet.new([:combat_damage])
    end

    assert_raise ArgumentError, ~r/unknown trigger/, fn ->
      IR.extract_ability(%{kind: :triggered, event: :unknown})
    end

    for pair <- [{:combat, :creature}, {:either, :self}, {:noncombat, :opponent}] do
      assert IR.extract_ability(%{kind: :triggered, event: {:damage, pair}}).trigger_events ==
               MapSet.new([:other_trigger])
    end

    assert_raise ArgumentError, ~r/unknown trigger/, fn ->
      IR.extract_ability(%{kind: :triggered, event: {:damage, {:unknown, :pair}}})
    end

    op = {:register_effect, :replacement, %{modification: {:redirect, :exile}}}
    assert :replacement_exile in IR.extract_ability(%{kind: :spell, effect: op}).effects
  end

  defp card_with(abilities) do
    %{
      subtypes: [],
      keywords: [],
      keyword_spec: [],
      abilities: [],
      printed: abilities,
      zone: :hand
    }
  end

  test "PremeCompat.check/0 passes on preme ae2bb8c" do
    assert :ok = PremeCompat.check()
    assert :ok = PremeCompat.check!()
  end

  test "reads composed entry part lists without falling back to lock_rule" do
    tapped =
      IR.extract_card(
        card_with([
          %{
            kind: :replacement,
            event: :enters_battlefield,
            applies_to: :self,
            replace_with: [:tapped]
          }
        ])
      )

    assert MapSet.member?(tapped.effects, :replacement_tap)
    refute MapSet.member?(tapped.effects, :lock_rule)

    vivid =
      IR.extract_card(
        card_with([
          %{
            kind: :replacement,
            event: :enters_battlefield,
            applies_to: :self,
            replace_with: [:tapped, {:counters, "charge", 2}]
          }
        ])
      )

    assert MapSet.member?(vivid.effects, :replacement_tap)
    assert MapSet.member?(vivid.effects, :add_other_counter)
    refute MapSet.member?(vivid.effects, :lock_rule)

    hydra =
      IR.extract_card(
        card_with([
          %{
            kind: :replacement,
            event: :enters_battlefield,
            applies_to: :self,
            replace_with: [{:counters, "+1/+1", :x}]
          }
        ])
      )

    assert MapSet.member?(hydra.effects, :add_p1p1)
    refute MapSet.member?(hydra.effects, :lock_rule)

    other_enters =
      IR.extract_card(
        card_with([
          %{kind: :replacement, pattern: {:enters, :permanent}, modification: [:tapped]}
        ])
      )

    assert MapSet.member?(other_enters.effects, :replacement_tap)
    refute MapSet.member?(other_enters.effects, :lock_rule)
  end

  test "reads both branches and cost of optional entry replacements" do
    shock =
      IR.extract_card(
        card_with([
          %{
            kind: :replacement,
            event: :enters_battlefield,
            applies_to: :self,
            replace_with: {:optional, {:pay_life, 2}, [], [:tapped]}
          }
        ])
      )

    assert MapSet.member?(shock.effects, :replacement_tap)
    assert MapSet.member?(shock.costs, :pay_life)
    refute MapSet.member?(shock.effects, :lock_rule)

    riot =
      IR.extract_card(
        card_with([
          %{
            kind: :replacement,
            event: :enters_battlefield,
            applies_to: :self,
            replace_with: {:optional, :riot, [{:counters, "+1/+1", 1}], [{:grant, :haste}]}
          }
        ])
      )

    assert MapSet.member?(riot.effects, :add_p1p1)
    assert MapSet.member?(riot.effects, :grant_keyword)
    assert MapSet.member?(riot.keywords, :haste)
    refute MapSet.member?(riot.effects, :lock_rule)

    reveal =
      IR.extract_card(
        card_with([
          %{
            kind: :replacement,
            event: :enters_battlefield,
            applies_to: :self,
            replace_with: {:optional, {:reveal, {:subtype, "Forest"}, nil}, [], [:tapped]}
          }
        ])
      )

    assert MapSet.member?(reveal.effects, :replacement_tap)
    refute MapSet.member?(reveal.effects, :lock_rule)
  end

  test "raises on unknown entry parts, optional decisions, and obsolete replacement transforms" do
    for bad <- [
          [:unknown_entry_part],
          {:optional, :riot, [:unknown_yes_part], []},
          {:optional, :riot, [], [:unknown_no_part]},
          {:optional, :unknown_decision, [], [:tapped]},
          {:optional, :riot, [], []},
          :enters_tapped,
          {:optional_pay_life_or_tapped, 2}
        ] do
      assert_raise ArgumentError, fn ->
        IR.extract_card(
          card_with([
            %{
              kind: :replacement,
              event: :enters_battlefield,
              applies_to: :self,
              replace_with: bad
            }
          ])
        )
      end
    end
  end
end

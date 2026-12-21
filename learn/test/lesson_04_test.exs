defmodule PremeMl.Learn.Lesson04Test do
  use ExUnit.Case, async: true

  alias PremeMl.Learn.Lesson04

  test "settled? enforces quiescence across stack_clear, post_combat, and turn_advance" do
    # Never settled while stack is non-empty or a prompt is pending!
    refute Lesson04.settled?(
             %{stack: [:bolt], pending_prompt: nil, phase: :precombat_main, turn_number: 5},
             5,
             :stack_clear
           )

    refute Lesson04.settled?(
             %{stack: [], pending_prompt: %{id: 1}, phase: :postcombat_main, turn_number: 5},
             5,
             :post_combat
           )

    assert Lesson04.settled?(
             %{stack: [], pending_prompt: nil, phase: :combat, turn_number: 5},
             5,
             :stack_clear
           )

    refute Lesson04.settled?(
             %{stack: [], pending_prompt: nil, phase: :combat, turn_number: 5},
             5,
             :post_combat
           )

    assert Lesson04.settled?(
             %{stack: [], pending_prompt: nil, phase: :postcombat_main, turn_number: 5},
             5,
             :post_combat
           )

    refute Lesson04.settled?(
             %{stack: [], pending_prompt: nil, phase: :postcombat_main, turn_number: 5},
             5,
             :turn_advance
           )

    assert Lesson04.settled?(
             %{stack: [], pending_prompt: nil, phase: :precombat_main, turn_number: 6},
             5,
             :turn_advance
           )
  end

  test "should_search? gates tactical decisions and overrides confidence in combat/low-life" do
    cfg = %{mode: :tactical, confidence_skip: 0.90, low_life_main?: true}

    calm_proj = %{
      stack: [],
      phase: :precombat_main,
      players: %{"s1" => %{life: 20}, "s2" => %{life: 20}}
    }

    low_proj = %{
      stack: [],
      phase: :precombat_main,
      players: %{"s1" => %{life: 5}, "s2" => %{life: 18}}
    }

    # Empty-stack main phase at healthy life: NO search in :tactical mode
    refute Lesson04.should_search?(
             %{kind: :priority, proj: calm_proj, prior_probs: %{"a" => 0.6, "b" => 0.4}},
             cfg
           )

    # Low-life main phase: searches even when max_p is 0.95 (< 0.98)!
    assert Lesson04.should_search?(
             %{kind: :priority, proj: low_proj, prior_probs: %{"a" => 0.95, "b" => 0.05}},
             cfg
           )

    # Combat attackers at 0.94 confidence still searches (< 0.98), but 0.99 skips
    assert Lesson04.should_search?(
             %{kind: :attackers, proj: calm_proj, prior_probs: %{"a" => 0.94, "b" => 0.06}},
             cfg
           )

    refute Lesson04.should_search?(
             %{kind: :attackers, proj: calm_proj, prior_probs: %{"a" => 0.99, "b" => 0.01}},
             cfg
           )
  end

  test "fuse_prior_and_value prevents unsearched promotion and applies forced-win bonus" do
    cfg = %{prior_weight: 1.0, value_weight: 0.85}

    # Losing board: unsearched option "c" MUST inherit min_q (0.10), not 0.50!
    prior = %{"a" => 0.60, "b" => 0.30, "c" => 0.10}
    qs = %{"a" => 0.25, "b" => 0.10}
    fused = Lesson04.fuse_prior_and_value(prior, qs, cfg)

    assert_in_delta Enum.sum(Map.values(fused)), 1.0, 1.0e-6
    assert fused["a"] > fused["b"] and fused["b"] > fused["c"]

    # Forced lethal win (q = 1.0) overrides timid policy prior!
    lethal_prior = %{"pass" => 0.85, "attack_lethal" => 0.15}
    lethal_qs = %{"pass" => 0.45, "attack_lethal" => 1.0}
    fused_lethal = Lesson04.fuse_prior_and_value(lethal_prior, lethal_qs, cfg)
    assert fused_lethal["attack_lethal"] > 0.95
  end

  test "aggregate_minimax_worlds takes min over opponent blocks per world, then averages worlds" do
    leaves = [
      # Candidate :attack in world 0: opponent blocks yield [0.80, 0.30, 0.60] -> min = 0.30
      {:attack, 0, 0.80},
      {:attack, 0, 0.30},
      {:attack, 0, 0.60},
      # Candidate :attack in world 1: opponent blocks yield [0.70, 0.50] -> min = 0.50
      {:attack, 1, 0.70},
      {:attack, 1, 0.50},
      # Candidate :hold in worlds 0 & 1 -> [0.45, 0.55] -> avg = 0.50
      {:hold, 0, 0.45},
      {:hold, 1, 0.55}
    ]

    qs = Lesson04.aggregate_minimax_worlds(leaves)
    assert_in_delta qs[:attack], 0.40, 1.0e-6
    assert_in_delta qs[:hold], 0.50, 1.0e-6
  end
end

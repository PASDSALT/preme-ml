defmodule PremeMl.DeckLabTest do
  use ExUnit.Case

  alias PremeMl.DeckLab

  test "apply_swaps modifies deck counts, preserves 60 cards, and rejects invalid removals" do
    {deck1, _deck2, setup} = PremeAgents.Demo.setup()
    pool = Keyword.fetch!(setup, :pool)
    basic = Enum.find(deck1.cards, &(&1.count > 4))
    nonbasic = Enum.find(deck1.cards, &(&1.count <= 4))

    {:ok, swapped} =
      DeckLab.apply_swaps(deck1, pool,
        remove: [{nonbasic.card, 1}],
        add: [{basic.card, 1}],
        name: "Swapped Demo"
      )

    assert swapped.name == "Swapped Demo"
    assert swapped.total_cards == deck1.total_cards

    counts = Map.new(swapped.cards, &{&1.card, &1.count})
    assert counts[nonbasic.card] == nonbasic.count - 1
    assert counts[basic.card] == basic.count + 1

    assert {:error, {:cannot_remove, _, _}} =
             DeckLab.apply_swaps(deck1, pool, remove: [{nonbasic.card, nonbasic.count + 5}])
  end

  test "mcnemar_exact_p computes exact two-sided binomial p-values" do
    assert DeckLab.mcnemar_exact_p(0, 0) == 1.0
    assert_in_delta DeckLab.mcnemar_exact_p(5, 5), 1.0, 1.0e-6
    assert_in_delta DeckLab.mcnemar_exact_p(10, 0), 2.0 / 1024.0, 1.0e-6
    assert DeckLab.mcnemar_exact_p(12, 2) < 0.02
  end

  test "playtest_deck, compare_variants, card_impact_report, and tune_deck run end-to-end on Demo decks" do
    {deck1, deck2, setup} = PremeAgents.Demo.setup()
    pool = Keyword.fetch!(setup, :pool)
    gauntlet = [{"demo-opp", deck2}]

    basic = Enum.find(deck1.cards, &(&1.count > 4))
    nonbasic = Enum.find(deck1.cards, &(&1.count <= 4))

    {:ok, variant} =
      DeckLab.apply_swaps(deck1, pool,
        remove: [{nonbasic.card, 1}],
        add: [{basic.card, 1}],
        name: "Variant +1 #{basic.card}"
      )

    cmp =
      DeckLab.compare_variants(deck1, [{"VarA", variant}], gauntlet, setup,
        pairs_per_opp: 2,
        seed_base: 42_000,
        max_concurrency: 2,
        max_turns: 40,
        collect_card_stats?: true
      )

    assert cmp.base.scheduled_games == 4
    assert cmp.base.total_games == 4
    assert cmp.base.failed_games == 0
    assert cmp.base.failures == []
    assert cmp.base.fallbacks == 0
    assert cmp.base.substitutions == 0
    assert cmp.base.findings == 0
    assert length(cmp.variants) == 1
    assert hd(cmp.variants).result.failed_games == 0
    assert hd(cmp.variants).result.failures == []
    assert hd(cmp.variants).result.fallbacks == 0
    assert hd(cmp.variants).result.substitutions == 0
    assert length(cmp.base.card_stats) > 0

    # Ensure 17Lands telemetry captured opening hand & GIH counts
    assert Enum.any?(cmp.base.card_stats, &(&1.gih_n > 0 and &1.oh_n > 0))
    assert DeckLab.format_comparison(cmp) =~ "DeckLab Paired Comparison"
    assert DeckLab.format_card_report(cmp.base.card_stats) =~ "GIH WR"

    # End-to-end two-stage tune_deck smoke test
    tuned =
      DeckLab.tune_deck(
        deck1,
        [%{label: "Swap 1", remove: [{nonbasic.card, 1}], add: [{basic.card, 1}]}],
        gauntlet,
        setup,
        screen_pairs: 1,
        verify_pairs: 1,
        min_delta_pp: -100.0,
        max_concurrency: 2,
        max_turns: 40
      )

    assert length(tuned.applied_swaps) == 1
    assert tuned.rejected_candidates == []
    assert tuned.skipped_swaps == []
    assert tuned.verification != nil
    assert tuned.verification.base.failed_games == 0
    assert tuned.verification.base.fallbacks == 0
    assert tuned.tuned_deck.total_cards == deck1.total_cards
  end
end

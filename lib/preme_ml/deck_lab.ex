defmodule PremeMl.DeckLab do
  @moduledoc """
  Automated local Magic: The Gathering deck-brewing, paired A/B playtesting,
  17Lands-style per-card win-rate attribution (OH WR / GIH WR / IWD), and
  iterative deck-tuning harness powered by `Preme.Engine` and `PremeMl` bots
  at `$0` API cost.

  ## Core Workflows

    1. **Card Swap Variants (`apply_swaps/3`):** Programmatically construct and
       engine-validate modified 60-card lists (`remove: [...], add: [...]`).
    2. **17Lands-Style Card Telemetry (`playtest_deck/4` & `card_impact_report/2`):**
       Runs parallel playtest games in memory, extracting per-card Opening-Hand
       Win Rate (`OH WR`), Games-In-Hand Win Rate (`GIH WR`), Improvement When
       Drawn (`IWD = GIH WR - GND WR`), cast/play rate, mulligan rate, and
       early-turn mana-screw rate.
    3. **Paired-Seed A/B Comparison (`compare_variants/5`):** Evaluates a base
       deck and candidate variants on the **exact same shuffle seeds and seat
       assignments** against an opponent gauntlet, computing exact paired
       win-rate deltas, discordant flips (`won`/`lost`), and exact two-sided
       McNemar binomial `p`-values.
    4. **Two-Stage Iterative Deck Tuner (`tune_deck/5`):** Screens single-slot
       or multi-card swap candidates on fast local pilots (100–350 games/min),
       greedily composes non-conflicting positive upgrades, and validates the
       resulting tuned list on brand-new unseen holdout seeds (optionally with
       a stronger verification pilot like `EntityBot` or `ScholarBot`).
  """

  alias Preme.Deck, as: EngineDeck
  alias Preme.Deck.Pool
  alias PremeAgents.Decks.Deck
  alias PremeMl.RunLedger

  @doc """
  Applies card removals and additions to a `%PremeAgents.Decks.Deck{}`,
  optionally validating the resulting list against a `%Preme.Deck.Pool{}`.

  `spec` map or keyword options:
    * `:remove` — list of `{card_name, count}` pairs to remove (default `[]`)
    * `:add` — list of `{card_name, count}` pairs to add (default `[]`)
    * `:name` — optional display name for the variant
    * `:id` — optional slug ID for the variant
  """
  @spec apply_swaps(Deck.t(), Pool.t() | nil, keyword() | map()) ::
          {:ok, Deck.t()} | {:error, term()}
  def apply_swaps(%Deck{} = base, pool, spec) do
    spec_map = if is_list(spec), do: Map.new(spec), else: spec
    removals = Map.get(spec_map, :remove, [])
    additions = Map.get(spec_map, :add, [])

    base_counts =
      Enum.reduce(base.cards, %{}, fn %{card: name, count: c}, acc ->
        Map.update(acc, name, c, &(&1 + c))
      end)

    with {:ok, after_rem} <- apply_removals(base_counts, removals) do
      final_counts =
        Enum.reduce(additions, after_rem, fn {name, n}, acc ->
          if n > 0, do: Map.update(acc, name, n, &(&1 + n)), else: acc
        end)

      # Preserve base card ordering first, then append newly added cards deterministically
      base_order = Enum.map(base.cards, & &1.card)
      extra_names = additions |> Enum.map(&elem(&1, 0)) |> Enum.uniq() |> Kernel.--(base_order)

      ordered_cards =
        (base_order ++ extra_names)
        |> Enum.uniq()
        |> Enum.flat_map(fn name ->
          case Map.get(final_counts, name, 0) do
            c when c > 0 -> [%{card: name, count: c}]
            _ -> []
          end
        end)

      total = Enum.reduce(ordered_cards, 0, fn %{count: c}, acc -> acc + c end)
      label = Map.get(spec_map, :name, "#{base.name} (variant)")
      vid = Map.get(spec_map, :id, slugify(label))

      variant = %Deck{
        base
        | id: vid,
          name: label,
          cards: ordered_cards,
          total_cards: total
      }

      if is_struct(pool, Pool) do
        case EngineDeck.validate(variant.cards, pool) do
          :ok -> {:ok, variant}
          {:error, violations} -> {:error, {:invalid_deck, violations}}
        end
      else
        {:ok, variant}
      end
    end
  end

  defp apply_removals(counts, []), do: {:ok, counts}

  defp apply_removals(counts, [{name, n} | rest]) when is_binary(name) and is_integer(n) do
    have = Map.get(counts, name, 0)

    if n < 0 or n > have do
      {:error, {:cannot_remove, name, requested: n, available: have}}
    else
      next = if have == n, do: Map.delete(counts, name), else: Map.put(counts, name, have - n)
      apply_removals(next, rest)
    end
  end

  @doc """
  Plays `deck` against an opponent `gauntlet` (`[{opp_id, %Deck{}}, ...]`) using
  `pilot` (profile map like `PremeMl.Bench`) and `opp_pilot`, returning complete
  per-game records, matchup summaries, mana/mulligan health metrics, and
  17Lands-style per-card impact statistics.

  Options:
    * `:pairs_per_opp` — mirror pairs per opponent (2 games per pair, default `10`)
    * `:seed_base` — deterministic RNG base seed (default `500_000`)
    * `:max_concurrency` — parallel BEAM workers (default `8`)
    * `:max_turns` — turn cap (default `60`)
    * `:collect_card_stats?` — record games in memory for 17Lands GIH/OH/IWD stats (default `true`)
    * `:game_timeout_ms` — per-game timeout (default `180_000`)
  """
  def playtest_deck(%Deck{} = deck, gauntlet, setup, opts \\ []) when is_list(gauntlet) do
    pairs = Keyword.get(opts, :pairs_per_opp, 10)
    seed_base = Keyword.get(opts, :seed_base, 500_000)
    max_conc = Keyword.get(opts, :max_concurrency, 8)
    max_turns = Keyword.get(opts, :max_turns, 60)
    collect_cards? = Keyword.get(opts, :collect_card_stats?, true)
    timeout_ms = Keyword.get(opts, :game_timeout_ms, 180_000)

    pilot =
      Keyword.get(opts, :pilot, %{
        name: "Heuristic",
        model: "heuristic",
        backend: :heuristic,
        client_opts: []
      })

    opp_pilot = Keyword.get(opts, :opp_pilot, pilot)

    jobs =
      gauntlet
      |> Enum.with_index()
      |> Enum.flat_map(fn {{opp_id, opp_deck}, o_idx} ->
        for pair_idx <- 1..pairs, seat_swap <- [false, true] do
          seed = seed_base + o_idx * 10_000 + pair_idx
          my_seat = if seat_swap, do: "seat2", else: "seat1"

          %{
            game_id: "decklab-#{opp_id}-p#{pair_idx}-#{my_seat}",
            key: {opp_id, pair_idx, seat_swap},
            opp_id: opp_id,
            opp_deck: opp_deck,
            pair_idx: pair_idx,
            seat_swap: seat_swap,
            seed: seed
          }
        end
      end)

    jobs_by_id = Map.new(jobs, &{&1.game_id, &1})
    t0 = System.monotonic_time(:millisecond)

    ledger_out =
      RunLedger.run_pool(
        jobs,
        fn job, _attempt_id ->
          run_playtest_game(deck, job, setup, pilot, opp_pilot, max_turns, collect_cards?)
        end,
        ledger_dir: nil,
        max_concurrency: max_conc,
        timeout_ms: timeout_ms
      )

    games = ledger_out.results

    failures =
      Enum.map(ledger_out.failures, fn f ->
        job = Map.fetch!(jobs_by_id, f.game_id)

        Map.merge(f, %{
          key: job.key,
          opp_id: job.opp_id,
          pair_idx: job.pair_idx,
          seat_swap: job.seat_swap,
          seed: job.seed
        })
      end)

    elapsed_s = Float.round((System.monotonic_time(:millisecond) - t0) / 1000.0, 1)
    summary = summarize_games(deck, games, length(jobs), failures, elapsed_s)
    card_stats = if collect_cards?, do: card_impact_report(deck, games), else: []

    Map.put(summary, :card_stats, card_stats)
  end

  @doc """
  Compares `base_deck` against one or more candidate `variants` (`[{label, %Deck{}}, ...]`)
  over identical paired seeds against `gauntlet`, computing exact win-rate deltas,
  discordant pair flips (`flips_won`, `flips_lost`), and exact two-sided McNemar
  binomial `p`-values.
  """
  def compare_variants(%Deck{} = base_deck, variants, gauntlet, setup, opts \\ [])
      when is_list(variants) and is_list(gauntlet) do
    base_res = playtest_deck(base_deck, gauntlet, setup, opts)
    base_by_key = Map.new(base_res.games, &{&1.key, &1})

    variant_comparisons =
      Enum.map(variants, fn {label, %Deck{} = v_deck} ->
        v_res = playtest_deck(v_deck, gauntlet, setup, opts)
        paired = compute_paired_stats(base_by_key, v_res.games)

        paired_entries =
          for vg <- v_res.games,
              bg = Map.get(base_by_key, vg.key),
              bg != nil,
              do: {bg, vg}

        delta_pp = paired_delta_pp(paired_entries)

        by_opp =
          gauntlet
          |> Enum.map(fn {opp_id, _} ->
            b_m =
              Map.get(base_res.by_opp, opp_id, %{win_pct: nil, wins: 0, losses: 0, draws: 0})

            v_m =
              Map.get(v_res.by_opp, opp_id, %{win_pct: nil, wins: 0, losses: 0, draws: 0})

            opp_paired = Enum.filter(paired_entries, fn {_bg, vg} -> vg.opp_id == opp_id end)

            {opp_id,
             %{
               base: b_m,
               variant: v_m,
               delta_pp: paired_delta_pp(opp_paired)
             }}
          end)
          |> Map.new()

        %{
          label: label,
          deck: v_deck,
          result: v_res,
          delta_pp: delta_pp,
          paired: paired,
          by_opp: by_opp
        }
      end)
      |> Enum.sort_by(fn v ->
        {if(is_nil(v.delta_pp), do: 1, else: 0), -(v.delta_pp || 0.0), v.label}
      end)

    %{
      base_deck: base_deck,
      base: base_res,
      variants: variant_comparisons
    }
  end

  @doc """
  Two-stage automated deck tuner:

    1. **Coarse Screen:** Evaluates `base_deck` and each candidate swap spec in
       `candidate_specs` (`[%{label: ..., remove: [...], add: [...]}, ...]`) on
       paired seeds using `:screen_pilot` (`:screen_pairs` per opponent).
    2. **Greedy Composition + Holdout Verification:** Combines non-conflicting
       swaps that beat `base_deck` by at least `:min_delta_pp` (default `1.0`)
       into a single tuned 60-card list, then verifies `Tuned` vs. `Base` on
       fresh unseen `:verify_seed_base` seeds using `:verify_pilot` (`:verify_pairs`).
  """
  def tune_deck(%Deck{} = base_deck, candidate_specs, gauntlet, setup, opts \\ [])
      when is_list(candidate_specs) and is_list(gauntlet) do
    pool = Keyword.get(setup, :pool)
    screen_pairs = Keyword.get(opts, :screen_pairs, 10)
    verify_pairs = Keyword.get(opts, :verify_pairs, 16)
    screen_seed = Keyword.get(opts, :screen_seed_base, 600_000)
    verify_seed = Keyword.get(opts, :verify_seed_base, 700_000)
    min_delta = Keyword.get(opts, :min_delta_pp, 1.0)
    max_swaps = Keyword.get(opts, :max_swaps, 4)

    default_pilot = %{
      name: "Heuristic",
      model: "heuristic",
      backend: :heuristic,
      client_opts: []
    }

    screen_pilot = Keyword.get(opts, :screen_pilot, default_pilot)
    screen_opp_pilot = Keyword.get(opts, :screen_opp_pilot, screen_pilot)
    verify_pilot = Keyword.get(opts, :verify_pilot, screen_pilot)
    verify_opp_pilot = Keyword.get(opts, :verify_opp_pilot, verify_pilot)
    max_conc = Keyword.get(opts, :max_concurrency, 8)
    max_turns = Keyword.get(opts, :max_turns, 60)

    {valid_variants_rev, rejected_candidates_rev} =
      Enum.reduce(candidate_specs, {[], []}, fn spec, {ok_acc, err_acc} ->
        label = Map.get(spec, :label) || Map.get(spec, :name) || "swap"

        case apply_swaps(base_deck, pool, Map.put(spec, :name, label)) do
          {:ok, v_deck} -> {[{label, v_deck, spec} | ok_acc], err_acc}
          {:error, reason} -> {ok_acc, [{label, reason} | err_acc]}
        end
      end)

    valid_variants = Enum.reverse(valid_variants_rev)
    rejected_candidates = Enum.reverse(rejected_candidates_rev)

    screen =
      compare_variants(
        base_deck,
        Enum.map(valid_variants, fn {l, d, _} -> {l, d} end),
        gauntlet,
        setup,
        pairs_per_opp: screen_pairs,
        seed_base: screen_seed,
        pilot: screen_pilot,
        opp_pilot: screen_opp_pilot,
        max_concurrency: max_conc,
        max_turns: max_turns,
        collect_card_stats?: true
      )

    spec_by_label = Map.new(valid_variants, fn {l, _d, s} -> {l, s} end)

    # Greedily compose top non-conflicting positive swaps (never apply without completed pairs)
    {tuned_deck, applied_specs, skipped_swaps_rev} =
      Enum.reduce(screen.variants, {base_deck, [], []}, fn v, {cur_deck, applied, skipped} ->
        cond do
          v.paired.paired_games == 0 ->
            {cur_deck, applied, [{v.label, :no_completed_pairs} | skipped]}

          is_nil(v.delta_pp) ->
            {cur_deck, applied, [{v.label, :no_decisive_pairs} | skipped]}

          v.delta_pp < min_delta ->
            {cur_deck, applied, [{v.label, {:below_min_delta, v.delta_pp, min_delta}} | skipped]}

          length(applied) >= max_swaps ->
            {cur_deck, applied, [{v.label, :max_swaps_reached} | skipped]}

          true ->
            spec = Map.fetch!(spec_by_label, v.label)

            case apply_swaps(cur_deck, pool, Map.put(spec, :name, "#{base_deck.name} (Tuned)")) do
              {:ok, next_deck} ->
                {next_deck, applied ++ [%{label: v.label, delta_pp: v.delta_pp, spec: spec}],
                 skipped}

              {:error, reason} ->
                {cur_deck, applied, [{v.label, reason} | skipped]}
            end
        end
      end)

    verification =
      if applied_specs != [] do
        compare_variants(
          base_deck,
          [{"Tuned (#{length(applied_specs)} swaps)", tuned_deck}],
          gauntlet,
          setup,
          pairs_per_opp: verify_pairs,
          seed_base: verify_seed,
          pilot: verify_pilot,
          opp_pilot: verify_opp_pilot,
          max_concurrency: max_conc,
          max_turns: max_turns,
          collect_card_stats?: true
        )
      else
        nil
      end

    %{
      base_deck: base_deck,
      tuned_deck: tuned_deck,
      applied_swaps: applied_specs,
      rejected_candidates: rejected_candidates,
      skipped_swaps: Enum.reverse(skipped_swaps_rev),
      screen: screen,
      verification: verification
    }
  end

  @doc """
  Computes 17Lands-style per-card win-rate attribution across a list of playtest
  game records:
    * `oh_n`, `oh_wr` — Opening-Hand count & win rate
    * `gih_n`, `gih_wr` — Games-In-Hand count & win rate
    * `gnd_n`, `gnd_wr` — Games-Not-Drawn count & win rate
    * `iwd` — Improvement When Drawn (`gih_wr - gnd_wr`, in percentage points)
    * `played_pct` — fraction of drawn games where the card hit stack/battlefield
    * `avg_first_turn` — average earliest turn seen on stack or battlefield
  """
  def card_impact_report(%Deck{} = deck, games) when is_list(games) do
    decisive = Enum.filter(games, &(&1.outcome in [:win, :loss]))
    card_counts = Map.new(deck.cards, &{&1.card, &1.count})

    deck.cards
    |> Enum.map(& &1.card)
    |> Enum.uniq()
    |> Enum.map(fn card_name ->
      {oh_w, oh_n, gih_w, gih_n, gnd_w, gnd_n, pl_n, turn_sum, turn_n} =
        Enum.reduce(decisive, {0, 0, 0, 0, 0, 0, 0, 0, 0}, fn g,
                                                              {ow, on, gw, gn, nw, nn, pn, ts, tn} ->
          won = if g.outcome == :win, do: 1, else: 0
          in_oh = MapSet.member?(g.oh_cards, card_name)
          in_gih = MapSet.member?(g.gih_cards, card_name)
          played_turn = Map.get(g.played_turns, card_name)

          {
            ow + if(in_oh, do: won, else: 0),
            on + if(in_oh, do: 1, else: 0),
            gw + if(in_gih, do: won, else: 0),
            gn + if(in_gih, do: 1, else: 0),
            nw + if(not in_gih, do: won, else: 0),
            nn + if(not in_gih, do: 1, else: 0),
            pn + if(played_turn != nil, do: 1, else: 0),
            ts + (played_turn || 0),
            tn + if(played_turn != nil, do: 1, else: 0)
          }
        end)

      gih_wr = pct(gih_w, gih_n)
      gnd_wr = pct(gnd_w, gnd_n)
      oh_wr = pct(oh_w, oh_n)

      iwd =
        if is_number(gih_wr) and is_number(gnd_wr),
          do: Float.round(gih_wr - gnd_wr, 1),
          else: nil

      %{
        card: card_name,
        copies: Map.get(card_counts, card_name, 0),
        oh_n: oh_n,
        oh_wr: oh_wr,
        gih_n: gih_n,
        gih_wr: gih_wr,
        gnd_n: gnd_n,
        gnd_wr: gnd_wr,
        iwd: iwd,
        played_pct: pct(pl_n, gih_n),
        avg_first_turn: if(turn_n > 0, do: Float.round(turn_sum / turn_n, 1), else: nil)
      }
    end)
    |> Enum.sort_by(fn row ->
      {
        if(is_nil(row.iwd), do: 1, else: 0),
        -(row.iwd || 0.0),
        if(is_nil(row.gih_wr), do: 1, else: 0),
        -(row.gih_wr || 0.0),
        row.card
      }
    end)
  end

  @doc "Formats a paired variant comparison table as readable text."
  def format_comparison(%{base_deck: base_deck, base: base, variants: variants}) do
    base_failed = Map.get(base, :failed_games, 0)

    header =
      "=== DeckLab Paired Comparison: #{base_deck.name} ===\n" <>
        "  Base: #{base.wins}-#{base.losses}-#{base.draws} (#{format_pct(base.win_pct)}) | " <>
        "mull=#{format_pct(base.mull_rate)} | screw=#{format_pct(base.screw_rate)} | " <>
        "avg_t=#{format_num(base.avg_turns)} | failed=#{base_failed} | #{base.elapsed_s}s\n"

    rows =
      Enum.map_join(variants, "\n", fn v ->
        p_str = :io_lib.format("~.4f", [v.paired.mcnemar_p]) |> IO.iodata_to_binary()
        v_failed = Map.get(v.result, :failed_games, 0)

        "  #{String.pad_trailing(v.label, 34)} | #{v.result.wins}-#{v.result.losses}-#{v.result.draws} " <>
          "(#{format_pct(v.result.win_pct)}, #{format_delta_pp(v.delta_pp)}) | " <>
          "flips +#{v.paired.flips_won}/-#{v.paired.flips_lost} (#{v.paired.paired_games} pairs, p=#{p_str}) | " <>
          "mull=#{format_pct(v.result.mull_rate)} | screw=#{format_pct(v.result.screw_rate)} | failed=#{v_failed}"
      end)

    failure_lines =
      ([{"Base", Map.get(base, :failures, [])}] ++
         Enum.map(variants, fn v -> {v.label, Map.get(v.result, :failures, [])} end))
      |> Enum.flat_map(fn {tag, fs} ->
        Enum.map(fs, fn f -> "  FAILED [#{tag}] #{f.game_id} [#{f.status}]: #{f.reason}" end)
      end)

    case failure_lines do
      [] -> header <> rows
      lines -> header <> rows <> "\n" <> Enum.join(lines, "\n")
    end
  end

  @doc "Formats a 17Lands-style per-card impact table (OH WR / GIH WR / IWD)."
  def format_card_report(card_stats, opts \\ []) when is_list(card_stats) do
    min_gih = Keyword.get(opts, :min_gih, 1)

    header =
      "Card                              | Qty | GIH N | GIH WR | GND WR |   IWD   | OH WR  | Play% | AvgT\n" <>
        String.duplicate("-", 98)

    rows =
      card_stats
      |> Enum.filter(&(&1.gih_n >= min_gih))
      |> Enum.map_join("\n", fn r ->
        iwd_s =
          if is_number(r.iwd) do
            sign = if r.iwd >= 0, do: "+", else: ""
            "#{sign}#{:io_lib.format("~.1f", [r.iwd])}pp"
          else
            "   n/a "
          end

        avg_t = if r.avg_first_turn, do: "#{r.avg_first_turn}", else: "n/a"

        "#{String.pad_trailing(r.card, 33)} | #{String.pad_leading(to_string(r.copies), 3)} | " <>
          "#{String.pad_leading(to_string(r.gih_n), 5)} | " <>
          "#{String.pad_leading(format_pct(r.gih_wr), 6)} | " <>
          "#{String.pad_leading(format_pct(r.gnd_wr), 6)} | " <>
          "#{String.pad_leading(iwd_s, 7)} | " <>
          "#{String.pad_leading(format_pct(r.oh_wr), 6)} | " <>
          "#{String.pad_leading(format_pct(r.played_pct), 5)} | #{avg_t}"
      end)

    header <> "\n" <> rows
  end

  @doc """
  Exact two-sided McNemar binomial p-value for `flips_won` vs `flips_lost`
  discordant paired game outcomes.
  """
  @spec mcnemar_exact_p(non_neg_integer(), non_neg_integer()) :: float()
  def mcnemar_exact_p(flips_won, flips_lost) do
    n = flips_won + flips_lost

    if n == 0 do
      1.0
    else
      k = min(flips_won, flips_lost)
      log_half_n = -n * :math.log(2.0)

      tail =
        Enum.reduce(0..k, 0.0, fn i, acc ->
          log_p = log_choose(n, i) + log_half_n
          acc + :math.exp(log_p)
        end)

      min(1.0, 2.0 * tail)
    end
  end

  # --- Internal Game Execution & Telemetry Extraction ---

  defp run_playtest_game(deck, job, setup, pilot, opp_pilot, max_turns, collect_cards?) do
    {d1, d2, p1, p2, my_seat} =
      if job.seat_swap do
        {job.opp_deck, deck, opp_pilot, pilot, "seat2"}
      else
        {deck, job.opp_deck, pilot, opp_pilot, "seat1"}
      end

    play_opts =
      [
        id: "decklab-#{job.opp_id}-p#{job.pair_idx}-#{my_seat}",
        matchup_id: job.opp_id,
        seed: job.seed,
        max_turns: max_turns,
        seat1_backend: p1.backend,
        seat1_name: p1.name,
        seat1_model: p1.model,
        seat1_client_opts: Map.get(p1, :client_opts, []),
        seat2_backend: p2.backend,
        seat2_name: p2.name,
        seat2_model: p2.model,
        seat2_client_opts: Map.get(p2, :client_opts, [])
      ] ++ setup

    if collect_cards? do
      case PremeAgents.record(d1, d2, play_opts) do
        {:ok, replay} ->
          res = replay.result
          outcome = classify_outcome(res.winner_player_id, my_seat)
          tel = extract_telemetry(replay, my_seat)
          s1_fb = get_in(res.seat_stats, ["seat1", :fallbacks]) || 0
          s2_fb = get_in(res.seat_stats, ["seat2", :fallbacks]) || 0

          {:ok,
           %{
             key: job.key,
             opp_id: job.opp_id,
             seed: job.seed,
             my_seat: my_seat,
             outcome: outcome,
             turn_count: res.turn_count,
             ended_reason: res.ended_reason,
             fallbacks: s1_fb + s2_fb,
             my_fallbacks: get_in(res.seat_stats, [my_seat, :fallbacks]) || 0,
             substitutions: Map.get(res, :substitutions, 0),
             findings_count: Map.get(res, :findings_count, 0),
             mulligans: tel.mulligans,
             screwed?: tel.screwed?,
             flooded?: tel.flooded?,
             oh_cards: tel.oh_cards,
             gih_cards: tel.gih_cards,
             played_turns: tel.played_turns
           }}

        {:error, reason} ->
          {:error, reason}
      end
    else
      case PremeAgents.play(d1, d2, play_opts) do
        {:ok, res} ->
          s1_fb = get_in(res.seat_stats, ["seat1", :fallbacks]) || 0
          s2_fb = get_in(res.seat_stats, ["seat2", :fallbacks]) || 0

          {:ok,
           %{
             key: job.key,
             opp_id: job.opp_id,
             seed: job.seed,
             my_seat: my_seat,
             outcome: classify_outcome(res.winner_player_id, my_seat),
             turn_count: res.turn_count,
             ended_reason: res.ended_reason,
             fallbacks: s1_fb + s2_fb,
             my_fallbacks: get_in(res.seat_stats, [my_seat, :fallbacks]) || 0,
             substitutions: Map.get(res, :substitutions, 0),
             findings_count: Map.get(res, :findings_count, 0),
             mulligans: 0,
             screwed?: false,
             flooded?: false,
             oh_cards: MapSet.new(),
             gih_cards: MapSet.new(),
             played_turns: %{}
           }}

        {:error, reason} ->
          {:error, reason}
      end
    end
  end

  defp extract_telemetry(replay, seat_id) do
    beats = Map.get(replay, :beats, [])

    init = %{
      oh_captured?: false,
      oh_cards: MapSet.new(),
      gih_cards: MapSet.new(),
      played_turns: %{},
      mull_decisions: 0,
      max_lands_t4: 0,
      reached_t4?: false,
      max_lands_t7: 0,
      reached_t7?: false
    }

    st =
      Enum.reduce(beats, init, fn beat, acc ->
        proj = Map.get(beat, :projection) || %{}
        turn = Map.get(beat, :turn) || Map.get(proj, :turn_number, 0)
        phase = Map.get(beat, :phase) || Map.get(proj, :phase)
        dec = Map.get(beat, :decision)

        acc =
          if is_map(dec) and Map.get(dec, :player_id) == seat_id and
               Map.get(dec, :kind) == :mulligan do
            %{acc | mull_decisions: acc.mull_decisions + 1}
          else
            acc
          end

        players = Map.get(proj, :players) || %{}
        me = Map.get(players, seat_id) || %{}
        hand_objs = Map.get(me, :hand) || []
        gy_objs = Map.get(me, :graveyard) || []

        bf_mine =
          (Map.get(proj, :battlefield) || [])
          |> Enum.filter(&(Map.get(&1, :controller_id) == seat_id))

        stack_mine =
          (Map.get(proj, :stack) || [])
          |> Enum.filter(&(Map.get(&1, :controller_id) == seat_id))

        # Capture kept Opening Hand on the first non-pregame beat (turn >= 1)
        acc =
          if not acc.oh_captured? and turn >= 1 and phase != :pregame do
            oh =
              hand_objs |> Enum.map(&Map.get(&1, :name)) |> Enum.reject(&is_nil/1) |> MapSet.new()

            %{acc | oh_captured?: true, oh_cards: oh}
          else
            acc
          end

        # Only count post-mulligan cards in GIH so mulliganed-away hands aren't misattributed
        acc =
          if acc.oh_captured? do
            seen_now =
              (hand_objs ++ bf_mine ++ stack_mine ++ gy_objs)
              |> Enum.map(&Map.get(&1, :name))
              |> Enum.reject(&is_nil/1)

            gih2 = Enum.reduce(seen_now, acc.gih_cards, &MapSet.put(&2, &1))

            played_now =
              (bf_mine ++ stack_mine)
              |> Enum.reject(&Map.get(&1, :token?, false))
              |> Enum.map(&Map.get(&1, :name))
              |> Enum.reject(&is_nil/1)

            pt2 =
              Enum.reduce(played_now, acc.played_turns, fn name, m ->
                Map.update(m, name, turn, &min(&1, turn))
              end)

            lands_now =
              Enum.count(bf_mine, fn obj -> :land in (Map.get(obj, :types) || []) end)

            acc
            |> Map.put(:gih_cards, gih2)
            |> Map.put(:played_turns, pt2)
            |> then(fn a ->
              # Preme turn_number increments each player's turn (turn 8 = each player's 4th turn)
              if turn <= 8 do
                %{
                  a
                  | reached_t4?: a.reached_t4? or turn == 8,
                    max_lands_t4: max(a.max_lands_t4, lands_now)
                }
              else
                a
              end
            end)
            |> then(fn a ->
              # Turn 14 = each player's 7th turn
              if turn <= 14 do
                %{
                  a
                  | reached_t7?: a.reached_t7? or turn == 14,
                    max_lands_t7: max(a.max_lands_t7, lands_now)
                }
              else
                a
              end
            end)
          else
            acc
          end

        acc
      end)

    %{
      mulligans: max(st.mull_decisions - 1, 0),
      screwed?: st.reached_t4? and st.max_lands_t4 <= 2,
      flooded?: st.reached_t7? and st.max_lands_t7 >= 7,
      oh_cards: st.oh_cards,
      gih_cards: st.gih_cards,
      played_turns: st.played_turns
    }
  end

  defp summarize_games(deck, games, scheduled_games, failures, elapsed_s) do
    wins = Enum.count(games, &(&1.outcome == :win))
    losses = Enum.count(games, &(&1.outcome == :loss))
    draws = Enum.count(games, &(&1.outcome == :draw))
    n = length(games)

    by_opp =
      games
      |> Enum.group_by(& &1.opp_id)
      |> Map.new(fn {oid, gs} ->
        w = Enum.count(gs, &(&1.outcome == :win))
        l = Enum.count(gs, &(&1.outcome == :loss))
        d = Enum.count(gs, &(&1.outcome == :draw))
        {oid, %{wins: w, losses: l, draws: d, win_pct: pct(w, w + l)}}
      end)

    mull_games = Enum.count(games, &(&1.mulligans > 0))
    screw_games = Enum.count(games, & &1.screwed?)
    flood_games = Enum.count(games, & &1.flooded?)

    avg_turns =
      if n > 0, do: Float.round(Enum.sum(Enum.map(games, & &1.turn_count)) / n, 1), else: nil

    fallbacks = Enum.sum(Enum.map(games, & &1.fallbacks))
    substitutions = Enum.sum(Enum.map(games, & &1.substitutions))
    findings = Enum.sum(Enum.map(games, & &1.findings_count))

    %{
      deck_name: deck.name,
      scheduled_games: scheduled_games,
      total_games: n,
      failed_games: length(failures),
      failures: failures,
      wins: wins,
      losses: losses,
      draws: draws,
      win_pct: pct(wins, wins + losses),
      mull_rate: pct(mull_games, n),
      screw_rate: pct(screw_games, n),
      flood_rate: pct(flood_games, n),
      avg_turns: avg_turns,
      fallbacks: fallbacks,
      substitutions: substitutions,
      findings: findings,
      elapsed_s: elapsed_s,
      by_opp: by_opp,
      games: games
    }
  end

  defp compute_paired_stats(base_by_key, var_games) do
    {fw, fl, same} =
      Enum.reduce(var_games, {0, 0, 0}, fn vg, {w, l, s} ->
        case Map.get(base_by_key, vg.key) do
          nil ->
            {w, l, s}

          bg ->
            cond do
              vg.outcome == :win and bg.outcome == :loss -> {w + 1, l, s}
              vg.outcome == :loss and bg.outcome == :win -> {w, l + 1, s}
              true -> {w, l, s + 1}
            end
        end
      end)

    %{
      paired_games: fw + fl + same,
      flips_won: fw,
      flips_lost: fl,
      unchanged: same,
      mcnemar_p: Float.round(mcnemar_exact_p(fw, fl), 5)
    }
  end

  defp classify_outcome(winner_pid, my_seat) do
    cond do
      winner_pid == my_seat -> :win
      winner_pid in ["seat1", "seat2"] -> :loss
      true -> :draw
    end
  end

  defp paired_delta_pp([]), do: nil

  defp paired_delta_pp(paired_entries) do
    b_w = Enum.count(paired_entries, fn {bg, _vg} -> bg.outcome == :win end)
    b_l = Enum.count(paired_entries, fn {bg, _vg} -> bg.outcome == :loss end)
    v_w = Enum.count(paired_entries, fn {_bg, vg} -> vg.outcome == :win end)
    v_l = Enum.count(paired_entries, fn {_bg, vg} -> vg.outcome == :loss end)

    case {pct(b_w, b_w + b_l), pct(v_w, v_w + v_l)} do
      {b_wr, v_wr} when is_number(b_wr) and is_number(v_wr) ->
        Float.round(v_wr - b_wr, 2)

      _ ->
        nil
    end
  end

  defp format_pct(nil), do: "n/a"
  defp format_pct(val), do: "#{val}%"

  defp format_delta_pp(nil), do: "n/a"

  defp format_delta_pp(val) do
    sign = if val >= 0, do: "+", else: ""
    "#{sign}#{val} pp"
  end

  defp format_num(nil), do: "n/a"
  defp format_num(val), do: "#{val}"

  defp pct(_num, 0), do: nil
  defp pct(num, den), do: Float.round(100.0 * num / den, 1)

  defp log_choose(n, k) when k < 0 or k > n, do: -1.0e9
  defp log_choose(_n, 0), do: 0.0
  defp log_choose(n, n), do: 0.0

  defp log_choose(n, k) do
    k = min(k, n - k)

    Enum.reduce(1..k, 0.0, fn i, acc ->
      acc + :math.log(n - k + i) - :math.log(i)
    end)
  end

  defp slugify(str) do
    str
    |> String.downcase()
    |> String.replace(~r/[^a-z0-9]+/, "-")
    |> String.trim("-")
  end
end

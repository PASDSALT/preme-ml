defmodule Mix.Tasks.PremeMl.Playtest do
  @shortdoc "Run local paired-seed deck playtesting, card-impact analysis, and A/B swap comparisons"
  @moduledoc """
  Runs local automated MTG playtesting and A/B card-swap evaluation powered by
  `PremeMl.DeckLab` and `Preme.Engine` at `$0` API cost.

  ## Examples

      # Quick offline smoke test on PREME Agents' built-in synthetic demo decks
      mix preme_ml.playtest --demo --pairs 4

      # Evaluate a deck + 17Lands-style per-card GIH WR / IWD report against a gauntlet
      mix preme_ml.playtest \\
        --deck ../preme_tv/priv/decks/classics/2004-uw-control.yaml \\
        --against ../preme_tv/priv/decks/classics/2004-affinity.yaml \\
        --pilot axon --model models/axon_v3.etf \\
        --pairs 20 --card-report

      # Compare paired-seed card swaps (A/B sideboard / maindeck tuning)
      mix preme_ml.playtest \\
        --deck my_deck.yaml \\
        --against opp1.yaml --against opp2.yaml \\
        --swap "Trygon Predator:2,Quench:2 -> Acidic Slime:2,Rancor:2" \\
        --pilot entity --model models/entity_st_l.etf \\
        --pairs 16 --card-report

  ## Options

    * `--demo` — run on `PremeAgents.Demo.setup()` (no card store required)
    * `--deck PATH` — base decklist (`.yaml` or MTGO `.txt`)
    * `--against PATH` — opponent decklist (repeatable)
    * `--swap SPEC` — candidate swap in `"RemoveA:2,RemoveB:1 -> AddC:3"` syntax (repeatable)
    * `--pilot KIND` — `heuristic` (default), `scholar`, `axon`, or `entity`
    * `--model PATH` — saved `.etf` model path for `scholar`/`axon`/`entity` pilots
    * `--preme-root PATH` — path to PREME checkout (defaults to `PREME_ROOT` or `../preme`)
    * `--pairs N` — mirror pairs per opponent (2 games/pair, default `10`)
    * `--seed N` — deterministic RNG base seed (default `500000`)
    * `--concurrency N` — parallel BEAM workers (default `8`)
    * `--max-turns N` — turn cap per game (default `60`)
    * `--card-report` — print 17Lands-style OH WR / GIH WR / IWD per-card table
  """

  use Mix.Task

  alias PremeAgents.Decks
  alias PremeMl.{AxonBot, BumblebeeBot, DeckLab, EntityBot, ScholarBot}

  @impl Mix.Task
  def run(argv) do
    Mix.Task.run("app.start")

    {opts, _args, invalid} =
      OptionParser.parse(argv,
        strict: [
          demo: :boolean,
          deck: :string,
          against: :keep,
          swap: :keep,
          pilot: :string,
          model: :string,
          preme_root: :string,
          pairs: :integer,
          seed: :integer,
          concurrency: :integer,
          max_turns: :integer,
          card_report: :boolean
        ]
      )

    if invalid != [] do
      Mix.raise("Invalid options: #{inspect(invalid)}")
    end

    pairs = Keyword.get(opts, :pairs, 10)
    seed = Keyword.get(opts, :seed, 500_000)
    conc = Keyword.get(opts, :concurrency, 8)
    max_turns = Keyword.get(opts, :max_turns, 60)
    card_report? = Keyword.get(opts, :card_report, false)
    pilot = build_pilot(Keyword.get(opts, :pilot, "heuristic"), Keyword.get(opts, :model))

    {base_deck, gauntlet, setup} =
      if Keyword.get(opts, :demo, false) do
        {d1, d2, setup} = PremeAgents.Demo.setup()
        {d1, [{"demo-opponent", d2}], setup}
      else
        deck_path =
          Keyword.get(opts, :deck) || Mix.raise("--deck PATH is required (or pass --demo)")

        opp_paths = Keyword.get_values(opts, :against)
        if opp_paths == [], do: Mix.raise("At least one --against PATH is required")

        preme_root =
          Keyword.get(opts, :preme_root) ||
            System.get_env("PREME_ROOT") ||
            Path.expand("../preme", File.cwd!())

        {:ok, store} = Preme.CardLoader.load_default(Path.expand(preme_root))
        pool = Preme.Deck.Pool.from_supported(store)
        {:ok, base} = Decks.resolve_file(Path.expand(deck_path), pool)

        opps =
          Enum.map(opp_paths, fn p ->
            {:ok, od} = Decks.resolve_file(Path.expand(p), pool)
            {od.id, od}
          end)

        {base, opps, [card_store: store, pool: pool]}
      end

    swaps = Keyword.get_values(opts, :swap)
    pool = Keyword.get(setup, :pool)

    if swaps == [] do
      res =
        DeckLab.playtest_deck(base_deck, gauntlet, setup,
          pairs_per_opp: pairs,
          seed_base: seed,
          max_concurrency: conc,
          max_turns: max_turns,
          pilot: pilot,
          collect_card_stats?: true
        )

      Mix.shell().info(
        "\n=== DeckLab Playtest: #{base_deck.name} (#{pilot.name}) ===\n" <>
          "  Record: #{res.wins}-#{res.losses}-#{res.draws} (#{fmt_pct(res.win_pct)}) | " <>
          "mull=#{fmt_pct(res.mull_rate)} | screw=#{fmt_pct(res.screw_rate)} | flood=#{fmt_pct(res.flood_rate)} | " <>
          "avg_turns=#{res.avg_turns || "n/a"} | #{res.elapsed_s}s | fb=#{res.fallbacks} | " <>
          "sub=#{res.substitutions} | failed=#{res.failed_games}/#{res.scheduled_games}"
      )

      for f <- res.failures do
        Mix.shell().info("  FAILED #{f.game_id} [#{f.status}]: #{f.reason}")
      end

      for {oid, m} <- Enum.sort_by(res.by_opp, &elem(&1, 0)) do
        Mix.shell().info(
          "    vs #{String.pad_trailing(oid, 30)} | #{m.wins}-#{m.losses}-#{m.draws} (#{fmt_pct(m.win_pct)})"
        )
      end

      if card_report? do
        Mix.shell().info("\n" <> DeckLab.format_card_report(res.card_stats))
      end
    else
      variants =
        swaps
        |> Enum.with_index(1)
        |> Enum.map(fn {raw_spec, idx} ->
          {rem_list, add_list} = parse_swap_spec!(raw_spec)
          label = "Swap ##{idx}: #{raw_spec}"

          case DeckLab.apply_swaps(base_deck, pool, remove: rem_list, add: add_list, name: label) do
            {:ok, v_deck} ->
              {label, v_deck}

            {:error, reason} ->
              Mix.raise("Invalid --swap #{inspect(raw_spec)}: #{inspect(reason)}")
          end
        end)

      cmp =
        DeckLab.compare_variants(base_deck, variants, gauntlet, setup,
          pairs_per_opp: pairs,
          seed_base: seed,
          max_concurrency: conc,
          max_turns: max_turns,
          pilot: pilot,
          collect_card_stats?: true
        )

      Mix.shell().info("\n" <> DeckLab.format_comparison(cmp))

      if card_report? do
        Mix.shell().info("\n--- Base Deck Card Impact Report ---")
        Mix.shell().info(DeckLab.format_card_report(cmp.base.card_stats))
      end
    end
  end

  defp fmt_pct(nil), do: "n/a"
  defp fmt_pct(v), do: "#{v}%"

  defp parse_swap_spec!(str) do
    case String.split(str, "->", parts: 2) do
      [rem_s, add_s] -> {parse_card_list!(rem_s), parse_card_list!(add_s)}
      _ -> Mix.raise("Expected --swap format \"Card A:2 -> Card B:2\", got: #{inspect(str)}")
    end
  end

  defp parse_card_list!(str) do
    str
    |> String.split(",", trim: true)
    |> Enum.map(&String.trim/1)
    |> Enum.reject(&(&1 == ""))
    |> Enum.map(fn item ->
      case String.split(item, ":", parts: 2) do
        [name, cnt_s] ->
          {String.trim(name), String.to_integer(String.trim(cnt_s))}

        _ ->
          Mix.raise("Expected \"Card Name:Count\" in swap item, got: #{inspect(item)}")
      end
    end)
  end

  defp build_pilot("heuristic", _model_path) do
    %{name: "Heuristic", model: "heuristic", backend: :heuristic, client_opts: []}
  end

  defp build_pilot("scholar", model_path) do
    path = model_path || Mix.raise("--model PATH required for --pilot scholar")
    bundle = ScholarBot.load!(path)

    %{
      name: "Scholar",
      model: "preme-ml/scholar",
      backend: :local,
      client_opts: [local_scorer: ScholarBot.scorer(bundle)]
    }
  end

  defp build_pilot("axon", model_path) do
    path = model_path || Mix.raise("--model PATH required for --pilot axon")
    rt = path |> AxonBot.load!() |> AxonBot.compile_runtime()

    %{
      name: "Axon",
      model: "preme-ml/axon",
      backend: :local,
      client_opts: [local_scorer: AxonBot.scorer(rt)]
    }
  end

  defp build_pilot("entity", model_path) do
    path = model_path || Mix.raise("--model PATH required for --pilot entity")
    enc = BumblebeeBot.load_encoder(batch_size: 32, sequence_length: 80)
    rt = path |> EntityBot.load!() |> EntityBot.compile_runtime(enc)

    %{
      name: "EntityBot",
      model: "preme-ml/entity",
      backend: :local,
      client_opts: [local_scorer: EntityBot.scorer(rt)]
    }
  end

  defp build_pilot(other, _),
    do:
      Mix.raise("Unsupported --pilot #{inspect(other)} (expected heuristic|scholar|axon|entity)")
end

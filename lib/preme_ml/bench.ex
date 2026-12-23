defmodule PremeMl.Bench do
  @moduledoc """
  Mirror-paired arena for evaluating Elixir ML bots head-to-head against
  `Heuristic`, other ML bots, and `Jev v18` across all 14 matchups (7 Classics,
  4 Unseen Foundations, 3 Cross-Era) — with optional lossless `.json.gz` replay
  recording ready for PREME TV.
  """

  alias Preme.Playtest.Reproducer
  alias PremeAgents.Replay
  alias PremeMl.RunLedger

  defp default_preme_root do
    System.get_env("PREME_ROOT") || Path.expand("../preme", File.cwd!())
  end

  defp default_decks_root do
    System.get_env("PREME_DECKS_ROOT") || Path.expand("../preme_tv/priv/decks", File.cwd!())
  end

  @classics [
    {"1998-draw-go-vs-white-weenie", "classics/1998-white-weenie.yaml",
     "classics/1998-draw-go.yaml"},
    {"2004-affinity-vs-uw-control", "classics/2004-affinity.yaml",
     "classics/2004-uw-control.yaml"},
    {"2006-pt-honolulu-zoo-vs-orzhov", "classics/2006-zoo.yaml", "classics/2006-orzhov.yaml"},
    {"2009-jund-vs-uw-control", "classics/2009-jund.yaml", "classics/2009-uw-control.yaml"},
    {"2015-jeskai-vs-abzan", "classics/2015-jeskai-tempo.yaml",
     "classics/2015-abzan-midrange.yaml"},
    {"classic-goblins-vs-elves", "classics/classic-goblins.yaml", "classics/classic-elves.yaml"},
    {"pauper-terror-vs-burn", "classics/pauper-mono-u-terror.yaml",
     "classics/pauper-fireblast-burn.yaml"}
  ]

  @unseen [
    {"unseen-cats-vs-red-aggro", "mono-white-cats.yaml", "mono-red-aggro.yaml"},
    {"unseen-elves-vs-reanimator", "mono-green-elves.yaml", "dimir-reanimator.yaml"},
    {"unseen-reanimator-vs-tempo", "dimir-reanimator.yaml", "mono-blue-tempo.yaml"},
    {"unseen-tempo-vs-red-aggro", "mono-blue-tempo.yaml", "mono-red-aggro.yaml"}
  ]

  @cross [
    {"cross-affinity-vs-burn", "classics/2004-affinity.yaml",
     "classics/pauper-fireblast-burn.yaml"},
    {"cross-jeskai-vs-uw09", "classics/2015-jeskai-tempo.yaml", "classics/2009-uw-control.yaml"},
    {"cross-jund-vs-abzan", "classics/2009-jund.yaml", "classics/2015-abzan-midrange.yaml"}
  ]

  def matchups(:classics), do: @classics
  def matchups(:unseen), do: @unseen
  def matchups(:cross), do: @cross
  def matchups(:all11), do: @classics ++ @unseen
  def matchups(:all14), do: @classics ++ @unseen ++ @cross

  @doc """
  Loads card store, card pool, and parsed decks once for a suite so hundreds of
  games run with zero repeated card-load overhead.
  """
  def load_suite(suite \\ :all11, opts \\ []) do
    preme_root = Keyword.get_lazy(opts, :preme_root, &default_preme_root/0)
    decks_root = Keyword.get_lazy(opts, :decks_root, &default_decks_root/0)
    ms = matchups(suite)
    {first_id, d1_rel, d2_rel} = hd(ms)

    {:ok, {d1, d2, setup}} =
      PremeAgents.load(
        preme_root,
        Path.join(decks_root, d1_rel),
        Path.join(decks_root, d2_rel)
      )

    pool = Keyword.fetch!(setup, :pool)
    deck_cache = %{d1_rel => d1, d2_rel => d2}

    {loaded_ms, _cache} =
      Enum.map_reduce(ms, deck_cache, fn {id, r1, r2}, cache ->
        {deck1, cache} = load_deck_cached(cache, r1, pool, decks_root)
        {deck2, cache} = load_deck_cached(cache, r2, pool, decks_root)
        {{id, deck1, deck2}, cache}
      end)

    _ = first_id
    {loaded_ms, setup}
  end

  defp load_deck_cached(cache, rel, pool, decks_root) do
    case Map.fetch(cache, rel) do
      {:ok, d} ->
        {d, cache}

      :error ->
        {:ok, d} = PremeAgents.Decks.resolve_file(Path.join(decks_root, rel), pool)
        {d, Map.put(cache, rel, d)}
    end
  end

  @doc """
  Runs a mirror-paired match series comparing Profile A (`prof_a`) vs Profile B
  (`prof_b`) across all matchups in `loaded_ms`.

  `prof_a` / `prof_b` maps:
    `%{name: "Teacher", model: "local", backend: :local | :heuristic | :jev, client_opts: [...]}`

  Options:
    * `:pairs_per_matchup` — mirror pairs per matchup (one game per deal for identical profiles, two otherwise)
    * `:seed_base` — deterministic seed base (default `1_600_000`, matching Sprint 2 Heuristic anchor!)
    * `:max_concurrency` — parallel BEAM workers (default `8`)
    * `:record_dir` — if set, saves `.json.gz` replays, `results.jsonl` and private v4 bundles for every game with a ledger
    * `:max_turns` — turn limit (default `60`)
  """
  def run_series(loaded_ms, setup, prof_a, prof_b, opts \\ []) do
    pairs = Keyword.get(opts, :pairs_per_matchup, 2)
    seed_base = Keyword.get(opts, :seed_base, 1_600_000)
    max_conc = Keyword.get(opts, :max_concurrency, 8)
    record_dir = Keyword.get(opts, :record_dir)
    fixture? = Keyword.get(opts, :fixture?, false)

    ledger_dir =
      Keyword.get(opts, :ledger_dir, if(record_dir, do: Path.join(record_dir, "ledger")))

    resume? = Keyword.get(opts, :resume?, false)
    max_turns = Keyword.get(opts, :max_turns, 60)
    game_timeout_ms = Keyword.get(opts, :game_timeout_ms, 240_000)

    if record_dir do
      File.mkdir_p!(Path.join(record_dir, "replays"))
    end

    jobs =
      build_jobs(loaded_ms, pairs, seed_base) |> Enum.reject(&(&1.swap? and prof_a == prof_b))

    t0 = System.monotonic_time(:millisecond)
    done_counter = :counters.new(1, [:atomics])
    total_jobs = length(jobs)

    existing_ok_fn =
      if record_dir do
        fn job ->
          path = Path.join([record_dir, "replays", "#{job.game_id}.json.gz"])

          if File.exists?(path) do
            case Replay.load(path) do
              {:ok, cached} ->
                load =
                  if fixture?,
                    do: &PremeMl.RecordingGate.load_fixture/1,
                    else: &PremeMl.RecordingGate.load/1

                cert_err =
                  case load.(path) do
                    {:ok, _} -> nil
                    {:error, reason} -> inspect(reason)
                  end

                {s1, s2} = if job.swap?, do: {prof_b, prof_a}, else: {prof_a, prof_b}

                diag_summary = %{
                  substitutions: Map.get(cached.result, :substitutions, 0),
                  findings_count: Map.get(cached.result, :findings_count, 0),
                  certification_error: cert_err
                }

                {:ok, build_result_row(job, s1, s2, cached.result, 0, diag_summary)}

              {:error, reason} ->
                IO.puts(
                  "    [WARN] Ignoring unreadable cached replay #{path}: #{inspect(reason)}"
                )

                :miss
            end
          else
            :miss
          end
        end
      else
        nil
      end

    ledger_out =
      RunLedger.run_pool(
        jobs,
        fn job, _attempt_id ->
          run_one(job, setup, prof_a, prof_b, record_dir, ledger_dir, max_turns, fixture?)
        end,
        ledger_dir: ledger_dir,
        resume?: resume?,
        existing_ok_fn: existing_ok_fn,
        serialize_result: & &1,
        deserialize_result: &decode_cached_result/1,
        max_concurrency: max_conc,
        timeout_ms: game_timeout_ms,
        run_meta: %{
          name_a: prof_a.name,
          name_b: prof_b.name,
          model_a: prof_a.model,
          model_b: prof_b.model,
          pairs_per_matchup: pairs,
          seed_base: seed_base,
          max_turns: max_turns,
          git_rev: RunLedger.git_revision()
        },
        on_event: fn ev ->
          :counters.add(done_counter, 1, 1)
          n = :counters.get(done_counter, 1)

          case ev.status do
            :ok ->
              if rem(n, 11) == 0 do
                IO.puts("    [#{prof_a.name} vs #{prof_b.name}] #{n}/#{total_jobs} games done...")
              end

            status ->
              IO.puts(
                "    [WARN] #{ev.game_id} (attempt #{ev.attempt_id}) #{status}: #{ev.reason}"
              )
          end
        end
      )

    results = ledger_out.results
    elapsed_ms = System.monotonic_time(:millisecond) - t0

    if record_dir do
      jsonl =
        results
        |> Enum.sort_by(&{&1.matchup_id, &1.game_num})
        |> Enum.map_join("\n", &Jason.encode!/1)

      File.write!(Path.join(record_dir, "results.jsonl"), jsonl <> "\n")
    end

    summarize(results, prof_a.name, prof_b.name, elapsed_ms, total_jobs, ledger_out.failures)
    |> Map.put(:ledger, ledger_out.summary)
  end

  @doc """
  Builds the mirror-paired job schedule for `loaded_ms` (`pairs` deals per matchup,
  2 seat-swapped games per deal sharing `matchup_id` and `seed`).
  """
  def build_jobs(loaded_ms, pairs \\ 2, seed_base \\ 1_600_000) do
    loaded_ms
    |> Enum.with_index()
    |> Enum.flat_map(fn {{m_id, deck1, deck2}, m_idx} ->
      for pair_idx <- 1..pairs, seat_swap <- [false, true] do
        seed = seed_base + m_idx * 1000 + pair_idx
        g_num = (pair_idx - 1) * 2 + if(seat_swap, do: 2, else: 1)
        gid = "#{m_id}-g#{String.pad_leading(Integer.to_string(g_num), 2, "0")}"

        %{
          game_id: gid,
          matchup_id: m_id,
          deck1: deck1,
          deck2: deck2,
          pair_idx: pair_idx,
          game_num: g_num,
          seed: seed,
          swap?: seat_swap,
          meta: %{
            matchup_id: m_id,
            pair_idx: pair_idx,
            game_num: g_num,
            seed: seed,
            swap: seat_swap
          }
        }
      end
    end)
  end

  defp decode_cached_result(map) when is_map(map) do
    %{
      id: map["id"],
      matchup_id: map["matchup_id"],
      pair_idx: map["pair_idx"],
      game_num: map["game_num"],
      seed: map["seed"],
      swap: map["swap"],
      winner_side: map["winner_side"],
      winner_player_id: map["winner_player_id"],
      turns: map["turns"],
      decisions: map["decisions"],
      ended_reason: map["ended_reason"],
      elapsed_ms: map["elapsed_ms"] || 0,
      s1_name: map["s1_name"],
      s2_name: map["s2_name"],
      s1_calls: map["s1_calls"] || 0,
      s2_calls: map["s2_calls"] || 0,
      s1_latency_ms: map["s1_latency_ms"] || 0,
      s2_latency_ms: map["s2_latency_ms"] || 0,
      s1_tokens: map["s1_tokens"] || 0,
      s2_tokens: map["s2_tokens"] || 0,
      s1_fallbacks: map["s1_fallbacks"] || 0,
      s2_fallbacks: map["s2_fallbacks"] || 0,
      substitutions: map["substitutions"] || 0,
      findings_count: map["findings_count"] || 0,
      certification_error: map["certification_error"]
    }
  end

  defp run_one(job, setup, prof_a, prof_b, record_dir, ledger_dir, max_turns, fixture?) do
    {s1, s2} = if job.swap?, do: {prof_b, prof_a}, else: {prof_a, prof_b}
    gid = job.game_id

    play_opts =
      [
        id: gid,
        matchup_id: job.matchup_id,
        seed: job.seed,
        max_turns: max_turns,
        max_steps: 1_500,
        seat1_backend: s1.backend,
        seat1_name: s1.name,
        seat1_model: s1.model,
        seat1_client_opts: Map.get(s1, :client_opts, []),
        seat2_backend: s2.backend,
        seat2_name: s2.name,
        seat2_model: s2.model,
        seat2_client_opts: Map.get(s2, :client_opts, [])
      ] ++ setup

    t0 = System.monotonic_time(:millisecond)

    {res, diag_summary} =
      cond do
        record_dir != nil ->
          path = Path.join([record_dir, "replays", "#{gid}.json.gz"])

          {:ok, replay, diag} =
            PremeAgents.record_with_diagnostics(job.deck1, job.deck2, play_opts)

          {:ok, _bytes} = Replay.save!(replay, path)
          hash = PremeMl.RecordingGate.fingerprint(File.read!(path))

          bundle =
            save_diag_reproducer(
              ledger_dir || Path.join(record_dir, "ledger"),
              job,
              Map.put(diag, :replay_sha256, hash)
            )

          certify =
            if fixture?,
              do: &PremeMl.RecordingGate.certify_fixture/4,
              else: &PremeMl.RecordingGate.certify/4

          cert_err =
            case certify.(path, bundle, setup[:card_store], replay) do
              :ok -> nil
              {:error, reason} -> inspect(reason)
            end

          {replay.result,
           %{
             substitutions: diag.substitutions,
             findings_count: length(diag.findings),
             certification_error: cert_err
           }}

        ledger_dir != nil ->
          {:ok, replay, diag} =
            PremeAgents.record_with_diagnostics(job.deck1, job.deck2, play_opts)

          if diag.findings != [] or diag.status in [:crashed, :stalled] or
               diag.substitutions > 0 or
               Enum.any?(diag.attempts, &(&1.outcome != :ok)) do
            save_diag_reproducer(ledger_dir, job, diag)
          end

          {replay.result,
           %{
             substitutions: diag.substitutions,
             findings_count: length(diag.findings)
           }}

        true ->
          {:ok, r} = PremeAgents.play(job.deck1, job.deck2, play_opts)

          {r,
           %{
             substitutions: Map.get(r, :substitutions, 0),
             findings_count: Map.get(r, :findings_count, 0)
           }}
      end

    dt = System.monotonic_time(:millisecond) - t0
    {:ok, build_result_row(job, s1, s2, res, dt, diag_summary)}
  end

  defp save_diag_reproducer(ledger_dir, job, diag) do
    repro_dir = Path.join(ledger_dir, "repro")
    # Mirror games share seeds. Keep their v4 bundles separate even on identical failures.
    game_dir = Path.join(repro_dir, job.game_id)

    Reproducer.save_bundle(game_dir, diag.decks, diag, %{
      game_id: job.game_id,
      matchup_id: job.matchup_id,
      discovery_source: :game_first,
      caller_rev: RunLedger.git_revision(),
      card_store_digest: diag.card_store_digest,
      replay_sha256: diag[:replay_sha256],
      provenance: Map.get(diag, :provenance)
    })
  end

  defp build_result_row(job, s1, s2, res, dt, diag_summary) do
    w_pid = res.winner_player_id

    winner_side =
      case {w_pid, job.swap?} do
        {"seat1", false} -> "A"
        {"seat2", true} -> "A"
        {"seat1", true} -> "B"
        {"seat2", false} -> "B"
        _ -> "D"
      end

    s1_stats = Map.get(res.seat_stats, "seat1", %{})
    s2_stats = Map.get(res.seat_stats, "seat2", %{})

    %{
      id: job.game_id,
      matchup_id: job.matchup_id,
      pair_idx: job.pair_idx,
      game_num: job.game_num,
      seed: job.seed,
      swap: job.swap?,
      winner_side: winner_side,
      winner_player_id: w_pid,
      turns: res.turn_count,
      decisions: res.decision_count,
      ended_reason: res.ended_reason,
      elapsed_ms: dt,
      s1_name: s1.name,
      s2_name: s2.name,
      s1_calls: Map.get(s1_stats, :api_calls, 0),
      s2_calls: Map.get(s2_stats, :api_calls, 0),
      s1_latency_ms: Map.get(s1_stats, :total_latency_ms, 0),
      s2_latency_ms: Map.get(s2_stats, :total_latency_ms, 0),
      s1_tokens: Map.get(s1_stats, :input_tokens, 0),
      s2_tokens: Map.get(s2_stats, :input_tokens, 0),
      s1_fallbacks: Map.get(s1_stats, :fallbacks, 0),
      s2_fallbacks: Map.get(s2_stats, :fallbacks, 0),
      substitutions: Map.get(diag_summary, :substitutions, 0),
      findings_count: Map.get(diag_summary, :findings_count, 0),
      certification_error: Map.get(diag_summary, :certification_error)
    }
  end

  defp summarize(results, name_a, name_b, elapsed_ms, total_jobs, failures) do
    wa = Enum.count(results, &(&1.winner_side == "A"))
    wb = Enum.count(results, &(&1.winner_side == "B"))
    dr = Enum.count(results, &(&1.winner_side == "D"))
    fbs = Enum.reduce(results, 0, &(&1.s1_fallbacks + &1.s2_fallbacks + &2))
    subs = Enum.reduce(results, 0, &(&1.substitutions + &2))
    findings = Enum.reduce(results, 0, &(&1.findings_count + &2))
    toks = Enum.reduce(results, 0, &(&1.s1_tokens + &1.s2_tokens + &2))
    failed_n = length(failures)

    rejected_recordings =
      for r <- results,
          err = Map.get(r, :certification_error),
          not is_nil(err),
          do: %{id: r.id, reason: err}

    rejected_n = length(rejected_recordings)

    pairs = Enum.group_by(results, &{&1.matchup_id, &1.pair_idx})

    swp_a =
      Enum.count(pairs, fn {_, gs} ->
        length(gs) == 2 and Enum.all?(gs, &(&1.winner_side == "A"))
      end)

    swp_b =
      Enum.count(pairs, fn {_, gs} ->
        length(gs) == 2 and Enum.all?(gs, &(&1.winner_side == "B"))
      end)

    by_matchup =
      results
      |> Enum.group_by(& &1.matchup_id)
      |> Enum.sort_by(&elem(&1, 0))
      |> Enum.map(fn {m_id, gs} ->
        mw_a = Enum.count(gs, &(&1.winner_side == "A"))
        mw_b = Enum.count(gs, &(&1.winner_side == "B"))
        mdr = Enum.count(gs, &(&1.winner_side == "D"))
        mp = Enum.group_by(gs, & &1.pair_idx)

        msa =
          Enum.count(mp, fn {_, pgs} ->
            length(pgs) == 2 and Enum.all?(pgs, &(&1.winner_side == "A"))
          end)

        msb =
          Enum.count(mp, fn {_, pgs} ->
            length(pgs) == 2 and Enum.all?(pgs, &(&1.winner_side == "B"))
          end)

        {m_id, mw_a, mw_b, mdr, msa, msb}
      end)

    pct = if wa + wb > 0, do: Float.round(100.0 * wa / (wa + wb), 1), else: nil

    IO.puts(
      "\n=== #{name_a} vs #{name_b} (#{length(results)}/#{total_jobs}g in #{Float.round(elapsed_ms / 1000.0, 1)}s) ==="
    )

    Enum.each(by_matchup, fn {m_id, mw_a, mw_b, mdr, msa, msb} ->
      mpct = if mw_a + mw_b > 0, do: Float.round(100.0 * mw_a / (mw_a + mw_b), 1), else: nil

      IO.puts(
        "  #{String.pad_trailing(m_id, 34)} | #{mw_a}-#{mw_b}-#{mdr} (#{format_pct(mpct)}) | swp #{msa}-#{msb}"
      )
    end)

    rej_part = if rejected_n > 0, do: " | rejected=#{rejected_n}", else: ""

    IO.puts(
      "  TOTAL: #{wa}-#{wb}-#{dr} (#{format_pct(pct)}) | sweeps #{swp_a}-#{swp_b} | fb=#{fbs} | sub=#{subs} | findings=#{findings}#{rej_part} | failed=#{failed_n}/#{total_jobs} | tokens=#{toks}"
    )

    if rejected_recordings != [] do
      Enum.each(rejected_recordings, fn rr ->
        IO.puts("  REJECTED_RECORDING #{rr.id}: #{rr.reason}")
      end)
    end

    if failures != [] do
      Enum.each(failures, fn f ->
        IO.puts("  FAILED #{f.game_id} [#{f.status}]: #{f.reason}")
      end)
    end

    %{
      name_a: name_a,
      name_b: name_b,
      scheduled: total_jobs,
      games: length(results),
      failed: failed_n,
      failures: failures,
      rejected_count: rejected_n,
      rejected_recordings: rejected_recordings,
      wins_a: wa,
      wins_b: wb,
      draws: dr,
      win_pct: pct,
      sweeps_a: swp_a,
      sweeps_b: swp_b,
      fallbacks: fbs,
      substitutions: subs,
      findings: findings,
      tokens: toks,
      elapsed_ms: elapsed_ms,
      by_matchup: by_matchup,
      results: results
    }
  end

  defp format_pct(nil), do: "n/a"
  defp format_pct(v), do: "#{v}%"
end

defmodule PremeMl.SelfPlay do
  @moduledoc """
  AlphaZero-style Self-Play Expert Iteration loop (`$0` local compute) for
  `PremeMl.EntityBot` + `PremeMl.MctsBot`.

  In each generation:
    1. Plays diverse self-play games across all 14 matchups using the current
       `EntityBot + MctsBot` (with early-turn exploration temperature so games
       branch into novel board states and synergy lines).
    2. Records lossless `.json.gz` replays capturing the **search-improved MCTS
       policy distribution (`pi_mcts`)** and exact win/loss outcomes (`z`).
    3. Extracts entity-attention Value and Policy training targets from those
       self-play replays and mixes them with the elite anchor dataset (keeping
       the held-out validation split untouched).
    4. Fine-tunes (`init_bundle`) `EntityBot` on the combined self-play + anchor
       data so the Value Network calibrates to real ML trajectories and the
       Policy Network distills multi-ply MCTS discoveries back into fast
       single-pass intuition.
  """

  alias PremeMl.Bench
  alias PremeMl.Dataset
  alias PremeMl.EntityBot
  alias PremeMl.MctsBot

  @doc """
  Generates `pairs_per_matchup * 2 * length(loaded_ms)` self-play games into
  `out_dir`, returning extracted entity training examples ready to mix with an
  anchor dataset.
  """
  def generate_games(loaded_ms, setup, entity_rt, fast_policy_fn, out_dir, opts \\ []) do
    pairs = Keyword.get(opts, :pairs_per_matchup, 6)
    seed_base = Keyword.get(opts, :seed_base, 9_000_000)
    max_conc = Keyword.get(opts, :max_concurrency, 6)
    gen_tag = Keyword.get(opts, :gen_tag, "gen1")

    root_scorer = EntityBot.scorer(entity_rt)
    value_batch_fn = fn ps -> EntityBot.predict_value_projs_batch(entity_rt, ps) end

    sp_scorer =
      MctsBot.scorer(root_scorer, value_batch_fn, fast_policy_fn,
        mode: Keyword.get(opts, :mode, :synergy),
        num_worlds: Keyword.get(opts, :num_worlds, 6),
        num_waves: Keyword.get(opts, :num_waves, 3),
        wave_size: Keyword.get(opts, :wave_size, 8),
        max_depth: Keyword.get(opts, :max_depth, 3),
        explore_temp: Keyword.get(opts, :explore_temp, 0.35),
        explore_max_turn: Keyword.get(opts, :explore_max_turn, 8)
      )

    prof_a = %{
      name: "Entity-SP-A-#{gen_tag}",
      model: "preme-ml/entity-sp-#{gen_tag}",
      backend: :local,
      client_opts: [local_scorer: sp_scorer]
    }

    prof_b = %{
      name: "Entity-SP-B-#{gen_tag}",
      model: "preme-ml/entity-sp-#{gen_tag}",
      backend: :local,
      client_opts: [local_scorer: sp_scorer]
    }

    IO.puts(
      "\n[SelfPlay #{gen_tag}] Generating #{pairs * 2 * length(loaded_ms)} self-play games into #{out_dir}..."
    )

    summary =
      Bench.run_series(loaded_ms, setup, prof_a, prof_b,
        pairs_per_matchup: pairs,
        seed_base: seed_base,
        max_concurrency: max_conc,
        record_dir: out_dir,
        max_turns: Keyword.get(opts, :max_turns, 50)
      )

    # Extract ALL self-play decisions (val_mod: 10_000 -> ~100% train, keeping anchor val split pure!)
    sp_ds =
      Dataset.extract([out_dir],
        collect_entities?: true,
        teacher_only?: true,
        policy_backends: [:local],
        val_mod: 10_000
      )

    IO.puts(
      "[SelfPlay #{gen_tag}] Extracted #{sp_ds.games} self-play games: " <>
        "#{length(sp_ds.entity_value_train)} value states, #{length(sp_ds.entity_policy_train)} MCTS policy targets"
    )

    {summary, sp_ds}
  end

  @doc """
  Combines self-play MCTS targets with an anchor dataset (keeping `anchor_ds`'s
  held-out validation split untouched) and applies custom loss weights so
  self-play outcomes and search-improved policies drive RL improvement without
  catastrophic forgetting.
  """
  def merge_datasets(anchor_ds, sp_ds, opts \\ []) do
    sp_val_weight = Keyword.get(opts, :sp_value_weight, 1.5)
    sp_pol_weight = Keyword.get(opts, :sp_policy_weight, 1.35)
    anchor_val_cap = Keyword.get(opts, :anchor_value_cap, 45_000)
    anchor_pol_cap = Keyword.get(opts, :anchor_policy_cap, 45_000)

    sp_vals =
      (sp_ds.entity_value_train ++ sp_ds.entity_value_val)
      |> Enum.map(&Map.put(&1, :weight, sp_val_weight))

    sp_pols =
      (sp_ds.entity_policy_train ++ sp_ds.entity_policy_val)
      |> Enum.map(fn ex ->
        w = if Map.get(ex, :won?, false), do: sp_pol_weight * 1.2, else: sp_pol_weight * 0.85
        Map.put(ex, :weight, w)
      end)

    %{
      entity_value_train:
        Enum.take(Enum.shuffle(anchor_ds.entity_value_train), anchor_val_cap) ++ sp_vals,
      entity_value_val: anchor_ds.entity_value_val,
      entity_policy_train:
        Enum.take(Enum.shuffle(anchor_ds.entity_policy_train), anchor_pol_cap) ++ sp_pols,
      entity_policy_val: anchor_ds.entity_policy_val,
      noul_train: anchor_ds.noul_train ++ sp_ds.noul_train,
      noul_val: anchor_ds.noul_val
    }
  end
end

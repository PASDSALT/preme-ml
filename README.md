# PREME ML

**PREME ML** is a set of local, pure-Elixir machine learning bots that play *Magic: The Gathering* on [PREME](https://github.com/PASDSALT/preme) (Pat's Really Excellent Magic Engine), plugging directly into [PREME Agents](https://github.com/PASDSALT/preme-agents). Built with Elixir's numerical and ML stack (**Nx**, **EXLA**, **Scholar**, **Axon**, **Polaris**, and **Bumblebee**), the bots learn from recorded replays of hosted decision models (TypeSafe Jev and Google Gemini Decisions) and then run **100% locally** on CPU or CUDA GPU with zero API calls and `$0` per game.

> **Note:** PREME ML is a training, inference, and benchmarking library—it does not include pre-trained model weights, recorded replay datasets, card databases, or a web UI. The test suite runs offline using synthetic data and PREME Agents' built-in demo decks; training new models requires recorded `.json.gz` replays from PREME Agents, and benchmarking with real cards requires a locally prepared PREME checkout and deck files.

## Why this exists

In [PREME Agents](https://github.com/PASDSALT/preme-agents), there is a wide gap between the two built-in kinds of players:

- **The hand-written heuristic bot** runs locally for free in under a millisecond, but makes rigid, predictable mistakes on tricky boards.
- **Hosted decision models** (like TypeSafe Jev and Google Gemini Decisions) play much stronger Magic, but require API keys, network requests, and per-game spend.

PREME ML asks two direct questions:
1. **How strong can a purely local, Elixir-native ML player get—with zero cloud calls—and how much does each step up in architecture actually buy?**
2. **Can a local Elixir neural value network + rules-engine search also make a frontier hosted decision model (`Jev v18`) play stronger at `$0` extra API cost?**

Instead of jumping straight to one black-box model, PREME ML climbs a six-rung ladder—starting with a 3.7 KB linear model and scaling up through neural set rankers, local sentence transformers, tactical lookahead, multi-layer Entity-Attention Transformers, and cross-paradigm deep search—testing every rung head-to-head against the previous rung, the built-in heuristic, and full-strength hosted **Jev v18**.

## How it works — the 6-rung ladder

Each bot learns the same three kinds of Magic choices from recorded replays: estimating *who is winning* from the current board (a value model), ranking *which legal move to take* (a policy model), and answering *yes-or-no questions* such as mulligans, optional triggers, and extra costs. Every rung plugs into PREME Agents through its `:local` scorer callback:

1. **Rung 1 — Classical linear models ([`PremeMl.ScholarBot`](lib/preme_ml/scholar_bot.ex)).** Built with Scholar and Nx on top of hand-crafted board and move numbers (life totals, creatures, mana, card types, and combat cues—with no card names). Fits in **3.7 KB**, runs in **<1 ms**, and beats the built-in heuristic bot (`53.5%`).
2. **Rung 2 — Small neural networks ([`PremeMl.AxonBot`](lib/preme_ml/axon_bot.ex)).** Built with Axon and Polaris. Replaces the linear models with a residual value network and a set-context move ranker that compares all legal options together on that exact turn. Fits in **767 KB**, runs in **~1 ms/decision**, and climbs to **`58.6%`** against the heuristic.
3. **Rung 3 — Reading card text locally ([`PremeMl.BumblebeeBot`](lib/preme_ml/bumblebee_bot.ex)).** Loads `sentence-transformers/all-MiniLM-L6-v2` locally via Bumblebee (with ETS caching) so the bot can read board summaries and candidate move rules text (counterspells, board wipes, combat tricks). Supports both `:text_only` and `:hybrid` modes, lifting play to **`60.9%`** against the heuristic and swinging text-heavy control matchups.
4. **Rung 4 — Tactical lookahead on the real rules engine ([`PremeMl.IsmctsBot`](lib/preme_ml/ismcts_bot.ex)).** On contested combat, targeting, stack, and low-life decisions, samples hidden-information-safe determinized worlds, simulates candidate moves directly on `Preme.Engine` until combat/stack settles, and scores the resulting boards with a batched neural value network. Paired with Rung 3's hybrid ranker, reaches **`67.4%`** vs. the heuristic and **`43.5%`** over 224 games against full-strength `Jev v18`.
5. **Rung 5 — Entity-Attention Transformers ([`PremeMl.EntityFeatures`](lib/preme_ml/entity_features.ex) & [`PremeMl.EntityBot`](lib/preme_ml/entity_bot.ex)).** Rung 3–4 pooled the board into flat aggregates, missing multi-card synergies like *Cranial Plating + artifacts*, *Zombify + graveyard threats*, or *Cat lords + tokens*. Rung 5 represents up to **24 individual visible game objects** (stack, battlefield, viewer hand, top graveyard synergy targets) with 24 live stats + card-name-free rules text, passes them through multi-head **Self-Attention** (Value) and **Option-to-Entity Cross-Attention** (Policy) Transformers trained via a low-RAM streaming trainer (`EntityBot.train_from_chunks/4`), breaking **`80.02%`** held-out Value accuracy (`0.4049` LogLoss) and **`80.02%`** held-out Policy top-1 match (`0.0836` KL).
6. **Rung 6 — Deep Cross-Paradigm Search & Multi-Ply PUCT ([`PremeMl.MctsBot`](lib/preme_ml/mcts_bot.ex), [`PremeMl.SelfPlay`](lib/preme_ml/self_play.ex), & `EntityBot.blend_scorers/1`).** Adds wave-batched quiescent Minimax PUCT, an AlphaZero-style self-play harness, and cross-paradigm product-of-experts ensembling combining our 5-layer Entity-Attention Transformers (`Mega-M` + `Mega-L`, pretrained on 3,769 games and policy-aligned to peak `Jev v18`) with `Bumblebee-Hybrid-v3`, backed by our `0.4049` LogLoss Entity Value ensemble and 12-world deep tactical ISMCTS on `preme@6545078`. Reaches **`69.8%`** (`9–1` sweeps) against the heuristic and **`47.1%`** across 224 fresh games against full-strength `Jev v18`—surging **`+18.7 pp`** (`31.3% -> 50.0%`) on the four multi-card synergy matchups.

## Fair play and evaluation

Machine learning game bots are easy to fool accidentally—by peeking at hidden cards, memorizing specific decks, or overfitting to lucky shuffles. PREME ML guards against all three:

- **No peeking at hidden cards ([`PremeMl.Features`](lib/preme_ml/features.ex), [`PremeMl.EntityFeatures`](lib/preme_ml/entity_features.ex)).** Extractors inspect only public zones (battlefield, stack, graveyards, exile, life totals, and opponent hand *count*) plus the viewer's own hand, and mask face-down morph permanents as generic `2/2`s. Automated tests swap the opponent's hidden hand and morph identities and assert bit-for-bit identical tensors and texts.
- **No card-name memorization or data leakage ([`PremeMl.Dataset`](lib/preme_ml/dataset.ex)).** Entity rules-text signatures strip all card names so bots transfer cleanly to unseen *Foundations* decks. Training and validation splits are separated strictly by whole game ID hash, and features are extracted from the board state *before* each decision executes.
- **Mirror-paired matches ([`PremeMl.Bench`](lib/preme_ml/bench.ex)).** Bots are evaluated like duplicate bridge: every matchup and shuffle seed is played twice with seats swapped so deck advantage and draw luck cancel out.

## Headline results

### Pure-Elixir local ladder (`$0` inference)

| Rung | Bot | What it adds | vs. Heuristic (`1.6M` ladder) | vs. `Jev v18` (pooled) |
| --- | --- | --- | ---: | ---: |
| 1 | `ScholarBot` | 3.7 KB linear models (`<1 ms`) | `53.5%` | `43.2%` *(44g)* |
| 2 | `AxonBot` | 767 KB ResNet value + set-context ranker (`~1 ms`) | `58.6%` | `36.4%` *(44g)* |
| 3 | `BumblebeeBot` (`:hybrid`) | Local MiniLM text embeddings + structured features | `60.9%` | `45.5%` *(44g)* |
| 4a | `AxonBot` + `IsmctsBot` | Tactical lookahead on `Preme.Engine` + neural value | `63.6%` | `45.5%` *(44g)* |
| 4b | `Bumblebee-ISMCTS-v3` | Text-aware ranker + 6-world tactical ISMCTS | `67.4%` (`16–1` swp) | `43.5%` *(224g, `97–126–1`)* |
| 5 | `EntityBot-v1` (0 search) | Single-pass 3-layer Entity-Attention Transformer | `63.6%` (`8–2` swp) | — *(beat Rung 3 `56.8%`)* |
| **6** | **`Ultimate-Cross-ISMCTS`** | **5-layer `Mega-M/L-v18` + `Bumblebee-v3` + `0.4049 LL` Value + 12-world ISMCTS** | **`69.8%` (`9–1` swp)** | **`47.1%` *(224g, `105–118–1`)*** |

Across the four targeted multi-card synergy matchups (`2004 Affinity`, `Unseen Cats`, `Unseen Reanimator vs Tempo`, `Unseen Elves vs Reanimator`), Rung 6 jumped **`+18.7 pp`** over Rung 4—from **`31.3%` (`20–44`)** to an exact **`50.0%` (`32–32`)** against full-strength `Jev v18`—while beating `Jev v18` outright in `2006 Zoo vs Orzhov` (`11–5` / `68.8%`), `Unseen Cats` (`10–6` / `62.5%`), and `Classic Goblins vs Elves` (`9–7` / `56.3%`).

### Hybrid bonus: boosting cloud `Jev v18` with local Elixir search (`$0` extra API calls)

Wrapping vanilla cloud `Jev v18` with our local RTX 3070 Entity-Attention Value ensemble (`0.4049` LogLoss) + 12-world tactical ISMCTS—making the **exact same number of Jev API calls**—beat vanilla `Jev v18` across **176 fresh mirror-paired games** (`6M` + `7M` seed blocks, replicated across two independent 88-game series):

| Matchup | Batch 1 (`6M`, 88g) | Batch 2 (`7M`, 88g) | **Pooled (176g)** | **Mirror Sweeps** |
| --- | ---: | ---: | ---: | ---: |
| **`Jev v18 + Local Entity-ISMCTS` vs. `Jev v18`** | **`49–38–1` (`56.3%`)** | **`48–40–0` (`54.5%`)** | **`97–78–1` (`55.4%`)** | **`11–2` (`p = 0.0225`)** |

On completely unseen *Foundations* decks (64g), `Jev v18 + Local Entity-ISMCTS` went **`37–27` (`57.8%`)** with **`5–0`** mirror sweeps.

See [docs/ELIXIR_ML_RESULTS.md](docs/ELIXIR_ML_RESULTS.md) for the complete technical report across 2,000+ games—including validation curves, head-to-head ablations, why naive self-play policy distillation regressed (`39.1%`), why pretrain-then-`v18`-align worked (`+7.5 pp`), and EXLA GPU/CPU memory engineering lessons.

## Try it

Requires Elixir 1.20, Erlang/OTP 29, and Git. EXLA is configured in [config/config.exs](config/config.exs) with `preferred_clients: [:cuda, :host]`, so it automatically accelerates on CUDA GPUs when EXLA is compiled with `XLA_TARGET=cuda13` and falls back seamlessly to CPU (`:host`) on machines without a GPU.

### Run the offline test suite (no replays, card data, GPU, or API keys needed)

```sh
mix deps.get --check-locked
mix format --check-formatted
mix test --warnings-as-errors
```

This runs 11 tests across 4 files: verifying hidden-information legality (including face-down morph masking), compiling and running Scholar, Axon, Bumblebee, and Entity-Attention Transformer models, testing weight save/load portability and `blend_scorers/1` ensembling, and playing full zero-fallback demo games for both `IsmctsBot` and `MctsBot` on PREME Agents' synthetic 60-card decks.

### Train a bot and run a match

To train on your own recorded `.json.gz` replays from PREME Agents (for example, in `iex -S mix`):

```elixir
# 1. Extract pre-decision training & validation datasets from recorded replay directories
ds = PremeMl.Dataset.extract(["path/to/run_dir"], collect_entities?: true)

# 2. Train an Entity-Attention Transformer (Rung 5) — or use train_from_chunks/4 for 3,000+ games
encoder = PremeMl.BumblebeeBot.load_encoder(offline: false)
bundle = PremeMl.EntityBot.train(encoder, ds, vocab_cache_path: "tmp/minilm_cache.etf")
runtime = PremeMl.EntityBot.compile_runtime(bundle, encoder)
base_scorer = PremeMl.EntityBot.scorer(runtime)

# 3. Wrap with tactical lookahead on Preme.Engine (Rung 4 / Rung 6)
value_fn = fn pairs -> PremeMl.EntityBot.predict_value_projs_batch(runtime, pairs) end
scorer = PremeMl.IsmctsBot.scorer(base_scorer, value_fn, proj_batch?: true, num_worlds: 12)

# 4. Play on PREME Agents' built-in synthetic demo decks
{deck1, deck2, setup} = PremeAgents.Demo.setup()

{:ok, result} =
  PremeAgents.play(
    deck1,
    deck2,
    [
      seed: 42,
      seat1_backend: :local,
      seat1_name: "Entity-ISMCTS",
      seat1_model: "preme-ml/entity-ismcts",
      seat1_client_opts: [local_scorer: scorer],
      seat2_backend: :heuristic
    ] ++ setup
  )
```

For fast local CPU-only experimentation without downloading MiniLM, substitute `PremeMl.ScholarBot` or `PremeMl.AxonBot` (see `test/` for compact examples).

To run mirror-paired arena suites against real *Magic: The Gathering* decks with `PremeMl.Bench.load_suite/2` and `PremeMl.Bench.run_series/5`, point `PREME_ROOT` at a locally prepared [PREME](https://github.com/PASDSALT/preme) checkout (with imported card data) and `PREME_DECKS_ROOT` at a directory containing the deck YAML files.

## Where to start

- [Features](lib/preme_ml/features.ex) — deck-agnostic, hidden-information-safe board, option, and yes/no feature extraction.
- [EntityFeatures](lib/preme_ml/entity_features.ex) — per-object visible entity extractor (24 entities × 24 stats + card-name-free rules text, morph-safe).
- [Dataset](lib/preme_ml/dataset.ex) — parallel `.json.gz` replay extractor with game-level splits, pre-decision alignment, and `entities_only?` low-RAM mode.
- [ScholarBot](lib/preme_ml/scholar_bot.ex) — Rung 1 linear value, move-ranking, and binary models.
- [AxonBot](lib/preme_ml/axon_bot.ex) — Rung 2 neural value network, cross-option move ranker, and binary network.
- [BumblebeeBot](lib/preme_ml/bumblebee_bot.ex) — Rung 3 local MiniLM text encoder with `:text_only` and `:hybrid` scoring heads.
- [IsmctsBot](lib/preme_ml/ismcts_bot.ex) — Rung 4/6 hidden-information-safe tactical lookahead on `Preme.Engine`.
- [EntityBot](lib/preme_ml/entity_bot.ex) — Rung 5 multi-head Entity-Attention Value & Cross-Attention Policy Transformers, streaming low-RAM chunk trainer, and `blend_scorers/1` ensembling.
- [MctsBot](lib/preme_ml/mcts_bot.ex) — Rung 6 wave-batched quiescent multi-ply Minimax PUCT search.
- [SelfPlay](lib/preme_ml/self_play.ex) — AlphaZero-style self-play replay generator and dataset merger.
- [Bench](lib/preme_ml/bench.ex) — resumable, exception-safe mirror-paired arena runner with `.json.gz` replay recording.
- [Evaluation report](docs/ELIXIR_ML_RESULTS.md) — full results, ablations, and engineering lessons across 2,000+ games.

## Unofficial notice and dependencies

PREME ML is an unofficial, independent project. Wizards of the Coast and Scryfall do not sponsor or endorse it. *Magic: The Gathering* and associated materials belong to their respective owners.

Mix fetches dependencies separately, each under its own license: [preme](https://github.com/PASDSALT/preme) (pinned at `6545078`, `override: true`), [preme-agents](https://github.com/PASDSALT/preme-agents) (MIT, pinned at `5f0dc81`), plus [nx](https://hex.pm/packages/nx), [exla](https://hex.pm/packages/exla), [axon](https://hex.pm/packages/axon), [polaris](https://hex.pm/packages/polaris), [scholar](https://hex.pm/packages/scholar), [bumblebee](https://hex.pm/packages/bumblebee), and [jason](https://hex.pm/packages/jason) from Hex (all Apache 2.0), along with their transitive dependencies.

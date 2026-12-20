# PREME ML

**PREME ML** is a set of local, pure-Elixir machine learning bots that play *Magic: The Gathering* on [PREME](https://github.com/PASDSALT/preme) (Pat's Really Excellent Magic Engine), plugging directly into [PREME Agents](https://github.com/PASDSALT/preme-agents). Built with Elixir's numerical and ML stack (**Nx**, **EXLA**, **Scholar**, **Axon**, **Polaris**, and **Bumblebee**), the bots train via both replay distillation (from hosted TypeSafe Jev and Google Gemini Decisions) and **zero-imitation tabula rasa reinforcement learning**, then run **100% locally** on CPU or CUDA GPU with zero API calls and `$0` per game.

> **Note:** PREME ML is a training, inference, and benchmarking library—it does not include pre-trained model weights, recorded replay datasets, card databases, or a web UI. The test suite runs offline using synthetic data and PREME Agents' built-in demo decks; training supervised models requires recorded `.json.gz` replays from PREME Agents, and benchmarking with real cards requires a locally prepared PREME checkout and deck files.

## Why this exists

In [PREME Agents](https://github.com/PASDSALT/preme-agents), there is a wide gap between the two built-in kinds of players:

- **The hand-written heuristic bot** runs locally for free in under a millisecond, but makes rigid, predictable mistakes on tricky boards.
- **Hosted decision models** (like TypeSafe Jev and Google Gemini Decisions) play much stronger Magic, but require API keys, network requests, and per-game spend.

PREME ML investigates four direct questions:
1. **Can a purely local, Elixir-native ML player—with zero cloud calls—actually beat frontier hosted `Jev v18`?**
2. **Can a local Elixir neural value network + rules-engine search make hosted `Jev v18` play stronger at `$0` extra API cost—and can we distill that hybrid Super-Teacher back into a purely local bot?**
3. **Do these local models genuinely generalize to brand-new, never-seen MTG cards and archetypes, or are they memorizing training decks?**
4. **How strong can a 100% zero-imitation pure-RL Elixir bot get completely from scratch (`z ∈ {0, 1}` win/loss only, zero Jev/Gemini/Heuristic data)?**

Instead of jumping straight to one black-box model, PREME ML climbs a six-rung supervised/search ladder plus a zero-imitation pure-RL track—testing every step head-to-head against the previous rung, the built-in heuristic, full-strength hosted **Jev v18**, and brand-new unseen decks.

## How it works — the 6-rung ladder + Zero-Imitation Pure RL

Each bot learns the same three kinds of Magic choices: estimating *who is winning* from the current board (a value model), ranking *which legal move to take* (a policy model), and answering *yes-or-no questions* such as mulligans, optional triggers, and extra costs. Every rung plugs into PREME Agents through its `:local` scorer callback:

1. **Rung 1 — Classical linear models ([`PremeMl.ScholarBot`](lib/preme_ml/scholar_bot.ex)).** Built with Scholar and Nx on top of hand-crafted board and move numbers (life totals, creatures, mana, card types, and combat cues—with no card names). Fits in **3.7 KB**, runs in **<1 ms**, and beats the built-in heuristic bot (`53.5%`).
2. **Rung 2 — Small neural networks ([`PremeMl.AxonBot`](lib/preme_ml/axon_bot.ex)).** Built with Axon and Polaris. Replaces the linear models with a residual value network and a set-context move ranker that compares all legal options together on that exact turn. Fits in **767 KB**, runs in **~1 ms/decision**, and climbs to **`58.6%`** against the heuristic.
3. **Rung 3 — Reading card text locally ([`PremeMl.BumblebeeBot`](lib/preme_ml/bumblebee_bot.ex)).** Loads `sentence-transformers/all-MiniLM-L6-v2` locally via Bumblebee (with ETS caching) so the bot can read board summaries and candidate move rules text (counterspells, board wipes, combat tricks). Supports both `:text_only` and `:hybrid` modes, lifting play to **`60.9%`** against the heuristic and swinging text-heavy control matchups.
4. **Rung 4 — Tactical lookahead on the real rules engine ([`PremeMl.IsmctsBot`](lib/preme_ml/ismcts_bot.ex)).** On contested combat, targeting, stack, and low-life decisions, samples hidden-information-safe determinized worlds, simulates candidate moves directly on `Preme.Engine` until combat/stack settles, and scores the resulting boards with a batched neural value network. Paired with Rung 3's hybrid ranker, reaches **`67.4%`** vs. the heuristic and **`43.5%`** over 224 games against full-strength `Jev v18`.
5. **Rung 5 — Entity-Attention Transformers ([`PremeMl.EntityFeatures`](lib/preme_ml/entity_features.ex) & [`PremeMl.EntityBot`](lib/preme_ml/entity_bot.ex)).** Rung 3–4 pooled the board into flat aggregates, missing multi-card synergies like *Cranial Plating + artifacts*, *Zombify + graveyard threats*, or *Cat lords + tokens*. Rung 5 represents up to **24 individual visible game objects** (stack, battlefield, viewer hand, top graveyard synergy targets) with 24 live stats + card-name-free rules text, passes them through multi-head **Self-Attention** (Value) and **Option-to-Entity Cross-Attention** (Policy) Transformers trained via a low-RAM streaming trainer (`EntityBot.train_from_chunks/4`), breaking **`80.56%`** held-out Value accuracy (`0.4049` LogLoss) and **`80.02%`** held-out Policy top-1 match (`0.0836` KL).
6. **Rung 6 — Deep Cross-Paradigm Search & Super-Teacher Distillation ([`PremeMl.MctsBot`](lib/preme_ml/mcts_bot.ex), [`PremeMl.SelfPlay`](lib/preme_ml/self_play.ex), & `EntityBot.blend_scorers/1`).** First wrapped cloud `Jev v18` with our local RTX 3070 Entity-Attention Value ensemble + 12-world tactical ISMCTS to create a **`55.4%`-vs-`Jev v18` Super-Teacher** (`97–78–1`, `$0` extra API calls). Then distilled those 175 Super-Teacher games + 223 DAgger games into `ST-M` (`80.56%` Value acc), `ST-L` (`0.0840` Policy KL + from-scratch pure-`v18` **`93.57%`** Noul accuracy fixing mulligan leaks), and `Bumblebee-Hybrid-v4` (`0.0992` KL), paired with 16-world deep tactical ISMCTS (`Ultimate-ST-v2`). **Breaks `50%+` purely locally against frontier cloud `Jev v18`: `125–99–0` (`55.80%`, `23–10` mirror sweeps, `p = 0.035`) across 224 fresh games at `$0` inference—and plays dead even (`36–36`, `50.0%`) on 85 brand-new never-seen cards.**
7. **Zero-Imitation Pure RL ([`PremeMl.PureRl`](lib/preme_ml/pure_rl.ex)).** Trains an `AxonBot`-architecture neural agent completely from scratch using **only binary win/loss `z ∈ {0, 1}` from `Preme.Engine`**—zero Jev replays, zero Gemini replays, zero Heuristic demonstrations, and zero Heuristic rollouts—combining strict game-split Value training, 60/40 historical league self-play, counterfactual Advantage-Weighted Regression (AWR), and tactical-only pure-neural lookahead. Climbs from **`14.3%`** (Gen 0 Random) to **`47.7%`** (44g) / **`46.0%`** (88g) vs. `Heuristic` and **beats supervised `Scholar-v2` `54.5%` (`24–20–0`)** completely tabula rasa.

## Fair play and evaluation

Machine learning game bots are easy to fool accidentally—by peeking at hidden cards, memorizing specific decks, or overfitting to lucky shuffles. PREME ML guards against all three:

- **No peeking at hidden cards ([`PremeMl.Features`](lib/preme_ml/features.ex), [`PremeMl.EntityFeatures`](lib/preme_ml/entity_features.ex)).** Extractors inspect only public zones (battlefield, stack, graveyards, exile, life totals, and opponent hand *count*) plus the viewer's own hand, and mask face-down morph permanents as generic `2/2`s. Automated tests swap the opponent's hidden hand and morph identities and assert bit-for-bit identical tensors and texts.
- **No card-name memorization or data leakage ([`PremeMl.Dataset`](lib/preme_ml/dataset.ex)).** Entity rules-text signatures strip all card names so bots transfer cleanly to unseen *Foundations* decks and brand-new 85-card OOD decks. Training and validation splits are separated strictly by whole game ID hash, and features are extracted from the board state *before* each decision executes.
- **Mirror-paired matches ([`PremeMl.Bench`](lib/preme_ml/bench.ex)).** Bots are evaluated like duplicate bridge: every matchup and shuffle seed is played twice with seats swapped so deck advantage and draw luck cancel out.

## Headline results

### Pure-Elixir local ladder (`$0` inference)

| Track / Rung | Bot | What it adds | vs. Heuristic (`1.6M` ladder) | vs. `Jev v18` (pooled) |
| --- | --- | --- | ---: | ---: |
| Pure RL (0 data) | `PureRL-G7-SP` | Tabula rasa League AWR + tactical search (`<1 ms`, 0 imitation) | `46.0%` *(88g; `47.7%` 44g)* | `31.8%` *(44g)* |
| 1 | `ScholarBot` | 3.7 KB linear models (`<1 ms`) | `53.5%` | `43.2%` *(44g)* |
| 2 | `AxonBot` | 767 KB ResNet value + set-context ranker (`~1 ms`) | `58.6%` | `36.4%` *(44g)* |
| 3 | `BumblebeeBot` (`:hybrid`) | Local MiniLM text embeddings + structured features | `60.9%` | `45.5%` *(44g)* |
| 4a | `AxonBot` + `IsmctsBot` | Tactical lookahead on `Preme.Engine` + neural value | `63.6%` | `45.5%` *(44g)* |
| 4b | `Bumblebee-ISMCTS-v3` | Text-aware ranker + 6-world tactical ISMCTS | `67.4%` (`16–1` swp) | `43.5%` *(224g, `97–126–1`)* |
| 5 | `EntityBot-v1` (0 search) | Single-pass 3-layer Entity-Attention Transformer | `63.6%` (`8–2` swp) | — *(beat Rung 3 `56.8%`)* |
| 6a | `Ultimate-Cross-ISMCTS` | 5-layer `Mega-M/L-v18` + `BB-v3` + `0.4049 LL` Value + 12w ISMCTS | **`69.8%`** (`9–1` swp) | `47.1%` *(224g, `105–118–1`)* |
| **6b** | **`Ultimate-ST-v2`** | **Super-Teacher distillation (`ST-L/M` + `BB-v4` + `93.6%` Noul) + 16w ISMCTS** | `67.4%` (`8–1` swp) | **`55.80%` *(224g, `125–99–0`, `23–10` swp, `p=0.035`)*** |

Across all 14 matchups in the 224-game rematch (`8M + 9M`, replicated `54.5%` in Batch 1 and `57.1%` in Batch 2), **`Ultimate-ST-v2`** finished `>= 50%` on **12 of 14 matchups** (9 wins, 3 ties, 2 losses), went **`37–27` (`57.8%`)** on unseen *Foundations* decks, and surged **`+29.6 pp`** over Rung 4 on the 4 multi-card synergy matchups (`31.3% -> 60.9%`, including `11–5` in `2004 Affinity`, `11–5` in `Unseen Reanimator vs Tempo`, and `11–5` in `Classic Goblins vs Elves`).

### True zero-shot generalization on 85 brand-new never-seen cards (`0%` overlap with all 19 training decks)

To verify that `Ultimate-ST-v2` plays general Magic rather than memorizing training decks, we built 6 brand-new 60-card decks across 3 never-seen archetypes (**Izzet Spellslinger vs. Selesnya Tokens**, **Mono-Black Devotion vs. Boros Humans**, **Golgari Rock vs. Simic Flash Ramp**; 85 unique non-basic cards, `0` overlap with all 19 training decks) and ran 72 mirror-paired games each:

| Evaluation on 85 Brand-New Never-Seen Cards (72g each) | `Izzet vs Selesnya` | `Mono-B vs Boros` | `Golgari vs Simic` | **Pooled (72g)** | **Sweeps** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`Ultimate-ST-v2` (Local, `$0`) vs. Cloud `Jev v18`** | **`13–11` (`54.2%`)** | **`12–12` (`50.0%`)** | `11–13` (`45.8%`) | **`36–36–0` (`50.0%`)** | **`5–5`** |
| **`Ultimate-ST-v2` (Local, `$0`) vs. `Heuristic`** | `10–14` (`41.7%`) | **`17–7` (`70.8%`)** | **`16–8` (`66.7%`)** | **`43–29–0` (`59.7%`)** | **`12–5`** |
| **`PureRL-G7-SP` (0 Imitation, `<1 ms`) vs. `Heuristic`** | `7–17` (`29.2%`) | `7–17` (`29.2%`) | **`13–11` (`54.2%`)** | `27–45–0` (`37.5%`) | `5–14` |

### Hybrid Super-Teacher: boosting cloud `Jev v18` with local Elixir search (`$0` extra API calls)

Wrapping vanilla cloud `Jev v18` with our local RTX 3070 Entity-Attention Value ensemble (`0.4049` LogLoss) + 12-world tactical ISMCTS—making the **exact same number of Jev API calls**—beat vanilla `Jev v18` across **176 fresh mirror-paired games** (`6M` + `7M` seed blocks):

| Matchup | Batch 1 (`6M`, 88g) | Batch 2 (`7M`, 88g) | **Pooled (176g)** | **Mirror Sweeps** |
| --- | ---: | ---: | ---: | ---: |
| **`Jev v18 + Local Entity-ISMCTS` vs. `Jev v18`** | **`49–38–1` (`56.3%`)** | **`48–40–0` (`54.5%`)** | **`97–78–1` (`55.43%`)** | **`11–2` (`p = 0.0225`)** |

See [docs/ELIXIR_ML_RESULTS.md](docs/ELIXIR_ML_RESULTS.md) for the complete technical report across 5,500+ games—including validation curves, Super-Teacher distillation details, the full 10-generation Zero-Imitation Pure RL learning curve, OOD generalization analysis, and EXLA GPU/CPU memory engineering lessons.

## Try it

Requires Elixir 1.20, Erlang/OTP 29, and Git. EXLA is configured in [config/config.exs](config/config.exs) with `preferred_clients: [:cuda, :host]`, so it automatically accelerates on CUDA GPUs when EXLA is compiled with `XLA_TARGET=cuda13` and falls back seamlessly to CPU (`:host`) on machines without a GPU.

### Run the offline test suite (no replays, card data, GPU, or API keys needed)

```sh
mix deps.get --check-locked
mix format --check-formatted
mix test --warnings-as-errors
```

This runs 12 tests across 5 files: verifying hidden-information legality (including face-down morph masking), compiling and running Scholar, Axon, Bumblebee, and Entity-Attention Transformer models, testing weight save/load portability and `blend_scorers/1` ensembling, playing full zero-fallback demo games for `IsmctsBot` and `MctsBot`, and running a full tabula rasa self-play + Gen 1 training + pure-neural search cycle in `PureRl`.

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
scorer = PremeMl.IsmctsBot.scorer(base_scorer, value_fn, proj_batch?: true, num_worlds: 16)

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

For fast local CPU-only experimentation without downloading MiniLM, substitute `PremeMl.ScholarBot`, `PremeMl.AxonBot`, or zero-imitation `PremeMl.PureRl` (see `test/` for compact examples).

To run mirror-paired arena suites against real *Magic: The Gathering* decks with `PremeMl.Bench.load_suite/2` and `PremeMl.Bench.run_series/5`, point `PREME_ROOT` at a locally prepared [PREME](https://github.com/PASDSALT/preme) checkout (with imported card data) and `PREME_DECKS_ROOT` at a directory containing the deck YAML files.

## Where to start

- [Features](lib/preme_ml/features.ex) — deck-agnostic, hidden-information-safe board, option, and yes/no feature extraction.
- [EntityFeatures](lib/preme_ml/entity_features.ex) — per-object visible entity extractor (24 entities × 24 stats + card-name-free rules text, morph-safe).
- [Dataset](lib/preme_ml/dataset.ex) — parallel `.json.gz` replay extractor with game-level splits, pre-decision alignment, and `entities_only?` low-RAM mode.
- [ScholarBot](lib/preme_ml/scholar_bot.ex) — Rung 1 linear value, move-ranking, and binary models.
- [AxonBot](lib/preme_ml/axon_bot.ex) — Rung 2 neural value network, cross-option move ranker, and binary network.
- [BumblebeeBot](lib/preme_ml/bumblebee_bot.ex) — Rung 3 local MiniLM text encoder with `:text_only` and `:hybrid` scoring heads (low-VRAM streaming trainer).
- [IsmctsBot](lib/preme_ml/ismcts_bot.ex) — Rung 4/6 hidden-information-safe tactical lookahead on `Preme.Engine`.
- [EntityBot](lib/preme_ml/entity_bot.ex) — Rung 5 multi-head Entity-Attention Value & Cross-Attention Policy Transformers, streaming low-RAM chunk trainer (`reset_noul?`), and `blend_scorers/1` ensembling.
- [MctsBot](lib/preme_ml/mcts_bot.ex) — Rung 6 wave-batched quiescent multi-ply Minimax PUCT search.
- [SelfPlay](lib/preme_ml/self_play.ex) — AlphaZero-style self-play replay generator and dataset merger.
- [PureRl](lib/preme_ml/pure_rl.ex) — 100% zero-imitation tabula rasa League AWR + tactical pure-neural search RL trainer (zero Jev/Gemini/Heuristic data).
- [Bench](lib/preme_ml/bench.ex) — resumable, exception-safe mirror-paired arena runner with `.json.gz` replay recording.
- [Evaluation report](docs/ELIXIR_ML_RESULTS.md) — full results, ablations, pure-RL learning curves, OOD generalization, and engineering lessons across 5,500+ games.

## Unofficial notice and dependencies

PREME ML is an unofficial, independent project. Wizards of the Coast and Scryfall do not sponsor or endorse it. *Magic: The Gathering* and associated materials belong to their respective owners.

Mix fetches dependencies separately, each under its own license: [preme-agents](https://github.com/PASDSALT/preme-agents) (MIT, pinned at `e4098fb`, pulling [preme](https://github.com/PASDSALT/preme) at `6545078`), plus [nx](https://hex.pm/packages/nx), [exla](https://hex.pm/packages/exla), [axon](https://hex.pm/packages/axon), [polaris](https://hex.pm/packages/polaris), [scholar](https://hex.pm/packages/scholar), [bumblebee](https://hex.pm/packages/bumblebee), and [jason](https://hex.pm/packages/jason) from Hex (all Apache 2.0), along with their transitive dependencies.

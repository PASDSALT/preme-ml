# PREME ML

**PREME ML** is a set of local, pure-Elixir machine learning bots and automated deck-playtesting tools for *Magic: The Gathering* on [PREME](https://github.com/PASDSALT/preme) (Pat's Really Excellent Magic Engine), plugging directly into [PREME Agents](https://github.com/PASDSALT/preme-agents). Built with Elixir's numerical and ML stack (**Nx**, **EXLA**, **Scholar**, **Axon**, **Polaris**, and **Bumblebee**), the bots run **100% locally** on CPU or CUDA GPU at `$0` per game, alongside engine-native neural policies in `native/` + `lib/preme_ml/native_nn/` and an automated deck-tuning harness (`PremeMl.DeckLab` / `mix preme_ml.playtest`).

> **Note:** PREME ML is a training, inference, benchmarking, and playtesting library—it does not include pre-trained model weights, recorded replay datasets, card databases, or a web UI. The test suite runs offline using synthetic data and PREME Agents' built-in demo decks; training supervised models requires recorded `.json.gz` replays from PREME Agents, and benchmarking or playtesting with real cards requires a locally prepared PREME checkout and deck files.
>
> **Historical results & retired modules:** The older search bots (`PremeMl.IsmctsBot`, `PremeMl.MctsBot`, `PremeMl.SelfPlay`) and the pure-RL bot (`PremeMl.PureRl`) have been removed because their lookahead failed silently; their code remains in git at commit `b2c6209`. All past win rates and validation numbers below and in [docs/ELIXIR_ML_RESULTS.md](docs/ELIXIR_ML_RESULTS.md) are **historical and unreliable** (recorded before `preme-agents` recording fixes and with those retired bots) and should not be used as a baseline.

See [Recording verification](docs/RECORDING_VERIFICATION.md) for the required replay checks and how to verify existing v4 recordings.

## Start here for engine-native agents

[Native policies](native/README.md) run directly on PREME's player
projection and typed actions. The standalone package supports structured
training records, an example CPU learner and self-play without the
decision client or language embeddings. Run the example from
`native/` with `mix deps.get` and `mix run examples/play.exs`.
The existing models below retain their original interfaces.

## Why this exists

In [PREME Agents](https://github.com/PASDSALT/preme-agents), there is a wide gap between the two built-in kinds of players:

- **The hand-written heuristic bot** runs locally for free in under a millisecond, but makes rigid, predictable mistakes on tricky boards.
- **Hosted decision models** (like TypeSafe Jev and Google Gemini Decisions) play much stronger Magic, but require API keys, network requests, and per-game spend.

PREME ML investigates five direct questions:
1. **Can a purely local, Elixir-native ML player—with zero cloud calls—actually beat frontier hosted `Jev v18`?**
2. **Can a local Elixir neural value network + rules-engine search make hosted `Jev v18` play stronger at `$0` extra API cost—and can we distill that hybrid Super-Teacher back into a purely local bot?**
3. **Can a structurally-grounded Transformer generalize zero-shot to brand-new, never-seen MTG cards and archetypes without memorizing card names?**
4. **How strong can a 100% zero-imitation pure-RL Elixir bot get completely from scratch (`z ∈ {0, 1}` win/loss only, zero Jev/Gemini/Heuristic data)?**
5. **Can `$0` local ML playtesting (`PremeMl.DeckLab`) automatically tune a 60-card MTG deck so it wins dramatically more games even under an independent cloud LLM pilot?**

## How it works — the 7-rung ladder, Pure RL & DeckLab

Each bot learns the same three kinds of Magic choices: estimating *who is winning* from the current board (a value model), ranking *which legal move to take* (a policy model), and answering *yes-or-no questions* such as mulligans, optional triggers, and extra costs. The original seven rungs plug into PREME Agents through its `:local` scorer callback:

1. **Rung 1 — Classical linear models ([`PremeMl.ScholarBot`](lib/preme_ml/scholar_bot.ex)).** Built with Scholar and Nx on top of hand-crafted board and move numbers (no card names). Fits in **3.7 KB**, runs in **<1 ms**, and beats the built-in heuristic bot (`53.5%`).
2. **Rung 2 — Small neural networks ([`PremeMl.AxonBot`](lib/preme_ml/axon_bot.ex)).** Built with Axon and Polaris. Residual value network + masked mean/max Set-Context move ranker. Fits in **767 KB**, runs in **~1 ms/decision**, and climbs to **`58.6%`** against the heuristic.
3. **Rung 3 — Reading card text locally ([`PremeMl.BumblebeeBot`](lib/preme_ml/bumblebee_bot.ex)).** Loads `sentence-transformers/all-MiniLM-L6-v2` locally via Bumblebee (with ETS caching) for `:text_only` and `:hybrid` card-text scoring (`60.9%` vs. heuristic; upgraded low-VRAM trainer scaled to `90,000` diverse decisions / **`0.0965` KL**).
4. **Rung 4 — Tactical lookahead on the real rules engine (`PremeMl.IsmctsBot`, retired — in git at `b2c6209`).** Hidden-information-safe determinized lookahead directly on `Preme.Engine`. Removed because its lookahead failed silently; see `PremeMl.NativeNN.Search` for the active engine-native search path. *(Historical, unreliable result: `67.4%` vs. heuristic, `43.5%` over 224g vs. `Jev v18`.)*
5. **Rung 5 — Entity-Attention Transformers ([`PremeMl.EntityFeatures`](lib/preme_ml/entity_features.ex) & [`PremeMl.EntityBot`](lib/preme_ml/entity_bot.ex)).** Encodes up to **24 individual visible game objects** (stack, battlefield, viewer hand, graveyard synergy targets) with 24 live stats + card-name-free rules text through multi-head Self-Attention (Value) and Cross-Attention (Policy). *(Historical, unreliable metrics: `80.56%` Value accuracy / `0.4049` LogLoss, `80.02%` Policy top-1 / `0.0836` KL.)*
6. **Rung 6 — Deep Cross-Paradigm Search & Super-Teacher Distillation (`PremeMl.MctsBot` & `PremeMl.SelfPlay`, retired — in git at `b2c6209`; `EntityBot.blend_scorers/1` kept).** `MctsBot` and `SelfPlay` were removed because their lookahead failed silently; `EntityBot.blend_scorers/1` remains active. *(Historical, unreliable results: `55.2%`-vs-`Jev v18` Super-Teacher across 456g; `125–99–0` / `55.80%` over 224g locally.)*
7. **Rung 7 — Structurally-Grounded Option-to-Entity Link Transformers ([`PremeMl.EntityLinkBot`](lib/preme_ml/entity_link_bot.ex)).** Expands entity context to **32 objects × 28 stats** (adding opponent graveyard, `+1/+1` counters, summoning sickness, and legendary flags) and computes a card-name-free runtime structural link matrix (`[mentioned?, is_source?, is_target?, is_hand_cast?]`, stored as 1-byte `:u8` bitmasks) injected directly as Cross-Attention logit bias + explicit Source/Target entity gather. *(Historical, unreliable metrics: `0.0677` Policy KL, `81.40%` Value acc, `93.75%` Noul, `42–30` / `58.3%` OOD vs. Rung 6b.)*
8. **Zero-Imitation Pure RL (`PremeMl.PureRl`, retired — in git at `b2c6209`).** Removed because its lookahead failed silently. *(Historical, unreliable result: `14.3%` -> `47.7%` / `46.0%` vs. Heuristic, `54.5%` vs. `Scholar-v2`.)*
9. **Automated Deck-Brewing & Playtesting Harness ([`PremeMl.DeckLab`](lib/preme_ml/deck_lab.ex) & [`mix preme_ml.playtest`](lib/mix/tasks/preme_ml.playtest.ex)).** Runs `$0` paired-seed A/B card swaps with exact McNemar binomial `p`-values, 17Lands-style per-card win-rate attribution (`OH WR`, `GIH WR`, `GND WR`, `IWD`, `Play%`), and a two-stage greedy deck tuner. *(Historical, unreliable live test on `OOD Simic Flash Ramp`: `22.9% -> 45.8%`, `+12/-1` paired flips, `p = 0.0034` under `Jev v18`.)*

## Fair play and evaluation

- **No peeking at hidden cards ([`PremeMl.Features`](lib/preme_ml/features.ex), [`PremeMl.EntityFeatures`](lib/preme_ml/entity_features.ex)).** Extractors inspect only public zones + the viewer's own hand, masking opponent face-down morph permanents as generic `2/2`s (including sort-order priority and structural link names). Automated tests swap opponent hidden hands and morph identities and assert bit-for-bit identical outputs.
- **No card-name memorization or data leakage ([`PremeMl.Dataset`](lib/preme_ml/dataset.ex)).** Entity rules-text signatures strip card names, structural option-to-entity links emit only 4 binary relation bits, and splits are strictly deal-level (`(matchup_id, seed)`) so both mirrored games of a deal stay on the same side.
- **Mirror-paired matches ([`PremeMl.Bench`](lib/preme_ml/bench.ex)).** Every matchup and shuffle seed is played twice with seats swapped so deck advantage and draw luck cancel out.

## Historical results (unreliable — do not use as a baseline)

> **Warning:** Every table in this section reflects historical runs recorded before `preme-agents` `a028278`/`c7e048e` and/or driven by retired search and pure-RL bots (`ismcts_bot.ex`, `mcts_bot.ex`, `pure_rl.ex`, `self_play.ex`, preserved in git at `b2c6209`) whose lookahead had silent failures and score-scale bugs. Kept for historical reference only.

### Pure-Elixir local ladder (`$0` inference)

| Track / Rung | Bot | What it adds | vs. Heuristic (`1.6M` ladder) | vs. `Jev v18` (ALL 14) |
| --- | --- | --- | ---: | ---: |
| Pure RL (0 data) | `PureRL-G7-SP` | Tabula rasa League AWR + tactical search (`<1 ms`, 0 imitation) | `46.0%` *(88g; `47.7%` 44g)* | `31.8%` *(44g)* |
| 1 | `ScholarBot` | 3.7 KB linear models (`<1 ms`) | `53.5%` | `43.2%` *(44g)* |
| 2 | `AxonBot` | 767 KB ResNet value + set-context ranker (`~1 ms`) | `58.6%` | `36.4%` *(44g)* |
| 3 | `BumblebeeBot` (`:hybrid`) | Local MiniLM text embeddings + structured features | `60.9%` | `45.5%` *(44g)* |
| 4b | `Bumblebee-ISMCTS-v3` | Text-aware ranker + 6-world tactical ISMCTS | `67.4%` (`16–1` swp) | `43.5%` *(224g, `97–126–1`)* |
| 5 | `EntityBot-v1` (0 search) | Single-pass 3-layer Entity-Attention Transformer | `63.6%` (`8–2` swp) | — *(beat Rung 3 `56.8%`)* |
| 6a | `Ultimate-Cross-ISMCTS` | 5-layer `Mega-M/L-v18` + `BB-v3` + `0.4049 LL` Value + 12w ISMCTS | **`69.8%`** (`9–1` swp) | `47.1%` *(224g, `105–118–1`)* |
| **6b** | **`Ultimate-ST-v2`** | **Super-Teacher distillation (`ST-L/M` + `BB-v4` + `93.6%` Noul) + 16w ISMCTS** | `67.4%` (`8–1` swp) | **`55.80%` *(224g, `125–99–0`, `23–10` swp, `p=0.035`)*** |
| **7** | **`Ultimate-Link-v4`** | **`EntityLinkBot-L/M` (`0.0677` KL, 32 ent, structural links) + `BB-v6` + 16w** | — *(beat R6b `58.3%` OOD SP)* | `49.55%` *(224g; **672g R6b–R7 pooled: `348–322–2` / `51.94%`, `50–37` swp**)* |

### True zero-shot generalization on 85 locked never-seen cards (`0%` overlap with all 31 training decks)

Evaluated on 6 brand-new 60-card decks across 3 never-seen archetypes (**Izzet Spellslinger vs. Selesnya Tokens**, **Mono-Black Devotion vs. Boros Humans**, **Golgari Rock vs. Simic Flash Ramp**; 85 unique non-basic cards):

| Evaluation on 85 Locked Never-Seen Cards | `Izzet vs Selesnya` | `Mono-B vs Boros` | `Golgari vs Simic` | **Pooled** | **Sweeps** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`EntityLink-L` (Rung 7, 0 search) vs. `ST-L` (Rung 6b, 0 search)** *(72g)* | **`13–11` (`54.2%`)** | **`12–12` (`50.0%`)** | **`17–7` (`70.8%`)** | **`42–30–0` (`58.3%`)** | **`8–2`** |
| **`Ultimate-Link-v4` (Rung 7, `$0`) vs. Cloud `Jev v18`** *(144g)* | **`25–23` (`52.1%`)** | **`24–24` (`50.0%`)** | `22–26` (`45.8%`) | **`71–73–0` (`49.31%`)** | **`11–12`** |
| `Ultimate-ST-v3` (Rung 6b, `$0`) vs. Cloud `Jev v18` *(144g)* | `18–30` (`37.5%`) | `22–26` (`45.8%`) | **`27–21` (`56.3%`)** | `67–77–0` (`46.53%`) | `8–13` |
| **`Ultimate-ST-v3` (Local, `$0`) vs. `Heuristic`** *(72g)* | **`12–12` (`50.0%`)** | **`16–8` (`66.7%`)** | **`17–7` (`70.8%`)** | **`45–27–0` (`62.5%`)** | **`12–3`** |

### Automated deck tuning (`PremeMl.DeckLab`) — live `$0` tuning verified by Cloud `Jev v18`

Starting from `OOD Simic Flash Ramp` against `OOD Golgari Rock + OOD Izzet Spellslinger`, `DeckLab` identified the two lowest-IWD cards (`Merfolk Trickster` `-15.0 pp`, `Trygon Predator` `-11.1 pp`), screened 8 card swaps at `$0` on fast `Axon-v3` (432 games), composed 4 non-conflicting upgrades, and verified on fresh holdout seeds:

| Verification Pilot (48 fresh paired games each) | Base Deck | DeckLab-Tuned (4 swaps) | Delta | Paired Flips (McNemar `p`) |
| --- | ---: | ---: | ---: | ---: |
| **Local Rung 7 `Ultimate-Link-v4` (`$0`)** | `15–30` (`33.3%`) | **`20–24` (`45.5%`)** | **`+12.2 pp`** | `+9 / -4` (`p = 0.2668`) |
| **Independent Cloud `Jev v18`** | `11–37` (`22.9%`) | **`22–26` (`45.8%`)** | **`+22.9 pp`** | **`+12 / -1` (`p = 0.0034`)** |

See [docs/ELIXIR_ML_RESULTS.md](docs/ELIXIR_ML_RESULTS.md) for the complete technical report across **7,500+ games**—including Rung 1–7 validation curves, self-distillation drift vs. Jev-grounded Super-Teacher findings, the full 10-gen Zero-Imitation Pure RL learning curve, OOD generalization analysis, and `DeckLab` telemetry tables.

## Try it

Requires Elixir 1.20, Erlang/OTP 29, and Git. EXLA is configured in [config/config.exs](config/config.exs) with `preferred_clients: [:cuda, :host]`, so it automatically accelerates on CUDA GPUs when EXLA is compiled with `XLA_TARGET=cuda13` and falls back seamlessly to CPU (`:host`) on machines without a GPU.

### Run the offline test suite (no replays, card data, GPU, or API keys needed)

Requires a local PREME checkout at commit `ae2bb8c` or later via `PREME_PATH` (and local `preme-agents` via `PREME_AGENTS_PATH`); the GitHub `ref:` pins in `mix.exs` / `native/mix.exs` stay unchanged until those commits are published, and `preme-ml` fails at application startup if given an older PREME.

```sh
PREME_PATH=../preme PREME_AGENTS_PATH=../preme-agents mix format --check-formatted
PREME_PATH=../preme PREME_AGENTS_PATH=../preme-agents MIX_ENV=test mix test --warnings-as-errors
```

This runs the offline test suite: verifying hidden-information legality (including face-down morph masking and sort-order invariance), deal-level train/val splits, skip-reason accounting, `TeacherBridge` divergence rejection, compiling and running Scholar, Axon, Bumblebee, EntityBot, and Rung 7 `EntityLinkBot` models, `NativeNN` training/search/self-play, and end-to-end `DeckLab` playtesting, 17Lands card-impact telemetry, and greedy tuning.

### Run the local playtesting & A/B swap CLI (`mix preme_ml.playtest`)

```sh
# Instant offline smoke test with 17Lands-style OH WR / GIH WR / IWD card attribution
mix preme_ml.playtest --demo --pairs 4 --card-report

# Compare paired-seed card swaps on real decks against an opponent gauntlet ($0)
mix preme_ml.playtest \
  --deck path/to/deck.yaml \
  --against path/to/opp1.yaml --against path/to/opp2.yaml \
  --swap "Merfolk Trickster:3 -> Strangleroot Geist:3" \
  --pilot axon --model models/axon_v3.etf \
  --pairs 20 --card-report
```

### Train a bot and run a match

To train on your own recorded `.json.gz` replays from PREME Agents (for example, in `iex -S mix`):

```elixir
# 1. Extract pre-decision v2 datasets (32 entities + opp GY + structural option-to-entity links)
PremeMl.RowCheck.check_batch!("path/to/run_dir", {matches, setup})
ds = PremeMl.Dataset.extract(["path/to/run_dir"], collect_entities?: true, entity_version: :v2)
PremeMl.Dataset.save!(ds, "tmp/v2_chunk.etf")

# 2. Train a Rung 7 EntityLinkBot Transformer via low-RAM streaming
encoder = PremeMl.BumblebeeBot.load_encoder(offline: false)
bundle = PremeMl.EntityLinkBot.train_from_chunks(encoder, [%{path: "tmp/v2_chunk.etf"}], "tmp/v2_chunk.etf", card_store: setup[:card_store])
runtime = PremeMl.EntityLinkBot.compile_runtime(bundle, encoder)
scorer = PremeMl.EntityLinkBot.scorer(runtime)

# 3. Play on PREME Agents' built-in synthetic demo decks
{deck1, deck2, setup} = PremeAgents.Demo.setup()

{:ok, result} =
  PremeAgents.play(
    deck1,
    deck2,
    [
      seed: 42,
      seat1_backend: :local,
      seat1_name: "EntityLink",
      seat1_model: "preme-ml/entity-link",
      seat1_client_opts: [local_scorer: scorer],
      seat2_backend: :heuristic
    ] ++ setup
  )
```

For fast local CPU-only experimentation without downloading MiniLM, substitute `PremeMl.ScholarBot` or `PremeMl.AxonBot` (see `test/` for compact examples).

## Where to start

- [Features](lib/preme_ml/features.ex) — deck-agnostic, hidden-information-safe board, option, and yes/no feature extraction.
- [EntityFeatures](lib/preme_ml/entity_features.ex) — per-object visible entity extractor (`v1` 24×24 and `v2` 32×28 + `opp_gy` + card-name-free Option-to-Entity structural links, morph-safe).
- [Dataset](lib/preme_ml/dataset.ex) — parallel `.json.gz` replay extractor with deal-level `(matchup_id, seed)` splits, explicit skip-reason accounting, pre-decision alignment, `entities_only?` low-RAM mode, and `entity_version: :v2`.
- [ScholarBot](lib/preme_ml/scholar_bot.ex) — Rung 1 linear value, move-ranking, and binary models.
- [AxonBot](lib/preme_ml/axon_bot.ex) — Rung 2 neural value network, cross-option move ranker, and binary network.
- [BumblebeeBot](lib/preme_ml/bumblebee_bot.ex) — Rung 3 local MiniLM text encoder with `:text_only` and `:hybrid` scoring heads (low-VRAM streaming trainer).
- [EntityBot](lib/preme_ml/entity_bot.ex) — Rung 5 multi-head Entity-Attention Value & Cross-Attention Policy Transformers, streaming low-RAM chunk trainer, and `blend_scorers/1` ensembling.
- [EntityLinkBot](lib/preme_ml/entity_link_bot.ex) — Rung 7 Structurally-Grounded Option-to-Entity Link Transformer (`32` entities + `opp_gy` + `:u8` structural link cross-attention bias & source/target entity gather).
- `IsmctsBot`, `MctsBot`, `SelfPlay`, `PureRl` — retired and removed from `lib/` (available in git at `b2c6209`).
- [DeckLab](lib/preme_ml/deck_lab.ex) & [`mix preme_ml.playtest`](lib/mix/tasks/preme_ml.playtest.ex) — automated `$0` paired-seed A/B card-swap evaluator, exact McNemar p-values, 17Lands OH/GIH/IWD card telemetry, and two-stage deck tuner.
- [Bench](lib/preme_ml/bench.ex) — resumable, exception-safe mirror-paired arena runner with `.json.gz` replay recording.
- [Learn ML with PREME ML](learn/README.md) — 10-lesson hands-on ML curriculum for expert programmers with little to no ML background (including integrated math foundations, 60 visual aids, and runnable ExUnit exercises via `mix preme_ml.learn`).
- [Evaluation report](docs/ELIXIR_ML_RESULTS.md) — historical (unreliable) results, ablations, pure-RL curves, OOD generalization, and `DeckLab` tuning logs across 7,500+ games.

## Unofficial notice and dependencies

PREME ML is an unofficial, independent project. Wizards of the Coast and Scryfall do not sponsor or endorse it. *Magic: The Gathering* and associated materials belong to their respective owners.

Mix fetches dependencies separately, each under its own license: [preme-agents](https://github.com/PASDSALT/preme-agents) (MIT, pinned at `a028278`, pulling [preme](https://github.com/PASDSALT/preme) at `2a308c8`), plus [nx](https://hex.pm/packages/nx), [exla](https://hex.pm/packages/exla), [axon](https://hex.pm/packages/axon), [polaris](https://hex.pm/packages/polaris), [scholar](https://hex.pm/packages/scholar), [bumblebee](https://hex.pm/packages/bumblebee), and [jason](https://hex.pm/packages/jason) from Hex (all Apache 2.0), along with their transitive dependencies.

See [engine-native decisions](docs/NATIVE_STATE.md) for indexed replay labels, structured observations and action previews.

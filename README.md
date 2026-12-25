# PREME ML

**PREME ML** is a pure-Elixir machine learning, tactical search, and automated deck-playtesting library for *Magic: The Gathering*, built on [PREME](https://github.com/PASDSALT/preme) (Pat's Really Excellent Magic Engine) and paired with [PREME Agents](https://github.com/PASDSALT/preme-agents). Using Elixir's numerical stack (**Nx**, **EXLA**, **Axon**, and **Polaris**), it trains and runs local neural networks that score legal moves and estimate who is winning a game—directly from the engine's structured board state, on CPU or CUDA GPU, at `$0` per game and with no external API calls.

The repository contains two connected layers: a standalone [`native/`](native/README.md) package (`:preme_native`) that turns PREME's player-scoped views and compiled card mechanics into a card-name-free graph with lightweight CPU baselines, and the parent `PremeMl` library that adds a Relational Graph-Transformer (`PremeMl.NativeNN`), hidden-information-safe tactical lookahead, league self-play (expert iteration), strict replay verification, and automated paired-seed deck testing (`PremeMl.DeckLab` / `mix preme_ml.playtest`).

> **Note:** PREME ML is a training, inference, verification, and playtesting library—not a playable game client, card database, or web UI. It does not bundle pre-trained model weights, replay datasets, or card data. The offline tests and demo playtester run on synthetic decks; certifying recordings or testing real decks requires locally prepared checkouts of [PREME](https://github.com/PASDSALT/preme) and [PREME Agents](https://github.com/PASDSALT/preme-agents) plus local deck files.

## Why this exists

[PREME](https://github.com/PASDSALT/preme) enforces *Magic: The Gathering*'s rules, [PREME Oracle](https://github.com/PASDSALT/preme-oracle) verifies those rules independently, and [PREME Agents](https://github.com/PASDSALT/preme-agents) plays full games using either a built-in heuristic bot or hosted AI decision models. That leaves a wide gap between two extremes:

- **The hand-written heuristic** runs locally for free in under a millisecond, but makes rigid, predictable mistakes on complex boards and cannot learn from experience.
- **Hosted cloud models** play much stronger Magic, but require API keys, network latency, and per-game spend—and only see text descriptions of the board rather than the engine's exact structured state.

Building local machine learning for a real *Magic* rules engine runs into three common failure modes:

1. **Parsing text menus and memorizing card names breaks on unseen cards.** Reading formatted English prose loses exact links between abilities, sources, and targets, and models that rely on card names fall apart as soon as a deck includes cards they were not trained on.
2. **Hidden information and naive lookahead silently corrupt results.** Letting a model or search routine peek at an opponent's hidden hand or library invalidates evaluation, and careless lookahead can quietly swallow engine rejections or cancelled payments instead of surfacing them.
3. **Unchecked replays and noisy win rates create false progress.** Training on recordings with label mismatches, missing combat steps, split leakage across mirrored games, or unverified engine revisions can make a model look strong offline while failing in real games.

PREME ML is built around the opposite principles:

- **Engine-native, card-name-free representations.** Instead of scraping text prompts, policies read a structured graph built directly from PREME's player-scoped projection and compiled ability instructions—with zero card names, zero rules prose, and zero object-ID magnitudes—and score the exact engine action terms directly.
- **Hidden-information-safe search and self-play.** Lookahead never receives the true `%Preme.GameState{}`. It samples hidden-information-consistent worlds through `Preme.Determinize.sample/4`, rolls forward directly on `Preme.Engine` with the neural policy playing both sides, and discards any branch where determinization or stepping fails.
- **Verified training data and statistical promotion gates.** Local teacher recordings are admitted only after replaying raw engine attempts from clean, approved revisions and splitting strictly by deal `(matchup_id, seed)` so mirrored games never leak across train and validation. Self-play promotion requires zero failures and statistically significant paired-seed wins, and `PremeMl.DeckLab` applies the same paired-seed discipline to deck testing.

## How it works

PREME ML splits the stack into four pieces:

- **Engine-native core ([`native/`](native/README.md), `:preme_native`).** A standalone Elixir package that depends only on `preme`—no Nx, EXLA, Axon, or `preme-agents` required. [`State`](native/lib/preme_ml/native/state.ex) and [`IR`](native/lib/preme_ml/native/ir.ex) convert a player's legal view and compiled card abilities into a graph of visible objects, stats, keywords, mana, stack order, combat, attachments, and targets. Any model implements one minimal contract—`fn request -> [logit, ...] end`—returning one score per legal engine action. The package also wraps determinized world sampling ([`World`](native/lib/preme_ml/native/world.ex)), engine playouts ([`Playout`](native/lib/preme_ml/native/playout.ex)), engine-verified recording ([`Record`](native/lib/preme_ml/native/record.ex)), rollout relabeling ([`Rollout`](native/lib/preme_ml/native/rollout.ex)), and small CPU baselines ([`Ranker`](native/lib/preme_ml/native/ranker.ex), [`GraphPolicy`](native/lib/preme_ml/native/graph_policy.ex)).
- **Relational Graph-Transformer, runtime, and search (`PremeMl.NativeNN`).** [`Tensorizer`](lib/preme_ml/native_nn/tensorizer.ex) packs the visible board graph—players, visible cards, legal moves, and directed relationships like blocks, attachments, and targets—into fixed-shape dense tensors without card names or raw object IDs. [`Model`](lib/preme_ml/native_nn/model.ex) runs a shared Graph-Transformer trunk with two outputs: a **Value head** that estimates who is winning, and a **Policy head** that gathers each move's source and target cards, inspects the rest of the board, and compares competing legal moves against one another. [`Runtime`](lib/preme_ml/native_nn/runtime.ex) compiles fixed tensor buckets once on EXLA (CPU or CUDA), [`BatchServer`](lib/preme_ml/native_nn/batch_server.ex) batches requests across concurrent games to keep GPUs busy, and [`Search`](lib/preme_ml/native_nn/search.ex) adds value-bootstrapped tactical lookahead on contested combat, targeting, stack, and low-life decisions.
- **Supervised training, recording certification, and self-play.** [`RecordingGate`](lib/preme_ml/recording_gate.ex), [`RowVerifier`](lib/preme_ml/row_verifier.ex), and [`RowCheck`](lib/preme_ml/row_check.ex) certify local v4 replay bundles from clean approved revisions, independently replay every raw engine attempt to verify visible inputs and labels, and save receipt-bound train/validation splits (`checked-rows.etf` and `row-check.json`). [`Trainer`](lib/preme_ml/native_nn/trainer.ex) trains the policy and value heads together from verified games, and [`ExpertIteration`](lib/preme_ml/native_nn/expert_iteration.ex) runs league self-play—relabeling contested positions with tactical lookahead and promoting a new generation only when it finishes with zero failures, completes at least 90% of pairs, beats the incumbent on a one-sided paired sign test (`p <= 0.05`), and stays within 5 percentage points of the incumbent against the heuristic baseline. [`RunLedger`](lib/preme_ml/run_ledger.ex) and [`Triage`](lib/preme_ml/triage.ex) track batch runs durably and cluster/verify reproducer bundles whenever a game fails.
- **Automated deck playtesting ([`PremeMl.DeckLab`](lib/preme_ml/deck_lab.ex) & [`mix preme_ml.playtest`](lib/mix/tasks/preme_ml.playtest.ex)).** Runs mirror-paired matches locally at `$0` API cost, reports per-card impact stats (opening-hand win rate, games-in-hand win rate, improvement when drawn, play rate, and mulligan/mana-screw/flood rates), evaluates A/B card swaps on identical shuffle seeds with exact two-sided McNemar `p`-values, and supports two-stage coarse-screen → holdout-verify deck tuning.

A compiled neural seat plugs directly into the engine-native match runner (with or without tactical lookahead):

```elixir
alias PremeMl.Native
alias PremeMl.NativeNN.{Match, Runtime, Trainer}

bundle = Trainer.init_bundle(preset: :tiny)
rt = Runtime.compile(bundle)

# Single-pass neural seat or Value-Bootstrapped Search seat vs. PREME's heuristic
policy_seat = Runtime.seat(rt)
search_seat = Match.search_seat(rt, worlds: 4, horizon: 6)

# `store` is a Preme.CardStore and `decks` maps %{a: cards_a, b: cards_b}
game = Match.play(store, decks, %{a: policy_seat, b: Native.seat(:teacher)}, seed: 88)
```

## Try it

Requires Elixir 1.20, Erlang/OTP 29, and Git. CPU EXLA works out of the box; `config/config.exs` selects CUDA automatically when available and falls back to CPU host execution.

### Point at local PREME and PREME Agents checkouts

The published GitHub dependency defaults in `mix.exs` (`preme` at `2a308c8` and `preme-agents` at `a028278`) predate newer engine features checked at startup (`PremeMl.Native.PremeCompat` requires `preme` `ae2bb8c` or later) and cannot certify recordings.

First set `PREME_PATH` and `PREME_AGENTS_PATH` to clean local checkouts of `preme` at `3278bf9` and `preme-agents` at `6c6f377` (the revisions pinned in `PremeMl.RecordingGate.production_revisions/0`):

```sh
export PREME_PATH=/path/to/preme
export PREME_AGENTS_PATH=/path/to/preme-agents
```

### Install dependencies and run tests

Run `mix deps.get` and `mix test` at the repository root and separately inside `native/`:

```sh
mix deps.get
mix test

(cd native && mix deps.get && mix test)
```

To run the self-contained engine-native example (builds a synthetic card store, records a game, trains a small CPU policy, and plays a fresh deal with no GPU, pretrained weights, or card downloads):

```sh
(cd native && mix run examples/play.exs)
```

Pass `graph` or `rollout` after `examples/play.exs` to try the one-hop CPU graph policy or simulated-outcome rollout relabeler (see [native/README.md](native/README.md)).

### Run a quick deck playtest (no card downloads or API keys)

Test `PremeMl.DeckLab` immediately on PREME Agents' built-in synthetic 60-card decks:

```sh
mix preme_ml.playtest --demo --pairs 4
```

With a locally prepared PREME checkout and deck files (`.yaml` or MTGO `.txt`), evaluate a deck or compare paired-seed A/B card swaps with a per-card impact table:

```sh
mix preme_ml.playtest \
  --preme-root "$PREME_PATH" \
  --deck path/to/deck.yaml \
  --against path/to/opponent.yaml \
  --swap "Card A:2 -> Card B:2" \
  --pairs 16 --card-report

mix help preme_ml.playtest
```

### Certifying recordings for training

Before extracting training data from local recordings, read [Recording verification](docs/RECORDING_VERIFICATION.md). `PremeMl.RowCheck.check_batch!/2` verifies each replay and its v4 attempt bundle against clean approved checkouts and binds the resulting train/validation splits to `row-check.json` and `checked-rows.etf`. Treat private attempt bundles, checked rows, and receipts as trusted local files—never decode untrusted external `.etf` files.

## Where to start

### Engine-native core (`native/`)

- [Engine-native players guide](native/README.md) — walkthrough of the standalone `:preme_native` package, scorer contract, CPU graph policy, and rollout labeler.
- [Native](native/lib/preme_ml/native.ex) and [State](native/lib/preme_ml/native/state.ex) — `Preme.Playtest.Policy` adapter and structured player-view graph builder.
- [IR](native/lib/preme_ml/native/ir.ex) and [Choices](native/lib/preme_ml/native/choices.ex) — card-name-free compiled-ability feature extraction and prompt coverage.
- [World](native/lib/preme_ml/native/world.ex), [Playout](native/lib/preme_ml/native/playout.ex), and [Record](native/lib/preme_ml/native/record.ex) — hidden-information-safe determinization, engine playouts, and verified trace recording.
- [Ranker](native/lib/preme_ml/native/ranker.ex), [Graph](native/lib/preme_ml/native/graph.ex), [GraphPolicy](native/lib/preme_ml/native/graph_policy.ex), and [Rollout](native/lib/preme_ml/native/rollout.ex) — CPU sparse baselines and simulated-outcome relabeling.
- [Example script](native/examples/play.exs) — end-to-end offline synthetic-deck example.

### Neural models, search, and training (`lib/preme_ml/native_nn/`)

- [Tensorizer](lib/preme_ml/native_nn/tensorizer.ex) and [Model](lib/preme_ml/native_nn/model.ex) — permutation-invariant graph tensorizer and shared-trunk Relational Graph-Transformer in Axon/Nx.
- [Runtime](lib/preme_ml/native_nn/runtime.ex) and [BatchServer](lib/preme_ml/native_nn/batch_server.ex) — compiled EXLA inference runtime and cross-game micro-batching `GenServer`.
- [Search](lib/preme_ml/native_nn/search.ex) and [Match](lib/preme_ml/native_nn/match.ex) — value-bootstrapped tactical lookahead and mirror-paired arena driver.
- [Trainer](lib/preme_ml/native_nn/trainer.ex), [TeacherBridge](lib/preme_ml/native_nn/teacher_bridge.ex), and [ExpertIteration](lib/preme_ml/native_nn/expert_iteration.ex) — joint policy/value trainer, verified replay bridge, and league self-play with paired-seed promotion gates.

### Verification, playtesting, and diagnostics (`lib/preme_ml/`)

- [RecordingGate](lib/preme_ml/recording_gate.ex), [RowVerifier](lib/preme_ml/row_verifier.ex), and [RowCheck](lib/preme_ml/row_check.ex) — v4 bundle certification, independent attempt-by-attempt replay verification, and receipt-bound batch loading.
- [DeckLab](lib/preme_ml/deck_lab.ex), [Bench](lib/preme_ml/bench.ex), and [`mix preme_ml.playtest`](lib/mix/tasks/preme_ml.playtest.ex) — paired-seed deck playtesting, 17Lands-style card impact reports, A/B swaps, and mirror-paired evaluation series.
- [RunLedger](lib/preme_ml/run_ledger.ex) and [Triage](lib/preme_ml/triage.ex) — durable resumable batch execution ledgers and automated failure clustering/verification.

### Documentation and history

- [Recording verification](docs/RECORDING_VERIFICATION.md) — required provenance checks, attempt replay verification, and limits for local teacher recordings.
- [Historical results](docs/ELIXIR_ML_RESULTS.md) — archive of earlier experiments predating the engine-native architecture and current recording checks (kept for reference only; do not use as baselines). The former dataset extractor, five earlier bots, lessons, and exercises last shipped together at commit `ea179ca` (and earlier search/pure-RL prototypes at `b2c6209`).

## Unofficial notice and dependencies

PREME ML is an unofficial, independent project. Wizards of the Coast and Scryfall do not sponsor or endorse it. *Magic: The Gathering* and associated materials belong to their respective owners.

Mix fetches dependencies separately, each under its own license: [preme-agents](https://github.com/PASDSALT/preme-agents) (MIT, pinned at `a028278`, pulling [preme](https://github.com/PASDSALT/preme) MIT at `2a308c8`, [yaml_elixir](https://hex.pm/packages/yaml_elixir) MIT, and [yamerl](https://hex.pm/packages/yamerl) BSD 2-Clause), plus [nx](https://hex.pm/packages/nx), [exla](https://hex.pm/packages/exla), [axon](https://hex.pm/packages/axon), [polaris](https://hex.pm/packages/polaris), and [jason](https://hex.pm/packages/jason) from Hex (all Apache 2.0), along with their transitive dependencies.

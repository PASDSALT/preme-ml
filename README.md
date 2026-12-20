# PREME ML

**PREME ML** is a set of local, pure-Elixir machine learning bots that play *Magic: The Gathering* on [PREME](https://github.com/PASDSALT/preme) (Pat's Really Excellent Magic Engine), plugging directly into [PREME Agents](https://github.com/PASDSALT/preme-agents). Built with Elixir's numerical and ML stack (**Nx**, **EXLA**, **Scholar**, **Axon**, **Polaris**, and **Bumblebee**), the bots learn from recorded replays of hosted decision models (TypeSafe Jev and Google Gemini Decisions) and then run **100% locally on CPU** with zero API calls and `$0` per game.

> **Note:** PREME ML is a training, inference, and benchmarking library—it does not include pre-trained model weights, recorded replay datasets, card databases, or a web UI. The test suite runs offline using synthetic data and PREME Agents' built-in demo decks; training new models requires recorded `.json.gz` replays from PREME Agents, and benchmarking with real cards requires a locally prepared PREME checkout and deck files.

## Why this exists

In [PREME Agents](https://github.com/PASDSALT/preme-agents), there is a wide gap between the two built-in kinds of players:

- **The hand-written heuristic bot** runs locally for free in under a millisecond, but makes rigid, predictable mistakes on tricky boards.
- **Hosted decision models** (like TypeSafe Jev and Google Gemini Decisions) play much stronger Magic, but require API keys, network requests, and per-game spend.

PREME ML asks a direct question: **how strong can a purely local, Elixir-native ML player get on CPU—with zero cloud calls—and how much does each step up in complexity actually buy?**

Instead of jumping straight to one big black-box model, PREME ML climbs a four-step ladder—starting with a 3.7 KB linear model and adding small neural networks, a local text-reading transformer, and short-horizon tactical search on the real rules engine—testing each rung head-to-head against the previous rung, the built-in heuristic, and full-strength hosted Jev.

## How it works — the 4-rung ladder

Each bot learns the same three kinds of Magic choices from recorded replays: estimating *who is winning* from the current board (a value model), ranking *which legal move to take* (a policy model), and answering *yes-or-no questions* such as mulligans, optional triggers, and extra costs. Every rung plugs into PREME Agents through its `:local` scorer callback:

1. **Rung 1 — Classical linear models ([`PremeMl.ScholarBot`](lib/preme_ml/scholar_bot.ex)).** Built with Scholar and Nx on top of hand-crafted board and move numbers (life totals, creatures, mana, card types, and combat cues—with no card names). The entire trained bundle fits in **3.7 KB**, makes decisions in **under 1 ms**, and already beats the built-in heuristic bot (`53.5%` win rate).
2. **Rung 2 — Small neural networks ([`PremeMl.AxonBot`](lib/preme_ml/axon_bot.ex)).** Built with Axon and Polaris. Replaces the linear models with small neural networks—including a move ranker that looks at all legal options together so each move is judged against the alternatives available on that exact turn rather than in isolation. Fits in **767 KB**, runs in **~1 ms per decision**, and climbs to **`58.6%`** against the heuristic bot.
3. **Rung 3 — Reading card text locally ([`PremeMl.BumblebeeBot`](lib/preme_ml/bumblebee_bot.ex)).** Numbers alone cannot tell what an unfamiliar card's rules text actually does (such as a counterspell versus a board wipe). Rung 3 loads a small local sentence-embedding model (`sentence-transformers/all-MiniLM-L6-v2` via Bumblebee) to read the board summary and each candidate move's text, caching repeated text in ETS for speed. It supports both `:text_only` mode (reading text with zero hand-crafted numbers) and `:hybrid` mode (combining text understanding with Rung 2's numerical features), lifting play to **`60.9%`** against the heuristic and swinging text-heavy control matchups.
4. **Rung 4 — Tactical lookahead on the real rules engine ([`PremeMl.IsmctsBot`](lib/preme_ml/ismcts_bot.ex)).** On high-leverage tactical moments—declaring attackers or blockers, choosing targets, fighting over spells on the stack, or checking for lethal at low life—the bot takes its top candidate moves, deals out several plausible hidden hands and library orders, simulates each move forward a few steps directly on `Preme.Engine`, and scores the resulting boards with Rung 2's neural board evaluator. Paired with Rung 3's text-aware move ranker, this reaches **`67.4%`** against the heuristic (**`78.1%`** on completely unseen *Foundations* decks) and takes **`43.5%`** of games off full-strength hosted **Jev v18** across 224 games—faster than the cloud API (`97 ms` vs. `107 ms` per decision) at `$0` per game.

## Fair play and evaluation

Machine learning game bots are easy to fool accidentally—by peeking at hidden cards, memorizing specific decks, or overfitting to lucky shuffles. PREME ML guards against all three:

- **No peeking at hidden cards ([`PremeMl.Features`](lib/preme_ml/features.ex)).** Structured features read only public zones (battlefield, stack, graveyards, exile, life totals, and opponent hand *count*) plus the acting player's own hand. Automated tests swap the opponent's hidden cards and assert identical feature vectors. Lookahead search uses PREME Agents' hidden-information-safe shuffler to randomize the opponent's unseen hand and both libraries before simulating.
- **No card-name memorization or data leakage ([`PremeMl.Dataset`](lib/preme_ml/dataset.ex)).** Numerical features contain zero card-name lookup tables so bots transfer to decks they never trained on. Training and validation splits are separated strictly by whole game ID, and features are extracted from the board state *before* each decision is taken.
- **Mirror-paired matches ([`PremeMl.Bench`](lib/preme_ml/bench.ex)).** Bots are evaluated like duplicate bridge: every matchup and shuffle seed is played twice with seats swapped so deck advantage and draw luck cancel out. Suites span classic tournament matchups, cross-era pairings, and unseen *Foundations* decks.

## Headline results

Every rung beat the rung below it in direct mirror-paired head-to-head matches (`$0` local inference):

| Rung | Bot | What it adds | Model size | Speed | vs. Heuristic | vs. Jev v18 (44g slice) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `ScholarBot` | Linear models on board & move numbers | 3.7 KB | <1 ms | 53.5% | 43.2% |
| 2 | `AxonBot` | Small neural nets comparing all legal moves together | 767 KB | ~1 ms | 58.6% | 36.4% |
| 3 | `BumblebeeBot` (`:hybrid`) | Local text-reading transformer + numerical features | 453 KB + 90 MB MiniLM | ~84 ms | 60.9% | 45.5% |
| 4a | `IsmctsBot` + `AxonBot` | Tactical lookahead on `Preme.Engine` + neural value | 767 KB | ~38 ms | 63.6% | 45.5% |
| **4b** | **`IsmctsBot` + `BumblebeeBot`** | **Text-aware move ranking + tactical lookahead** | **1.2 MB + 90 MB MiniLM** | **80–115 ms** | **67.4%** (78.1% unseen) | **52.3%** (43.5% over 224g) |

Across the larger **224-game** pooled showdown across all 14 matchups, `Bumblebee-ISMCTS-v3` took **43.5%** of games off full-strength `Jev v18` (`97–126–1`, compared to `Heuristic`'s `36.7%` and `Gemini Decision 2`'s `32.9%` against earlier `Jev v4`) while running faster on CPU (`97 ms` vs. `107 ms` per decision). The larger 224-game figure is a more reliable estimate than the 44-game slice due to seed-block variance.

See [docs/ELIXIR_ML_RESULTS.md](docs/ELIXIR_ML_RESULTS.md) for the full report across 1,000+ games—including head-to-head rung ablations, statistical significance tests, and the engineering bugs uncovered along the way (replay timing leakage, rollout opponent-modeling traps, seed-block variance, and EXLA CPU performance lessons).

## Try it

Requires Elixir 1.20, Erlang/OTP 29, and a sibling [PREME Agents](https://github.com/PASDSALT/preme-agents) checkout at `../preme-agents` (as configured in [mix.exs](mix.exs)). EXLA is configured for CPU execution (`:host`) in [config/config.exs](config/config.exs)—no GPU is required.

### Run the offline test suite (no replays, card data, or API keys needed)

```sh
mix deps.get --check-locked
mix format --check-formatted
mix test --warnings-as-errors
```

This runs 7 tests across 3 files: verifying hidden-information safety in feature extraction, compiling and running Scholar, Axon, and Bumblebee models, testing weight save/load round-trips, and playing a full demo game between a trained `ScholarBot` + `IsmctsBot` and the built-in heuristic bot using PREME Agents' synthetic 60-card demo decks.

### Train a bot and run a match

To train on your own recorded `.json.gz` replays from PREME Agents (for example, in `iex -S mix`):

```elixir
# 1. Extract pre-decision training & validation datasets from recorded replay directories
ds = PremeMl.Dataset.extract(["path/to/run_dir"])

# 2. Train Rung 1 (Scholar) or Rung 2 (Axon) and build a :local scorer
bundle = PremeMl.AxonBot.train(ds)
runtime = PremeMl.AxonBot.compile_runtime(bundle)
base_scorer = PremeMl.AxonBot.scorer(runtime)

# 3. Optionally wrap with Rung 4 tactical lookahead
value_fn = fn vecs -> PremeMl.AxonBot.predict_value_batch(runtime, vecs) end
scorer = PremeMl.IsmctsBot.scorer(base_scorer, value_fn)

# 4. Play on PREME Agents' built-in synthetic demo decks
{deck1, deck2, setup} = PremeAgents.Demo.setup()

{:ok, result} =
  PremeAgents.play(
    deck1,
    deck2,
    [
      seed: 42,
      seat1_backend: :local,
      seat1_name: "Axon-ISMCTS",
      seat1_model: "preme-ml/axon-ismcts",
      seat1_client_opts: [local_scorer: scorer],
      seat2_backend: :heuristic
    ] ++ setup
  )
```

To run Rung 3 (`PremeMl.BumblebeeBot`), download and cache `sentence-transformers/all-MiniLM-L6-v2` once by calling `PremeMl.BumblebeeBot.load_encoder(offline: false)`; subsequent runs load from the local cache with `offline: true` (the default).

To run mirror-paired arena suites against real *Magic: The Gathering* decks with `PremeMl.Bench.load_suite/2` and `PremeMl.Bench.run_series/5`, point `PREME_ROOT` at a locally prepared [PREME](https://github.com/PASDSALT/preme) checkout (with imported card data) and `PREME_DECKS_ROOT` at a directory containing the deck YAML files.

## Where to start

- [Features](lib/preme_ml/features.ex) — deck-agnostic, hidden-information-safe board, option, and yes/no feature extraction.
- [Dataset](lib/preme_ml/dataset.ex) — parallel `.json.gz` replay extractor with game-level train/validation splits and pre-decision state alignment.
- [ScholarBot](lib/preme_ml/scholar_bot.ex) — Rung 1 linear value, move-ranking, and binary models.
- [AxonBot](lib/preme_ml/axon_bot.ex) — Rung 2 neural value network, cross-option move ranker, and binary network.
- [BumblebeeBot](lib/preme_ml/bumblebee_bot.ex) — Rung 3 local MiniLM text encoder with `:text_only` and `:hybrid` scoring heads.
- [IsmctsBot](lib/preme_ml/ismcts_bot.ex) — Rung 4 hidden-information-safe tactical lookahead on `Preme.Engine`.
- [Bench](lib/preme_ml/bench.ex) — mirror-paired arena runner with optional `.json.gz` replay recording.
- [Evaluation report](docs/ELIXIR_ML_RESULTS.md) — full results, ablations, and engineering lessons across 1,000+ games.

## Unofficial notice and dependencies

PREME ML is an unofficial, independent project. Wizards of the Coast and Scryfall do not sponsor or endorse it. *Magic: The Gathering* and associated materials belong to their respective owners.

Mix fetches dependencies separately, each under its own license: [preme-agents](https://github.com/PASDSALT/preme-agents) (MIT, currently via `../preme-agents`), plus [nx](https://hex.pm/packages/nx), [exla](https://hex.pm/packages/exla), [axon](https://hex.pm/packages/axon), [polaris](https://hex.pm/packages/polaris), [scholar](https://hex.pm/packages/scholar), [bumblebee](https://hex.pm/packages/bumblebee), and [jason](https://hex.pm/packages/jason) from Hex (all Apache 2.0), along with their transitive dependencies.

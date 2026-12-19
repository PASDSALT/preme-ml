# PREME ML

Classical and neural Elixir machine learning game-AI bots for [PREME](https://github.com/PASDSALT/preme) (*Magic: The Gathering*) built with **Nx**, **EXLA**, **Scholar**, **Axon**, **Polaris**, and **Bumblebee**, plugging directly into [PREME Agents](../preme-agents) via its `:local` scorer backend and hidden-information-safe determinizer.

## The 4-Rung Elixir ML Ladder

1. **Rung 1 — Classical Tabular ML ([`PremeMl.ScholarBot`](lib/preme_ml/scholar_bot.ex)):**
   - `Scholar.Preprocessing.StandardScaler` + `Scholar.Linear.LogisticRegression` Value model (`P(win | state)`)
   - Primal `Nx.LinAlg.solve` weighted Ridge centered-log-odds Policy ranker (`3.6 KB` total!)
   - `Scholar.Linear.RidgeRegression` binary (`noul`) model for mulligans, triggers, and optional costs
2. **Rung 2 — Deep Neural Policy + Value Network ([`PremeMl.AxonBot`](lib/preme_ml/axon_bot.ex)):**
   - Deep Residual Value Network (`58 -> 192 -> ResBlock(192) -> 96 -> 1`)
   - Set-Context Cross-Option Policy Network (encodes all `K` candidate options simultaneously with masked mean+max cross-option pooling, trained with winner-weighted KL distillation)
3. **Rung 3 — Local Pretrained Transformer "Mini-Jev" ([`PremeMl.BumblebeeBot`](lib/preme_ml/bumblebee_bot.ex)):**
   - Loads `sentence-transformers/all-MiniLM-L6-v2` locally via `Bumblebee.Text.text_embedding/3` + ETS memoization
   - Supports both `:text_only` (reading raw board & option text with zero manual features) and `:hybrid` (fusing transformer semantics with numerical board/combat features)
4. **Rung 4 — Hidden-Information-Safe Search + Learned Value ([`PremeMl.IsmctsBot`](lib/preme_ml/ismcts_bot.ex)):**
   - Uses `PremeAgents.Recorder`'s hidden-information-safe `determinize_fn` (reshuffling only opponent's unseen `{hand ++ library}` and viewer's library)
   - Simulates top-`B` policy candidates across `M` determinized worlds directly on `Preme.Engine` and scores leaf states with the learned `Axon` Value Network `V(s)`

## Hidden-Information & Generalization Design

- Every feature in [`PremeMl.Features`](lib/preme_ml/features.ex) is strictly deck-agnostic (zero card-name memorization) and reads only public zones plus the acting player's own hand (never opponent's hidden hand cards).
- All models are trained with strict game-level train/validation splits and evaluated inside the duplicate-bridge mirror-paired arena ([`PremeMl.Bench`](lib/preme_ml/bench.ex)) across Classics, Cross-Era, and Unseen Foundations decks.

## Benchmarks & Findings

See [docs/ELIXIR_ML_RESULTS.md](docs/ELIXIR_ML_RESULTS.md) for the full 4-rung evaluation across 1,000+ mirror-paired games (local `vs. Heuristic`, direct rung-over-rung ablations, and 512 recorded games `vs. Jev v18` across Classics, Cross-Era, and Unseen Foundations decks).

## Running Tests

```sh
mix format --check-formatted
mix test --warnings-as-errors
```

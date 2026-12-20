# Elixir ML Game-AI Ladder for PREME (*Magic: The Gathering*)

This report documents the six-rung pure-Elixir machine learning ladder and zero-imitation pure-RL benchmark built in `preme-ml` using **Nx**, **EXLA** (CPU + CUDA GPU), **Scholar**, **Axon**, **Polaris**, and **Bumblebee**, evaluated head-to-head against PREME's hand-crafted `Heuristic` engine, against each preceding ML rung, against full-strength hosted **`Jev v18`** (`jev-latest` + all 18 `preme-agents` harness iterations), and on **85 brand-new never-seen OOD cards** inside a duplicate-bridge mirror-paired arena across **5,500+ games**.

All models are strictly **hidden-information legal** (inspecting only public zones + the viewer's own hand, with face-down morph permanents masked as generic `2/2`s) and **zero card-name memorized** in structured features and entity rules-text signatures, trained with strict **game-level train/validation splits** (no game leaks across splits), and executed **100% locally at `$0` inference cost** via `preme-agents`'s pluggable `:local` scorer backend.

---

## 1. Architecture Summary — 6-Rung Ladder + Zero-Imitation Pure RL

1. **Rung 1 — Classical Tabular ML ([`PremeMl.ScholarBot`](../lib/preme_ml/scholar_bot.ex)):**
   - `Scholar.Preprocessing.StandardScaler` + `Scholar.Linear.LogisticRegression` state Value model (`58` features -> `P(win | s)`)
   - Primal $D \times D$ `Nx.LinAlg.solve/2` weighted Ridge centered-log-odds Policy ranker (`122` features: `58` state + `48` object-enriched option + `16` within-decision relative deltas)
   - `Scholar.Linear.RidgeRegression` (Cholesky) binary (`noul`) model for mulligans, optional costs, and triggers
   - Serialized weight size: **`3.7 KB`**, inference latency: **`<1 ms/decision`**
2. **Rung 2 — Deep Neural Policy + Value Network ([`PremeMl.AxonBot`](../lib/preme_ml/axon_bot.ex)):**
   - **Deep Residual Value Network (`V(s)`):** `58 -> 192 -> ResBlock(192) -> 96 -> 1` with `LayerNorm`, `SiLU`, and `Polaris.Optimizers.adamw`
   - **Set-Context Cross-Option Policy Network:** Encodes all $K \le 16$ legal options jointly with masked mean + max Set-Context pooling, trained via winner-weighted soft KL distillation from `Jev`/`Gemini` teacher distributions
   - **Binary (`noul`) MLP:** `66 -> 64 -> 32 -> 1`
   - Serialized weight size: **`767 KB`**, inference latency: **`1 ms/decision`**
3. **Rung 3 — Local Pretrained Transformer "Mini-Jev" ([`PremeMl.BumblebeeBot`](../lib/preme_ml/bumblebee_bot.ex)):**
   - Loads `sentence-transformers/all-MiniLM-L6-v2` (22M params, 384-dim L2-normalized mean-pooled BERT embeddings) locally via `Bumblebee.Text.text_embedding/3` with `EXLA` `Nx.Serving` + ETS memoization (`offline: true`)
   - Supports `:text_only` (pure raw text embeddings, zero manual features) and `:hybrid` (fusing `obs_emb`, `opt_emb`, `cos_sim(obs_emb, opt_emb)`, and `122`-dim structured features into a Set-Context scoring head), upgraded with host `Nx.BinaryBackend` packing + `:binary.part/3` row gathering + custom sample weighting for 50k+ decision GPU training
   - Head weight size: **`453 KB`** (+ `90 MB` cached MiniLM weights)
4. **Rung 4 — Hidden-Information-Safe Tactical Lookahead / ISMCTS ([`PremeMl.IsmctsBot`](../lib/preme_ml/ismcts_bot.ex)):**
   - Uses `PremeAgents.Recorder`'s hidden-information-safe `determinize_fn.(seed)` (reshuffling only opponent's unseen `hand ++ library` and viewer's library) with defensive zone-tuple normalization
   - On tactical decisions (`:attackers`, `:blockers`, `:targets`, non-empty stack `:priority`, combat `:priority`, and optional `low_life_main?: true` lethal/stabilize checks), simulates top-$B$ candidates across $M$ determinized worlds directly on `Preme.Engine`, stopping as soon as combat/stack settles
   - Evaluates all non-terminal leaves in a single static-padded `{16, ...}` batched `EXLA` call, fusing `prior_weight * log(pi) + value_weight * logit(Q)` plus exact `±6.0` forced win/loss terminal overrides
5. **Rung 5 — Multi-Head Entity-Attention Transformers ([`PremeMl.EntityFeatures`](../lib/preme_ml/entity_features.ex) & [`PremeMl.EntityBot`](../lib/preme_ml/entity_bot.ex)):**
   - Diagnosing Rung 4's 224-game losses to `Jev v18` revealed that across 10 standard matchups `Bumblebee-ISMCTS-v3` was already `48.4%` (`77–82–1`), while almost the entire gap came from 4 multi-card synergy matchups (`20–44` / `31.3%`: `2004 Affinity`, `Unseen Cats`, `Unseen Reanimator vs Tempo`, `Unseen Elves vs Reanimator`) where flat board aggregates couldn't see individual permanents or graveyard targets.
   - `EntityFeatures` extracts up to **24 visible game entities** (stack, non-basic battlefield, viewer hand, top graveyard synergy targets) × **24 live stats** + universal **card-name-free rules-text signatures** (strictly masking opponent hand and face-down morphs).
   - `EntityBot` builds a scalable **Multi-Head Self-Attention Value Transformer** (`CLS` + 24 entity tokens) and **Entity-to-Option Cross-Attention Policy Transformer** (each candidate option cross-attends directly to all 24 board/hand/stack/graveyard entities, followed by Set-Context pooling).
   - Trained at scale on an NVIDIA GeForce RTX 3070 (`EXLA cuda13`) via `EntityBot.train_from_chunks/4` (low-RAM streaming binary-packed trainer keeping peak RAM `<3.5 GiB` across **4,167 games / 230k+ value states / 166k+ policy decisions**).
6. **Rung 6 — Deep Cross-Paradigm Search, Cloud+Local Hybrid & Super-Teacher Distillation ([`PremeMl.MctsBot`](../lib/preme_ml/mcts_bot.ex), [`PremeMl.SelfPlay`](../lib/preme_ml/self_play.ex), & `EntityBot.blend_scorers/1`):**
   - **Rung 6a (`Ultimate-Cross-ISMCTS`):** Combined `Mega-M-v18`, `Mega-L-v18`, and `Bumblebee-Hybrid-v3` with 12-world tactical ISMCTS, reaching `69.8%` vs. `Heuristic` and `47.09%` (`105–118–1`) over 224 games vs. `Jev v18` (`+18.7 pp` on the 4 synergy matchups).
   - **Hybrid Super-Teacher (`Jev v18 + Local Entity-ISMCTS`):** Wrapping vanilla cloud `Jev v18` with our `0.4049` LogLoss local Entity Value ensemble + 12-world tactical ISMCTS beat vanilla `Jev v18` **`97–78–1` (`55.43%`, `11–2` sweeps, `p = 0.0225`)** over 176 fresh games at `$0` extra API cost.
   - **Rung 6b (`Ultimate-ST-v2` — Breaking `50%+` Purely Locally):** Auditing all 224 Rung 6a vs. `Jev v18` replays exposed 3 concrete leaks: (a) `24.6%` vs. `19.7%` mulligan rate from stale `v8–v15` `noul` weights, (b) blue control/tempo passivity, and (c) under-trained `Bumblebee-Hybrid-v3` (25k old decisions). Distilling the **175 `55.4%` Super-Teacher games** + **223 Rung 6a DAgger games** into `ST-M` (**`80.56%` Value acc**), `ST-L` (**`0.0840` Policy KL** + from-scratch pure-`v18` **`93.57%` Noul acc** via `reset_noul?: true`), and `Bumblebee-Hybrid-v4` (`50k` pure `v18 + Super-Teacher` decisions, **`0.0992` KL / `78.19%` top-1**) with 16-world tactical ISMCTS (`low_life_main?: true`) **beat full-strength cloud `Jev v18` `125–99–0` (`55.80%`, `23–10` mirror sweeps, `p = 0.035`) over 224 fresh unseen games at `$0` local inference!**
7. **Zero-Imitation Pure RL ([`PremeMl.PureRl`](../lib/preme_ml/pure_rl.ex)):**
   - Completely tabula rasa RL using **zero Jev replays, zero Gemini replays, zero Heuristic demonstrations, and zero Heuristic rollouts** — only exact binary win/loss `z ∈ {0, 1}` from `Preme.Engine`.
   - Combines strict game-ID `phash2` train/val splits, 60/40 historical self-play league scheduling, counterfactual Advantage-Weighted Regression (negative updates shifting mass off losing actions), and tactical-only pure-neural lookahead (`:attackers`, `:blockers`, `:targets`, and combat/non-empty-stack `:priority` — never empty-stack main phase).

---

## 2. Offline Validation Progression (Strict Game-Level 90/10 Split)

All Rung 5–6b Transformers are evaluated on the **exact same untouched `entity_v1.etf` held-out validation split** (`N = 10,465` Value states, `N = 7,873` Policy decisions, `N = 513` Noul decisions; zero game leakage).

| Model | Arch / Data | Value Acc | Value Brier | Value LL | Policy Top-1 | Policy KL | Noul Acc / Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| `Scholar-v2` (3.7 KB) | Linear, 44k | 72.68% | 0.1938 | — | 60.99% | 0.1989 | 83.12% / — |
| `Axon-v2` (766 KB) | ResNet+Set, 44k | 76.67% | 0.1514 | 0.4646 | 72.37% | 0.1330 | 89.94% / 0.1213 |
| `Axon-v3` (767 KB) | ResNet+Set, 60k | 77.17% | 0.1456 | 0.4369 | 74.06% | 0.1222 | 89.79% / 0.1065 |
| `Bumblebee-Hybrid-v2` | MiniLM+Set, 20k | — | — | — | 77.68% | 0.1042 | — |
| `Bumblebee-Hybrid-v3` | MiniLM+Set, 25k | — | — | — | — | 0.1096 | — |
| **`Bumblebee-Hybrid-v4`** | **MiniLM+Set, 50k pure `v18+ST`** | — | — | — | **78.19%** | **0.0992** | — |
| `EntityBot-v1` (1.4 MB) | `d=64, 4h, 2+1L`, 1,692g | 79.23% | 0.1424 | 0.4340 | 78.88% | 0.0915 | 91.23% / 0.0986 |
| `EntityBot-Large-v2` (6.1 MB) | `d=128, 8h, 3+2L`, 1,692g | 79.29% | 0.1439 | 0.4419 | 78.36% | 0.0930 | 91.23% / 0.0987 |
| `EntityBot-Mega-M` | `d=96, 6h, 3+2L`, 3,769g | 79.96% | 0.1374 | 0.4192 | 80.01% | **0.0836** | 92.79% / **0.0924** |
| **`EntityBot-Mega-L`** | **`d=128, 8h, 3+2L`, 3,769g** | `80.02%` | **0.1330** | **0.4049** | **80.02%** | 0.0844 | 92.98% / 0.0937 |
| **`EntityBot-ST-M`** | **Mega-M + Super-Teacher + DAgger** | **80.56%** | — | 0.4381 | 79.75% | 0.0860 | 91.03% *(pure v18)* |
| **`EntityBot-ST-L`** | **Mega-L + Super-Teacher + fresh Noul** | 79.36% | — | — | 79.73% | **0.0840** | **93.57%** / 0.0931 |

---

## 3. Live Arena Results — Full 6-Rung Progression

### 3a. Local Arena vs. `Heuristic` (11 Matchups, Exact `1_600_000` Ladder Seeds, `$0`)

| Rung | Bot | Games | Record (W-L-D) | Win % | Mirror Sweeps | Unseen Foundations |
|---|---|---:|---:|---:|---:|---:|
| Pure RL | `PureRL-G0-Random` (tabula rasa) | 44 | 6–36–2 | 14.3% | 0–15 | 2–14 (12.5%) |
| Pure RL | `PureRL-G7-SP` (0 imitation, `<1 ms`) | 88 | 40–47–1 | 46.0% | 7–10 | 16–16 (50.0%) |
| 3a | `Bumblebee-Text-v1` (0 manual features) | 44 | 20–24–0 | 45.5% | 6–8 | 6–10 (37.5%) |
| 1 | `Scholar-v2` (`3.7 KB` linear) | 87 | 46–40–1 | 53.5% | 9–6 | 16–16 (50.0%) |
| 2 | `Axon-v2` (`766 KB` ResNet + Set-Context) | 87 | 51–36–0 | 58.6% | 11–4 | 19–13 (59.4%) |
| 3b | `Bumblebee-Hybrid-v1` (MiniLM + Struct) | 87 | 53–34–0 | 60.9% | 11–2 | 19–13 (59.4%) |
| Ref | *`Jev v18` (Cloud Decision LLM)* | *110* | *69–40–1* | *63.3%* | — | *24–16 (60.0%)* |
| 4a | `Axon-ISMCTS-v2` (`Axon-v2` + Tactical Search) | 44 | 28–16–0 | 63.6% | 7–1 | 11–5 (68.8%) |
| 5 | `EntityBot-v1` (Single-pass Transformer, **0 search**) | 44 | 28–16–0 | 63.6% | 8–2 | 11–5 (68.8%) |
| 4b | `Bumblebee-ISMCTS-v3` (Hybrid + 6w Search) | 86 | 58–28–0 | 67.4% | 16–1 | 25–7 (78.1%) |
| 6b | `Ultimate-ST-v2` (Super-Teacher + 16w ISMCTS) | 44 | 29–14–1 | 67.4% | 8–1 | 12–4 (75.0%, 0 losing matchups) |
| **6a** | **`Ultimate-Cross-ISMCTS` (`Mega-M/L-v18` + `BB-v3` + 12w)** | **44** | **30–13–1** | **69.8%** | **9–1** | **13–3 (81.3%, 10/11 >=50%)** |

### 3b. Direct Head-to-Head Local Ablations (`$0`, Mirror-Paired)

| Ablation | Games | Record (W-L-D) | Win % | Sweeps | Key Takeaway |
|---|---:|---:|---:|---:|---|
| **`PureRL-G7-SP` (0 imitation) vs. `Scholar-v2` (Supervised)** | **44** | **24–20–0** | **54.5%** | **5–3** | **Tabula rasa Pure RL beats supervised linear ML (`9/11 >= 50%`)!** |
| `PureRL-G7-SP` (0 imitation) vs. `Axon-v2` (Supervised) | 44 | 15–29–0 | 34.1% | 2–9 | Exact imitation lift on identical 767 KB architecture |
| `Axon-v2` vs. `Scholar-v2` | 88 | 52–36–0 | 59.1% | 12–4 | Neural Set-Context beats linear |
| `Axon-ISMCTS-v2` vs. `Axon-v2` | 87 | 53–33–1 | 61.6% | 11–1 | Tactical search (`p = 0.0063`) |
| `Bumblebee-ISMCTS-v2` vs. `Bumblebee-Hybrid-v1` | 44 | 29–15–0 | 65.9% | 7–0 | Tactical search (`p = 0.0156`) |
| `EntityBot-v1` vs. `Bumblebee-Hybrid-v2` (0 search) | 44 | 25–19–0 | 56.8% | 4–1 | Entity-Attention beats Rung 3 (`3–1` Affinity, Cats, Draw-Go) |
| `Entity-MCTS-v2` (quiescent) vs. `EntityBot-v1` | 43 | 23–20–0 | 53.5% | 1–0 | Quiescence `+11.4 pp` over naive MCTS (`0` losing matchups) |
| `Entity-ISMCTS-v1` vs. `Bumblebee-ISMCTS-v3` | 44 | 23–21–0 | 52.3% | 3–2 | Single `EntityBot-v1` + search beats Rung 4 champ |
| `EntityBot-RL-Gen2` vs. `EntityBot-v1` (negative finding) | 88 | 34–53–1 | 39.1% | 1–11 | Naive self-play policy distillation regressed (see §7) |
| `Mega-Ensemble-SP` (pre-align) vs. `EntityBot-v1` (`3.1M`) | 88 | 41–46–1 | 47.1% | 7–9 | Won Classics `26–22`, lost Unseen/Affinity `11–21` due to `v8–v15` dilution |
| `Mega-v18-SP` (post-align) vs. `EntityBot-v1` (`3.1M`) | 88 | **45–43–0** | **51.1%** | **8–7** | **`+4.0 pp`** flip on exact same seeds (`55.2s` = `95.6 games/min`!) |
| `Mega-Deep-MCTS (:synergy)` vs. `Mega-Deep-ISMCTS (:tactical)` | 88 | 41–47–0 | 46.6% | 4–7 | `:tactical` beat `:synergy` (`7–1` in `2004-affinity`) |
| `Mega-Deep-ISMCTS` (pre-align) vs. `Bumblebee-ISMCTS-v3` (`3.3M`) | 88 | 39–48–1 | 44.8% | 5–10 | Stale `v8–v15` policy dilution on Goblins/Jund/Tempo |
| `Ultimate-Cross-ISMCTS` vs. `Bumblebee-ISMCTS-v3` (`3.3M`) | 87 | **45–41–1** | **52.3%** | **6–4** | **`+7.5 pp`** jump on exact same seeds via `v18` FT + Cross-Paradigm |
| **`Ultimate-ST-v2` vs. `Ultimate-Cross-ISMCTS`** | **87** | **44–42–1** | **51.2%** | **6–5** | **Super-Teacher + pure-`v18` Noul + `BB-v4` beats Rung 6a local champ** |

---

## 4. Grand Championship vs. Full-Strength Cloud `Jev v18`

### 4a. Pure-Elixir Local ML vs. `Jev v18` (224 Fresh Unseen Games Each, ALL 14 Matchups, `0` Fallbacks)

| Championship Bot | Seed Blocks | Games | Record (W-L-D) | Win % | Sweeps | 4 Synergy Matchups (64g) |
|---|---|---:|---:|---:|---:|---:|
| *Zero-Imitation `PureRL-G7-SP` (0 data)* | *`2M` (11m)* | *44* | *14–30–0* | *31.82%* | *1–9* | — |
| *Ref: `Gemini Decision 2` vs. `Jev v4`* | *Sprint 1* | *140* | *46–94–0* | *32.86%* | — | — |
| *Ref: `Heuristic` vs. `Jev v18`* | *`1_600_000`* | *110* | *40–69–1* | *36.70%* | — | — |
| Rung 4: `Bumblebee-ISMCTS-v3` | `2M + 3M` | 224 | 97–126–1 | 43.50% | 10–25 | 20–44 (**31.3%**) |
| Rung 6a: `Ultimate-Cross-ISMCTS` | `4M + 5M` | 224 | 105–118–1 | 47.09% | 14–20 | 32–32 (**50.0%**) |
| **Rung 6b: `Ultimate-ST-v2` (Batch 1)** | **`8M` (112g)** | **112** | **61–51–0** | **54.46%** | **9–4** | — |
| **Rung 6b: `Ultimate-ST-v2` (Batch 2)** | **`9M` (112g)** | **112** | **64–48–0** | **57.14%** | **14–6** | — |
| **Rung 6b: `Ultimate-ST-v2` POOLED** | **`8M + 9M`** | **224** | **125–99–0** | **55.80%** | **23–10 (`p=0.035`)** | **39–25 (60.9%, `+29.6 pp`!)** |

#### Per-Matchup 224-Game Progression (`Bumblebee-ISMCTS-v3` → `Ultimate-Cross-ISMCTS` → `Ultimate-ST-v2` vs. `Jev v18`, 16g/matchup)

| Matchup | Rung 4 (`BB-v3`) | Rung 6a (`Cross-v1`) | **Rung 6b (`Ultimate-ST-v2`)** | R6b vs R4 |
|---|---:|---:|---:|---:|
| `2004-affinity-vs-uw-control` ★ | 4–12 (25.0%) | 7–9 (43.8%) | **11–5 (68.8%)** | **+43.8 pp** |
| `classic-goblins-vs-elves` | 9–7 (56.3%) | 9–7 (56.3%) | **11–5 (68.8%)** | +12.5 pp |
| `unseen-reanimator-vs-tempo` ★ | 5–11 (31.3%) | 8–8 (50.0%) | **11–5 (68.8%)** | **+37.5 pp** |
| `2006-pt-honolulu-zoo-vs-orzhov` | 9–7 (56.3%) | 11–5 (68.8%) | **10–6 (62.5%)** | +6.2 pp |
| `2009-jund-vs-uw-control` | 6–10 (37.5%) | 5–11 (31.3%) | **10–6 (62.5%)** | **+25.0 pp** |
| `cross-jeskai-vs-uw09` | 8–8 (50.0%) | 8–8 (50.0%) | **10–6 (62.5%)** | +12.5 pp |
| `pauper-terror-vs-burn` | 9–7 (56.3%) | 7–9 (43.8%) | **9–7 (56.2%)** | -0.1 pp |
| `unseen-elves-vs-reanimator` ★ | 5–11 (31.3%) | 7–9 (43.8%) | **9–7 (56.2%)** | **+24.9 pp** |
| `unseen-tempo-vs-red-aggro` | 8–8 (50.0%) | 6–10 (37.5%) | **9–7 (56.2%)** | +6.2 pp |
| `1998-draw-go-vs-white-weenie` | 9–6–1 (60.0%) | 6–9–1 (40.0%) | **8–8 (50.0%)** | -10.0 pp |
| `cross-jund-vs-abzan` | 5–11 (31.3%) | 6–10 (37.5%) | **8–8 (50.0%)** | +18.7 pp |
| `unseen-cats-vs-red-aggro` ★ | 6–10 (37.5%) | 10–6 (62.5%) | **8–8 (50.0%)** | +12.5 pp |
| `2015-jeskai-vs-abzan` | 7–9 (43.8%) | 8–8 (50.0%) | 6–10 (37.5%) | -6.3 pp |
| `cross-affinity-vs-burn` | 7–9 (43.8%) | 7–9 (43.8%) | 5–11 (31.2%) | -12.6 pp |
| **TOTAL (224g)** | **97–126–1 (43.50%)** | **105–118–1 (47.09%)** | **125–99–0 (55.80%)** | **+12.30 pp** |
| *Unseen Foundations Subtotal (64g)* | *24–40 (37.5%)* | *31–33 (48.4%)* | ***37–27 (57.8%)*** | ***+20.3 pp*** |
| *4 Synergy Matchups Subtotal (64g)* ★ | *20–44 (31.3%)* | *32–32 (50.0%)* | ***39–25 (60.9%)*** | ***+29.6 pp*** |

### 4b. Hybrid Super-Teacher: `Jev v18 + Local Entity-ISMCTS` vs. Vanilla `Jev v18` (176 Games, `$0` Extra API Cost)

Wrapping vanilla cloud `Jev v18` with our local RTX 3070 `0.4049` LogLoss Entity-Attention Value ensemble (`0.50 Mega-L + 0.30 Mega-M + 0.20 Axon-v3`) and 12-world tactical ISMCTS (`prior_weight: 1.25`, `value_weight: 0.75`, `confidence_skip: 0.85`, **zero extra Jev API calls per decision**) beat vanilla `Jev v18` across two independent 88-game mirror-paired series (`0` fallbacks, ~2.5 min per 88g on `preme@6545078`):

| Series | Seed Block | Games | Record (W-L-D) | Win % | Mirror Sweeps | Wall Time |
|---|---|---:|---:|---:|---:|---:|
| Batch 1 | `6_000_000` | 88 | **49–38–1** | **56.3%** | **5–0** (0 losing matchups!) | 139.0 s |
| Batch 2 (Replication) | `7_000_000` | 88 | **48–40–0** | **54.5%** | **6–2** | 164.4 s |
| **POOLED TOTAL** | **`6M + 7M`** | **176** | **97–78–1** | **55.43%** | **11–2 (`p = 0.0225`)** | **303.4 s** |
| *Unseen Foundations Subtotal* | *Both* | *64* | ***37–27–0*** | ***57.8%*** | ***5–0*** | — |

---

## 5. True Zero-Shot Generalization: Brand-New 85-Card OOD Deck Suite

To prove our models generalize to **completely unseen cards and archetypes** rather than memorizing the 19 training decks, we constructed **6 brand-new 60-card decks across 3 never-seen matchups** from `Preme`'s 13,114 unused supported cards — programmatically verified to have **85 unique non-basic cards and `0` overlap with all 19 training decks** (and `0` overlap across the 6 OOD decks themselves):

- **`ood-izzet-vs-selesnya`:** Izzet Spellslinger (`Young Pyromancer`, `Sprite Dragon`, `Stormchaser Mage`, `Balmor`, `Third Path Iconoclast`, `Crackling Drake`, `Izzet Charm`, `Serum Visions`, `Abrade`, `Flame Slash`, `Faithless Looting`, `Roast`) vs. Selesnya Tokens (`Avacyn's Pilgrim`, `Birds of Paradise`, `Emmara`, `Qasali Pridemage`, `Kitchen Finks`, `Loxodon Smiter`, `Raise the Alarm`, `Spectral Procession`, `Intangible Virtue`, `March of the Multitudes`, `Selesnya Charm`, `Banishing Light`, `Gavony Township`).
- **`ood-monoblack-vs-boros`:** Mono-Black Devotion/Control (`Duress`, `Disfigure`, `Go for the Throat`, `Grasp of Darkness`, `Damnation`, `Night's Whisper`, `Phyrexian Arena`, `Gifted Aetherborn`, `Gatekeeper of Malakir`, `Vampire Nighthawk`, `Sheoldred, the Apocalypse`, `Grave Titan`) vs. Boros Humans (`Champion of the Parish`, `Dryad Militant`, `Thalia`, `Thalia's Lieutenant`, `Luminarch Aspirant`, `Wojek Halberdiers`, `Skyknight Legionnaire`, `Tajic`, `Boros Charm`, `Heroic Reinforcements`, `Conclave Tribunal`).
- **`ood-golgari-vs-simic`:** Golgari Rock (`Young Wolf`, `Tarmogoyf`, `Scavenging Ooze`, `Strangleroot Geist`, `Mire Triton`, `Eternal Witness`, `Elder Gargaroth`, `Abrupt Decay`, `Assassin's Trophy`, `Vraska's Contempt`, `Putrefy`, `Rancor`, `Treetop Village`) vs. Simic Flash Ramp (`Arbor Elf`, `Experiment One`, `Merfolk Trickster`, `Steel Leaf Champion`, `Trygon Predator`, `Shardless Agent`, `Frilled Mystic`, `Primeval Titan`, `Hornet Queen`, `Growth Spiral`, `Beast Within`).

Evaluating our **exact unchanged `Ultimate-ST-v2`** champion and zero-imitation **`PureRL-G7-SP`** across **72 mirror-paired games each** (`24` games per OOD matchup, `0` fallbacks):

| Evaluation on 85 Brand-New OOD Cards (72g) | `Izzet vs Selesnya` | `Mono-B vs Boros` | `Golgari vs Simic` | **Pooled (72g)** | **Sweeps** | Wall Time |
|---|---:|---:|---:|---:|---:|---:|
| **`Ultimate-ST-v2` (Local, `$0`) vs. Cloud `Jev v18`** | **`13–11` (`54.2%`)** | **`12–12` (`50.0%`)** | `11–13` (`45.8%`) | **`36–36–0` (`50.0%`)** | **`5–5`** | 219.8 s |
| **`Ultimate-ST-v2` (Local, `$0`) vs. `Heuristic`** | `10–14` (`41.7%`) | **`17–7` (`70.8%`)** | **`16–8` (`66.7%`)** | **`43–29–0` (`59.7%`)** | **`12–5`** | 236.8 s |
| **`PureRL-G7-SP` (0 Imitation, `<1 ms`) vs. `Heuristic`** | `7–17` (`29.2%`) | `7–17` (`29.2%`) | **`13–11` (`54.2%`)** | `27–45–0` (`37.5%`) | `5–14` | 15.3 s |

**Key takeaway:** Drop **`Ultimate-ST-v2`** cold onto 85 cards and 6 archetypes it has never seen once during training, and it plays **dead even (`36–36`, `50.0%`, `5–5` sweeps)** with frontier cloud **`Jev v18`** at `$0` local inference—actually **beating `Jev v18` `13–11` (`54.2%`)** in the rules-text-heavy `Izzet Spellslinger vs. Selesnya Tokens` matchup!

---

## 6. Zero-Imitation Pure RL League (`PremeMl.PureRl`, `$0`, 2,990 Self-Play Games)

Can an Elixir neural bot learn *Magic: The Gathering* **100% from scratch** with **zero Jev replays, zero Gemini replays, zero Heuristic demonstrations, and zero Heuristic rollouts** — receiving only exact binary win/loss `z ∈ {0, 1}` from `Preme.Engine`?

Running a 10-generation league on our RTX 3070 (`53m 42s`, `$0`, `2,990` self-play games; Gen 1–6 Pure League Counterfactual AWR, Gen 7–10 League + Tactical-Only Pure-Neural Search; strict game-level `phash2` validation split):

| Gen | Cumulative SP Games | Mode | Held-Out `V_sp` (Game-Split) | Held-Out `Pi_sp` (KL / Top-1) | vs. `Heuristic` SP (44g) | vs. `Heuristic` +TacSearch (44g) |
|---:|---:|---|---:|---:|---:|---:|
| **0** | 0 | Random Tabula Rasa | — | — | `6–36–2` (**14.3%**, `0–15` swp) | — |
| 1 | 352 | Pure League AWR | `73.0%` / `0.5790` LL | `0.6534` / `38.6%` | `8–36–0` (18.2%, `0–14` swp) | — |
| 2 | 703 | Pure League AWR | `75.2%` / `0.5332` LL | `0.6653` / `38.9%` | `17–27–0` (38.6%, `2–7` swp) | — |
| 3 | 1,055 | Pure League AWR | `74.5%` / `0.5528` LL | `0.6867` / `39.1%` | `12–30–2` (28.6%, `1–9` swp) | `13–30–1` (30.2%) |
| 4 | 1,407 | Pure League AWR | `73.5%` / `0.5877` LL | `0.6893` / `40.6%` | `19–25–0` (43.2%, `5–8` swp) | `17–27–0` (38.6%) |
| 5 | 1,759 | Pure League AWR | `73.8%` / `0.5726` LL | `0.7049` / `41.8%` | `12–32–0` (27.3%, `0–10` swp) | `12–31–1` (27.9%) |
| 6 | 2,111 | Pure League AWR | `72.9%` / `0.5784` LL | `0.7075` / `42.6%` | `16–28–0` (36.4%, `3–9` swp) | `15–27–2` (35.7%) |
| **7** | **2,331** | **League + Tac Pure-Search** | **`77.0%` / `0.4871` LL** | **`0.6636` / `44.6%`** | **`21–23–0` (`47.7%`, `5–6` swp, `7.2s`)** | **`20–24–0` (45.5%, `5–7` swp)** |
| 8 | 2,550 | League + Tac Pure-Search | `77.5%` / `0.5007` LL | `0.6311` / `46.2%` | `15–28–1` (34.9%, `2–9` swp) | `15–29–0` (34.1%) |
| 9 | 2,770 | League + Tac Pure-Search | `73.0%` / `0.5995` LL | `0.5950` / `47.4%` | `14–28–2` (33.3%, `1–9` swp) | `14–27–3` (34.1%) |
| 10 | 2,990 | League + Tac Pure-Search | `72.2%` / `0.6017` LL | `0.5636` / `48.3%` | `17–26–1` (39.5%, `2–7` swp) | `13–31–0` (29.5%) |

#### Final Showdowns for Peak Zero-Imitation `PureRL-G7-SP` (Single-Pass, `<1 ms/dec`, ZERO Imitation Data)

| Opponent | Games | Record (W-L-D) | Win % | Sweeps | Wall Time |
|---|---:|---:|---:|---:|---:|
| **`Scholar-v2` (Supervised on 44k Jev/Gemini)** | **44** | **24–20–0** | **54.5%** | **5–3** | **9.6 s** |
| **`Heuristic` (88g fresh replication, `1.6M`)** | **88** | **40–47–1** | **46.0%** | **7–10** | **23.3 s** |
| *↳ `Heuristic` on 9 non-graveyard-spell matchups* | *72* | ***38–33–1*** | ***53.5%*** | ***7–4*** | — |
| `Heuristic` on Brand-New 85-Card OOD Suite | 72 | 27–45–0 | 37.5% | 5–14 | 15.3 s |
| `Axon-v2` (Identical 767 KB arch, Supervised 44k) | 44 | 15–29–0 | 34.1% | 2–9 | 8.6 s |
| Full-Strength Cloud `Jev v18` (`2M` ladder slice) | 44 | 14–30–0 | 31.8% | 1–9 | 45.4 s |

**What Pure RL taught us:**
1. **Tabula rasa MTG works—and beats supervised linear ML (`54.5%` vs. `Scholar-v2`)!** In just 2,331 self-play games (`~35 min` at `$0`), `PureRL-G7-SP` learned combat math, mana curving, and creature-race strategy strong enough to go **`40–47–1` (`46.0%`)** vs. `Heuristic` (`6–2` Goblins/Elves, `6–2` Unseen Cats, `5–3` Unseen Tempo, `4–3–1` Affinity, `13–11` on never-seen OOD `Golgari vs Simic`) and reach **`31.8%`** vs. full-strength cloud `Jev v18` (within `1.1 pp` of frontier cloud `Gemini Decision 2`'s `32.9%` vs. `Jev v4`).
2. **Tactical-only search unlocked the Gen 7 leap (`0.5784 -> 0.4871` LL, `36.4% -> 47.7%`):** An earlier prototype that ran 1-ply `V(s')` search on empty-stack main-phase `:priority` collapsed to **`2.3%`** ("pass forever" because casting spells drops hand size and taps lands immediately). Scoping search strictly to combat/targets/stack eliminated that distortion cleanly.
3. **Why Gen 8–10 oscillated (`47.7% -> 34.9% -> 39.5%`):** As `Pi` sharpened (`KL 0.664 -> 0.564`), the 4-generation rolling replay buffer lost broader Gen 1–6 self-play states and over-specialized to a narrow self-play mutual meta (`V_sp` LL drifted `0.4871 -> 0.6017`), showing why deep population-based leagues (PFSP) and broader anchor buffers matter beyond ~2,500 self-play games.

---

## 7. Key Engineering & Scientific Findings

1. **Replay Temporal Leakage Trap (`beat[i].projection` vs. `beat[i-1].projection`):**
   `beat[i].projection` records the *post-action* state. Training an early `Axon` prototype on `beat[i].projection` scored `78.0%` val top-1 yet collapsed to **`8.0%` live win rate**. Threading pre-decision `prev_proj` immediately fixed live play (`58.6%` vs. `Heuristic`).
2. **Quiescence Evaluation Is Mandatory in MTG Tree Search:**
   Evaluating internal PUCT leaves mid-stack or before combat damage makes `Attack` and `Cast Spell` look artificially worse than `Pass` (tapped creatures/lands, unchanged opponent life), dropping naive `MctsBot v1` to `38.6%` vs. `Bumblebee-ISMCTS-v3`. Adding `quiesce_to_settled/6` immediately jumped `+11.4 pp` (`50.0%` vs. `BB-ISMCTS-v3`, `53.5%` / `0` losing matchups vs. `EntityBot-v1`).
3. **Super-Teacher Distillation Breaks the Imitation Ceiling (`43.5% -> 47.1% -> 55.8%` vs. `Jev v18`):**
   Pure behavioral cloning of `Jev v18` hit an imitation ceiling around `47.1%`, while naive 2-ply self-play policy distillation regressed (`39.1%` vs. `EntityBot-v1`) due to short-horizon main-phase greed artifacts. Instead, using our local `0.4049` LogLoss Entity Value network + 12-world tactical ISMCTS to boost cloud `Jev v18` into a **`55.4%` Super-Teacher**, then distilling those Super-Teacher + DAgger games + fresh pure-`v18` `noul` (`93.57%`) + `Bumblebee-Hybrid-v4` (`0.0992` KL) back into local models, pushed a 100% local `$0`-inference Elixir ensemble cleanly **past** vanilla cloud `Jev v18` (`125–99–0`, **`55.80%`**, `23–10` sweeps, `p = 0.035`).
4. **Pretrain on All Data → Align Policy & Reset Noul on Peak-ELO Data (`+7.5 pp` to `+8.7 pp`):**
   Scaling from 1,692 to 3,769 games with older `Jev v8–v15` replays slashed Value LogLoss (`0.4340 -> 0.4049`) but diluted Policy and caused `24.6%` vs. `19.7%` over-mulliganing from pre-`v16` prompts. Policy fine-tuning on pure `v16–v18 + Super-Teacher + DAgger` and resetting the `noul` head (`reset_noul?: true`, hitting `93.57%` acc) unlocked the full gain of both scale and alignment.
5. **BEAM / EXLA GPU & Memory Engineering Lessons:**
   - **10× lower RAM via streaming flat `f32` packing (`EntityBot.train_from_chunks/4`, `BumblebeeBot.train/3`, `PureRl`):** Packing small `~400`-game chunks directly into `Nx.BinaryBackend` flat binaries + `:binary.part/3` per-batch row gathering cut peak training RAM from `>20 GiB` to **`~3 GiB`**, while keeping RTX 3070 VRAM `<1.2 GiB` via periodic `:erlang.garbage_collect()`.
   - **Portable weights:** Always copy tensors to `Nx.BinaryBackend` in `save!/2` and transfer back in `load!/1` so models move cleanly between CUDA GPU and CPU hosts.
   - **Engine throughput multiplier (`preme@6545078`):** Pat's cached Layers/Projection/Triggers/UndoDiff release cut 88-game Transformer suite wall time `~3×` (`211s -> 55.2s`, **95.6 games/min**; single-pass `Axon`/`PureRl` up to **367 games/min**) and enabled 16-world deep tactical ISMCTS inside ~11 min for 224 games.

# Elixir ML Game-AI Ladder for PREME (*Magic: The Gathering*)

This report documents the six-rung pure-Elixir machine learning ladder built in `preme-ml` using **Nx**, **EXLA** (CPU + CUDA GPU), **Scholar**, **Axon**, **Polaris**, and **Bumblebee**, evaluated head-to-head against PREME's hand-crafted `Heuristic` engine, against each preceding ML rung, and against full-strength hosted **`Jev v18`** (`jev-latest` + all 18 `preme-agents` harness iterations) inside a duplicate-bridge mirror-paired arena across **2,000+ games**.

All models are strictly **hidden-information legal** (inspecting only public zones + the viewer's own hand, with face-down morph permanents masked as generic `2/2`s) and **zero card-name memorized** in structured features and entity rules-text signatures, trained with strict **game-level train/validation splits** (no game leaks across splits), and executed **100% locally at `$0` inference cost** via `preme-agents`'s pluggable `:local` scorer backend.

---

## 1. Architecture Summary — The 6-Rung Ladder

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
   - Supports `:text_only` (pure raw text embeddings, zero manual features) and `:hybrid` (fusing `obs_emb`, `opt_emb`, `cos_sim(obs_emb, opt_emb)`, and `122`-dim structured features into a Set-Context scoring head)
   - Head weight size: **`453 KB`** (+ `90 MB` cached MiniLM weights)
4. **Rung 4 — Hidden-Information-Safe Tactical Lookahead / ISMCTS ([`PremeMl.IsmctsBot`](../lib/preme_ml/ismcts_bot.ex)):**
   - Uses `PremeAgents.Recorder`'s hidden-information-safe `determinize_fn.(seed)` (reshuffling only opponent's unseen `hand ++ library` and viewer's library) with defensive zone-tuple normalization
   - On tactical decisions (`:attackers`, `:blockers`, `:targets`, non-empty stack `:priority`, combat `:priority`, and low-life `<= 6` lethal checks), simulates top-$B$ candidates across $M$ determinized worlds directly on `Preme.Engine`, stopping as soon as combat/stack settles
   - Evaluates all non-terminal leaves in a single static-padded `{16, ...}` batched `EXLA` call, fusing `prior_weight * log(pi) + value_weight * logit(Q)` plus exact `±6.0` forced win/loss terminal overrides
5. **Rung 5 — Multi-Head Entity-Attention Transformers ([`PremeMl.EntityFeatures`](../lib/preme_ml/entity_features.ex) & [`PremeMl.EntityBot`](../lib/preme_ml/entity_bot.ex)):**
   - Diagnosing Rung 4's 224-game losses to `Jev v18` revealed that across 10 standard matchups `Bumblebee-ISMCTS-v3` was already `48.4%` (`77–82–1`), while almost the entire gap came from 4 multi-card synergy matchups (`20–44` / `31.3%`: `2004 Affinity`, `Unseen Cats`, `Unseen Reanimator vs Tempo`, `Unseen Elves vs Reanimator`) where flat board aggregates couldn't see individual permanents or graveyard targets.
   - `EntityFeatures` extracts up to **24 visible game entities** (stack, non-basic battlefield, viewer hand, top graveyard synergy targets) × **24 live stats** + universal **card-name-free rules-text signatures** (strictly masking opponent hand and face-down morphs).
   - `EntityBot` builds a scalable **Multi-Head Self-Attention Value Transformer** (`CLS` + 24 entity tokens) and **Entity-to-Option Cross-Attention Policy Transformer** (each candidate option cross-attends directly to all 24 board/hand/stack/graveyard entities, followed by Set-Context pooling).
   - Trained at scale on an NVIDIA GeForce RTX 3070 (`EXLA cuda13`) via `EntityBot.train_from_chunks/4` (low-RAM streaming binary-packed trainer keeping peak RAM `<3.5 GiB` across **3,769 games / 205k value states / 149k policy decisions**), breaking **`80.02%`** held-out Value accuracy (`0.4049` LogLoss) and **`80.02%`** Policy top-1 match (`0.0836` KL).
6. **Rung 6 — Deep Cross-Paradigm Search, Quiescent Multi-Ply PUCT & Cloud+Local Hybrid ([`PremeMl.MctsBot`](../lib/preme_ml/mcts_bot.ex), [`PremeMl.SelfPlay`](../lib/preme_ml/self_play.ex), & `EntityBot.blend_scorers/1`):**
   - `MctsBot` implements wave-batched quiescent Minimax PUCT with belief-weighted determinization (`quiesce_to_settled/6` eliminates pre-combat-damage leaf distortion, jumping `+11.4 pp` over naive MCTS).
   - Paired with Pat's **`preme@6545078` 5.2–7.4× engine speedup** (`~3×` end-to-end GPU benchmark wall-clock speedup, up to `95.6 games/min` for 3 concurrent Transformers!), our final champion **`Ultimate-Cross-ISMCTS`** blends:
     - **Policy:** Product-of-experts cross-paradigm ensemble (`0.35 Mega-M-v18 + 0.35 Mega-L-v18 + 0.30 Bumblebee-Hybrid-v3`), pretraining `Mega-M` (`d=96, 6h, 3+2L`) and `Mega-L` (`d=128, 8h, 3+2L`) on all 3,769 games and fine-tuning Policy on peak-ELO `v16–v18 + DAgger`
     - **Value:** `0.50 Mega-L (0.4049 LL) + 0.30 Mega-M (0.4192 LL) + 0.20 Axon-v3`
     - **Search:** 12-world deep tactical `IsmctsBot` (`rollout_steps: 10`, `max_candidates: 5`)

---

## 2. Offline Validation Progression (Strict Game-Level 90/10 Split)

All models from Rung 5 onward are evaluated on the **exact same untouched `entity_v1.etf` held-out validation split** (`N = 10,465` Value states, `N = 7,873` Policy decisions, `N = 513` Noul decisions; zero game leakage).

| Model | Arch / Data | Value Acc | Value Brier | Value LL | Policy Top-1 | Policy KL | Noul Acc / Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| `Scholar-v2` (3.7 KB) | Linear, 44k | 72.68% | 0.1938 | — | 60.99% | 0.1989 | 83.12% / — |
| `Axon-v2` (766 KB) | ResNet+Set, 44k | 76.67% | 0.1514 | 0.4646 | 72.37% | 0.1330 | 89.94% / 0.1213 |
| `Axon-v3` (767 KB) | ResNet+Set, 60k | 77.17% | 0.1456 | 0.4369 | 74.06% | 0.1222 | 89.79% / 0.1065 |
| `Bumblebee-Hybrid-v2` | MiniLM+Set, 20k | — | — | — | 77.68% | 0.1042 | — |
| `EntityBot-v1` (1.4 MB) | `d=64, 4h, 2+1L`, 1,692g | 79.23% | 0.1424 | 0.4340 | 78.88% | 0.0915 | 91.23% / 0.0986 |
| `EntityBot-Large-v2` (6.1 MB) | `d=128, 8h, 3+2L`, 1,692g | 79.29% | 0.1439 | 0.4419 | 78.36% | 0.0930 | 91.23% / 0.0987 |
| `EntityBot-Mega-M` | `d=96, 6h, 3+2L`, 3,769g | 79.96% | 0.1374 | 0.4192 | 80.01% | **0.0836** | 92.79% / **0.0924** |
| **`EntityBot-Mega-L`** | **`d=128, 8h, 3+2L`, 3,769g** | **80.02%** | **0.1330** | **0.4049** | **80.02%** | 0.0844 | **92.98%** / 0.0937 |
| `EntityBot-Mega-M-v18` | Mega-M + pure `v18` Policy FT | 79.96% | 0.1374 | 0.4192 | 79.79% | 0.0879 | 92.79% / **0.0924** |
| **`EntityBot-Mega-L-v18`** | **Mega-L + pure `v18` Policy FT** | **80.02%** | **0.1330** | **0.4049** | **80.02%** | 0.0849 | **92.98%** / 0.0937 |

---

## 3. Live Arena Results — Full 6-Rung Progression

### 3a. Local Arena vs. `Heuristic` (11 Matchups, Exact `1_600_000` Ladder Seeds, `$0`)

| Rung | Bot | Games | Record (W-L-D) | Win % | Mirror Sweeps | Unseen Foundations |
|---|---|---:|---:|---:|---:|---:|
| 3a | `Bumblebee-Text-v1` (0 manual features) | 44 | 20–24–0 | 45.5% | 6–8 | 6–10 (37.5%) |
| 1 | `Scholar-v2` (`3.7 KB` linear) | 87 | 46–40–1 | 53.5% | 9–6 | 16–16 (50.0%) |
| 2 | `Axon-v2` (`766 KB` ResNet + Set-Context) | 87 | 51–36–0 | 58.6% | 11–4 | 19–13 (59.4%) |
| 3b | `Bumblebee-Hybrid-v1` (MiniLM + Struct) | 87 | 53–34–0 | 60.9% | 11–2 | 19–13 (59.4%) |
| Ref | *`Jev v18` (Cloud Decision LLM)* | *110* | *69–40–1* | *63.3%* | — | *24–16 (60.0%)* |
| 4a | `Axon-ISMCTS-v2` (`Axon-v2` + Tactical Search) | 44 | 28–16–0 | 63.6% | 7–1 | 11–5 (68.8%) |
| 5 | `EntityBot-v1` (Single-pass Transformer, **0 search**) | 44 | 28–16–0 | 63.6% | 8–2 | 11–5 (68.8%) |
| 4b | `Bumblebee-ISMCTS-v3` (Hybrid + 6w Search) | 86 | 58–28–0 | 67.4% | 16–1 | 25–7 (78.1%) |
| **6** | **`Ultimate-Cross-ISMCTS` (`Mega-M/L-v18` + `BB-v3` + 12w)** | **44** | **30–13–1** | **69.8%** | **9–1** | **13–3 (81.3%, 10/11 matchups >=50%)** |

### 3b. Direct Head-to-Head Local Ablations (`$0`, Mirror-Paired)

| Ablation | Games | Record (W-L-D) | Win % | Sweeps | Key Takeaway |
|---|---:|---:|---:|---:|---|
| `Axon-v2` vs. `Scholar-v2` | 88 | 52–36–0 | 59.1% | 12–4 | Neural Set-Context beats linear |
| `Axon-ISMCTS-v2` vs. `Axon-v2` | 87 | 53–33–1 | 61.6% | 11–1 | Tactical search (`p = 0.0063`) |
| `Bumblebee-ISMCTS-v2` vs. `Bumblebee-Hybrid-v1` | 44 | 29–15–0 | 65.9% | 7–0 | Tactical search (`p = 0.0156`) |
| `EntityBot-v1` vs. `Bumblebee-Hybrid-v2` (0 search) | 44 | 25–19–0 | 56.8% | 4–1 | Entity-Attention beats Rung 3 (`3–1` Affinity, Cats, Draw-Go) |
| `Entity-MCTS-v2` (quiescent) vs. `EntityBot-v1` | 43 | 23–20–0 | 53.5% | 1–0 | Quiescence `+11.4 pp` over naive MCTS (`0` losing matchups) |
| `Entity-ISMCTS-v1` vs. `Bumblebee-ISMCTS-v3` | 44 | 23–21–0 | 52.3% | 3–2 | Single `EntityBot-v1` + search beats Rung 4 champ |
| `EntityBot-RL-Gen2` vs. `EntityBot-v1` (negative finding) | 88 | 34–53–1 | 39.1% | 1–11 | Naive self-play policy distillation regressed (see §5) |
| `Mega-Ensemble-SP` (pre-align) vs. `EntityBot-v1` (`3.1M`) | 88 | 41–46–1 | 47.1% | 7–9 | Won Classics `26–22`, lost Unseen/Affinity `11–21` due to `v8–v15` dilution |
| `Mega-v18-SP` (post-align) vs. `EntityBot-v1` (`3.1M`) | 88 | **45–43–0** | **51.1%** | **8–7** | **`+4.0 pp`** flip on exact same seeds (`55.2s` = `95.6 games/min`!) |
| `Mega-Deep-MCTS (:synergy)` vs. `Mega-Deep-ISMCTS (:tactical)` | 88 | 41–47–0 | 46.6% | 4–7 | `:tactical` beat `:synergy` (`7–1` in `2004-affinity`) |
| `Mega-Deep-ISMCTS` (pre-align) vs. `Bumblebee-ISMCTS-v3` (`3.3M`) | 88 | 39–48–1 | 44.8% | 5–10 | Stale `v8–v15` policy dilution on Goblins/Jund/Tempo |
| **`Ultimate-Cross-ISMCTS` vs. `Bumblebee-ISMCTS-v3` (`3.3M`)** | **87** | **45–41–1** | **52.3%** | **6–4** | **`+7.5 pp`** jump on exact same seeds via `v18` FT + Cross-Paradigm! |

---

## 4. Grand Championship vs. Full-Strength Cloud `Jev v18`

### 4a. Pure-Elixir Local ML vs. `Jev v18` (224 Fresh Unseen Games Each, ALL 14 Matchups, `0` Fallbacks)

| Championship Bot | Seed Blocks | Games | Record (W-L-D) | Win % | Sweeps | 4 Synergy Matchups (64g) |
|---|---|---:|---:|---:|---:|---:|
| *Ref: `Gemini Decision 2` vs. `Jev v4`* | *Sprint 1* | *140* | *46–94–0* | *32.9%* | — | — |
| *Ref: `Heuristic` vs. `Jev v18`* | *`1_600_000`* | *110* | *40–69–1* | *36.7%* | — | — |
| Rung 4: `Bumblebee-ISMCTS-v3` | `2M + 3M` | 224 | 97–126–1 | 43.50% | 10–25 | 20–44 (**31.3%**) |
| **Rung 6: `Ultimate-Cross-ISMCTS`** | **`4M` (112g)** | **112** | **52–60–0** | **46.43%** | **5–9** | — |
| **Rung 6: `Ultimate-Cross-ISMCTS`** | **`5M` (112g)** | **112** | **53–58–1** | **47.75%** | **9–11** | — |
| **Rung 6: `Ultimate-Cross-ISMCTS` POOLED** | **`4M + 5M`** | **224** | **105–118–1** | **47.09%** | **14–20** | **32–32 (50.0%, `+18.7 pp`!)** |

#### Per-Matchup 224-Game Breakdown (`Ultimate-Cross-ISMCTS` vs. `Jev v18`, 16g per matchup)

| Matchup | Rung 4 (`BB-ISMCTS-v3`) | Rung 6 (`Ultimate-Cross-ISMCTS`) | Delta |
|---|---:|---:|---:|
| `2006-pt-honolulu-zoo-vs-orzhov` | 9–7 (56.3%) | **11–5 (68.8%)** | +12.5 pp |
| `unseen-cats-vs-red-aggro` ★ | 6–10 (37.5%) | **10–6 (62.5%)** | **+25.0 pp** |
| `classic-goblins-vs-elves` | 9–7 (56.3%) | **9–7 (56.3%)** | 0.0 pp |
| `2015-jeskai-vs-abzan` | 7–9 (43.8%) | **8–8 (50.0%)** | +6.2 pp |
| `cross-jeskai-vs-uw09` | 8–8 (50.0%) | **8–8 (50.0%)** | 0.0 pp |
| `unseen-reanimator-vs-tempo` ★ | 5–11 (31.3%) | **8–8 (50.0%)** | **+18.7 pp** |
| `2004-affinity-vs-uw-control` ★ | 4–12 (25.0%) | **7–9 (43.8%)** | **+18.8 pp** |
| `unseen-elves-vs-reanimator` ★ | 5–11 (31.3%) | **7–9 (43.8%)** | **+12.5 pp** |
| `cross-affinity-vs-burn` | 7–9 (43.8%) | 7–9 (43.8%) | 0.0 pp |
| `pauper-terror-vs-burn` | 9–7 (56.3%) | 7–9 (43.8%) | -12.5 pp |
| `1998-draw-go-vs-white-weenie` | 9–6–1 (60.0%) | 6–9–1 (40.0%) | -20.0 pp |
| `cross-jund-vs-abzan` | 5–11 (31.3%) | 6–10 (37.5%) | +6.2 pp |
| `unseen-tempo-vs-red-aggro` | 8–8 (50.0%) | 6–10 (37.5%) | -12.5 pp |
| `2009-jund-vs-uw-control` | 6–10 (37.5%) | 5–11 (31.3%) | -6.2 pp |
| **TOTAL (224g)** | **97–126–1 (43.50%)** | **105–118–1 (47.09%)** | **+3.59 pp** |

*(★ = targeted multi-card synergy matchups: surged from `20–44` / `31.3%` to `32–32` / `50.0%`, `+18.7 pp`!)*

### 4b. Hybrid Cloud + Local Breakthrough: `Jev v18 + Local Entity-ISMCTS` vs. Vanilla `Jev v18` (176 Games, `$0` Extra API Cost)

Wrapping vanilla cloud `Jev v18` with our local RTX 3070 `0.4049` LogLoss Entity-Attention Value ensemble (`0.50 Mega-L + 0.30 Mega-M + 0.20 Axon-v3`) and 12-world tactical ISMCTS (`prior_weight: 1.25`, `value_weight: 0.75`, `confidence_skip: 0.85`, **zero extra Jev API calls per decision**) beat vanilla `Jev v18` across two independent 88-game mirror-paired series (`0` fallbacks, ~2.5 min per 88g on `preme@6545078`):

| Series | Seed Block | Games | Record (W-L-D) | Win % | Mirror Sweeps | Wall Time |
|---|---|---:|---:|---:|---:|---:|
| Batch 1 | `6_000_000` | 88 | **49–38–1** | **56.3%** | **5–0** (0 losing matchups!) | 139.0 s |
| Batch 2 (Replication) | `7_000_000` | 88 | **48–40–0** | **54.5%** | **6–2** | 164.4 s |
| **POOLED TOTAL** | **`6M + 7M`** | **176** | **97–78–1** | **55.43%** | **11–2 (`p = 0.0225`)** | **303.4 s** |
| *Unseen Foundations Subtotal* | *Both* | *64* | ***37–27–0*** | ***57.8%*** | ***5–0*** | — |

Pooled 16-game per-matchup record (`8` winning, `2` tied, `1` losing): `2015-jeskai` `10–6`, `pauper-terror` `10–6`, `unseen-tempo` `10–6`, `2004-affinity` `9–7`, `unseen-cats` `9–7`, `unseen-elves-vs-reanimator` `9–7`, `unseen-reanimator-vs-tempo` `9–7`, `1998-draw-go` `8–7–1`, `2006-zoo` `8–8`, `classic-goblins-vs-elves` `8–8`, `2009-jund` `7–9`.

---

## 5. Key Engineering & Scientific Findings

1. **Replay Temporal Leakage Trap (`beat[i].projection` vs. `beat[i-1].projection`):**
   `beat[i].projection` records the *post-action* state. Training an early `Axon` prototype on `beat[i].projection` scored `78.0%` val top-1 yet collapsed to **`8.0%` live win rate**. Threading pre-decision `prev_proj` immediately fixed live play (`58.6%` vs. `Heuristic`).
2. **Quiescence Evaluation Is Mandatory in MTG Tree Search:**
   Evaluating internal PUCT leaves mid-stack or before combat damage makes `Attack` and `Cast Spell` look artificially worse than `Pass` (tapped creatures/lands, unchanged opponent life), dropping naive `MctsBot v1` to `38.6%` vs. `Bumblebee-ISMCTS-v3`. Adding `quiesce_to_settled/6` immediately jumped `+11.4 pp` (`50.0%` vs. `BB-ISMCTS-v3`, `53.5%` / `0` losing matchups vs. `EntityBot-v1`).
3. **Why Naive Self-Play Policy Distillation Regressed (`39.1%` vs. `EntityBot-v1`) — While Value-Only Self-Play Helped:**
   Distilling 289 Gen 1 self-play games (`19,289` decisions) directly into Policy slightly improved held-out KL (`0.0915 -> 0.0898`) yet lost **`34–53–1` (`39.1%`, `1–11` sweeps)** live. Decision-by-decision diffing revealed that short-horizon 2-ply search injected subtle main-phase greed artifacts into the 4.3% of moves where `Gen2` diverged (bottoming `Zombify` on scry, activating `Blinkmoth Nexus` instead of casting `Cranial Plating`, casting `Crusade` onto an empty board) — compounded by an `explore_temp` inversion bug (`1/0.30 = 3.33×` sharpening, now fixed to require `temp > 1.0`). By contrast, feeding those same 289 self-play games **strictly into `V(s)`** (exact win/loss ground truth) helped drive `Mega-L` Value LogLoss down to an all-time record **`0.4049`**.
4. **Pretrain on All Data → Align Policy on Peak-ELO Data (`+4.0 pp` Single-Pass, `+7.5 pp` with Search):**
   Scaling from 1,692 to 3,769 games by adding 1,786 older `Jev v8–v15` games slashed Value LogLoss (`0.4340 -> 0.4049`) and Policy KL (`0.0915 -> 0.0836`), yet diluted Policy on unseen/synergy decks (`44.8%` vs. `BB-ISMCTS-v3`) because `v8–v15` predated `v16–v18`'s prompt/synergy harness fixes. Policy-only fine-tuning of `Mega-M` & `Mega-L` on pure `v16–v18 + DAgger` (keeping the 205k-state Value heads untouched) plus cross-paradigm blending with `Bumblebee-Hybrid-v3` flipped the identical-seed ablation by **`+7.5 pp`** (`44.8% -> 52.3%`) and drove `69.8%` vs. `Heuristic` / `47.09%` vs. `Jev v18`.
5. **BEAM / EXLA GPU & Memory Engineering Lessons:**
   - **10× lower RAM via streaming flat `f32` packing (`EntityBot.train_from_chunks/4`):** Storing 350k training examples as raw nested Elixir float lists consumes `>15 GiB` (24 bytes per boxed float + cons cell) and OOMs on `term_to_binary`. Packing small `~400`-game chunks directly into `Nx.BinaryBackend` flat binaries + `:binary.part/3` per-batch row gathering cut peak training RAM from `>20 GiB` to **`~3 GiB`**, while keeping RTX 3070 VRAM `<1.2 GiB` via periodic `:erlang.garbage_collect()`.
   - **Portable weights:** Always copy tensors to `Nx.BinaryBackend` in `save!/2` and transfer back in `load!/1` so models move cleanly between CUDA GPU and CPU hosts.
   - **Engine throughput multiplier (`preme@6545078`):** Upgrading `preme` to Pat's cached Layers/Projection/Triggers/UndoDiff release cut 88-game Transformer suite wall time `~3×` (`211s -> 55.2s`, **95.6 games/min**) and enabled 12-world deep tactical ISMCTS inside ~140s per 88 games.

> Historical results. See commit `ea179ca` for the retired implementation.

# Elixir ML Game-AI Ladder, Rung 7 Entity-Link Transformers, Pure RL & DeckLab for PREME (*Magic: The Gathering*)

> **Historical & unreliable results notice:** All win rates, validation metrics, and ablation tables in this document are **historical and unreliable** and should not be used as a baseline. They were generated from earlier recordings predating `preme-agents` `a028278`/`c7e048e` (which had missing combat history, label misalignment, and split leakage across mirrored deals), with a `1 + 4p` score-scale bug, and using search/RL modules (`ismcts_bot.ex`, `mcts_bot.ex`, `pure_rl.ex`, `self_play.ex`) whose lookahead had silent failures. Those retired modules have been removed from `lib/` and remain available in git at commit `b2c6209`.

This report documents the historical seven-rung pure-Elixir machine learning ladder, zero-imitation pure-RL benchmark, locked 85-card out-of-distribution (OOD) generalization suite, and automated deck-tuning harness (`PremeMl.DeckLab`) built in `preme-ml` using **Nx**, **EXLA** (CPU + CUDA GPU), **Scholar**, **Axon**, **Polaris**, and **Bumblebee** across **7,500+ mirror-paired games**.

All models are strictly **hidden-information legal** (inspecting only public zones + the viewer's own hand, masking face-down morph permanents including sort-order priority and structural link names) and **zero card-name memorized** in structured features, entity rules-text signatures, and structural link matrices, trained with strict **game-level train/validation splits**, and executed **100% locally at `$0` inference cost** via `preme-agents`'s `:local` scorer backend.

---

## 1. Architecture Summary — 7-Rung Ladder + Pure RL + DeckLab

1. **Rung 1 — Classical Tabular ML ([`PremeMl.ScholarBot`](../lib/preme_ml/scholar_bot.ex)):** `Scholar` Logistic Value + Ridge centered-log-odds Policy + Ridge Noul (`3.7 KB`, `<1 ms`).
2. **Rung 2 — Deep Neural Policy + Value Network ([`PremeMl.AxonBot`](../lib/preme_ml/axon_bot.ex)):** Residual Value MLP + masked mean/max Set-Context Policy ranker (`767 KB`, `~1 ms`).
3. **Rung 3 — Local Pretrained Transformer "Mini-Jev" ([`PremeMl.BumblebeeBot`](../lib/preme_ml/bumblebee_bot.ex)):** Local `all-MiniLM-L6-v2` with ETS caching, `:text_only` / `:hybrid` scoring heads, scaled via host `Nx.BinaryBackend` streaming to `90,000` Jev-grounded diverse decisions (`194,503` unique cached embeddings, **`0.0965` KL**).
4. **Rung 4 — Hidden-Information-Safe Tactical Lookahead / ISMCTS (`PremeMl.IsmctsBot` — retired, in git at `b2c6209`):** Determinized lookahead directly on `Preme.Engine` until combat/stack settles + batched GPU leaf evaluation + optional 1-ply combat minimax (`combat_minimax?: true`) and neural opponent rollouts (`opp_axon_rt`). Removed because lookahead failures were hidden.
5. **Rung 5 — Multi-Head Entity-Attention Transformers ([`PremeMl.EntityFeatures`](../lib/preme_ml/entity_features.ex) & [`PremeMl.EntityBot`](../lib/preme_ml/entity_bot.ex)):** `24` individual visible game entities × `24` live stats + universal card-name-free rules text, trained via low-RAM streaming chunks (`<3.5 GiB` RAM), reaching **`80.56%`** Value acc (`0.4049` LogLoss) and **`80.02%`** Policy top-1 (`0.0836` KL).
6. **Rung 6 — Super-Teacher Distillation & Deep Cross-Paradigm Search (`PremeMl.MctsBot` & `PremeMl.SelfPlay` — retired, in git at `b2c6209`; `EntityBot.blend_scorers/1` kept):**
   - Wrapping vanilla cloud `Jev v18` with our local RTX 3070 `0.4049` LL Entity Value ensemble + tactical ISMCTS created a **`55.16%`-vs-`Jev v18` Super-Teacher** across **456 games** (`251–204–1`, `33–10` mirror sweeps, `$0` extra API calls), including `140g` on Wave-2 (`53.6%`) and `140g` on Wave-3 (`56.4%`, `12–3` sweeps) covering **156 brand-new non-basic cards** (`0%` overlap with the 85 locked OOD benchmark cards).
   - Distilling Super-Teacher + DAgger games + fresh pure-`v18` `noul` (`93.57%`) into **`Ultimate-ST-v2`** **shattered the `50%` barrier purely locally against cloud `Jev v18`: `125–99–0` (`55.80%`, `23–10` sweeps, `p = 0.035`) over 224 fresh games at `$0` inference!**
7. **Rung 7 — Structurally-Grounded Option-to-Entity Link Transformers ([`PremeMl.EntityLinkBot`](../lib/preme_ml/entity_link_bot.ex)):**
   - Diagnosing `Ultimate-ST-v3`'s OOD weakness (`18–30` / `37.5%` on `ood-izzet-vs-selesnya`) revealed a fundamental binding bottleneck: stripping card names from entities prevents memorization, but forces standard Cross-Attention to *guess* which anonymized entity slot corresponds to `"Cast Flame Slash targeting Balmor, Battlemage Captain"` on unseen cards.
   - `EntityFeatures.extract_entities_v2/2` expands visible context to **`32` entities × `28` stats** (adding opponent graveyard synergy cards `:opp_gy`, `+1/+1` counters, summoning sickness, and legendary flags), and `compute_option_entity_links_sparse/4` computes a **zero-memorization, morph-safe `{K, 32, 4}` structural relation matrix** (`[mentioned?, is_source?, is_target?, is_hand_cast?]`, stored as compact 1-byte `:u8` bitmasks = `16×` smaller RAM, unpacked on GPU).
   - `EntityLinkBot` injects these structural links directly as **learned per-head Cross-Attention logit biases** AND computes **explicit Source & Target Linked-Entity Gather vectors** (`[opt_ctx, src_ent_ctx, tgt_ent_ctx, opt_s_p]`), while fusing its 32-entity Value Transformer with a dedicated Residual Global State MLP.
   - Trained fresh on `4,367` games (`258,089` Value states, `116,560` **100%-Jev-grounded** Policy decisions across `31` decks / `~380+` unique cards, `0%` overlap with the 85 locked OOD cards), **slashing Policy KL `-19.4%` (`0.0840 -> 0.0677`)**, breaking **`81.40%` Value accuracy**, and hitting **`93.75%` / `0.0895` Brier Noul**!
8. **Zero-Imitation Pure RL (`PremeMl.PureRl` — retired, in git at `b2c6209`):** Tabula rasa League Counterfactual AWR + tactical-only pure-neural lookahead from exact `z ∈ {0, 1}` outcomes only (zero Jev/Gemini/Heuristic data). Removed because lookahead failures were hidden.
9. **Automated Deck-Brewing & Playtesting Harness ([`PremeMl.DeckLab`](../lib/preme_ml/deck_lab.ex) & [`mix preme_ml.playtest`](../lib/mix/tasks/preme_ml.playtest.ex)):** Paired-seed A/B card swaps with exact two-sided McNemar binomial `p`-values, 17Lands-style `OH WR / GIH WR / GND WR / IWD / Play%` telemetry, and a two-stage coarse-screen → holdout-verify greedy deck tuner.

---

## 2. Offline Validation Progression (Strict Game-Level Split)

| Model | Arch / Data | Value Acc | Value Brier | Value LL | Policy Top-1 | Policy KL | Noul Acc / Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| `Scholar-v2` (3.7 KB) | Linear, 44k | 72.68% | 0.1938 | — | 60.99% | 0.1989 | 83.12% / — |
| `Axon-v3` (767 KB) | ResNet+Set, 60k | 77.17% | 0.1456 | 0.4369 | 74.06% | 0.1222 | 89.79% / 0.1065 |
| `Bumblebee-Hybrid-v4` | MiniLM+Set, 50k pure `v18+ST` | — | — | — | 78.19% | 0.0992 | — |
| `Bumblebee-Hybrid-v5` | MiniLM+Set, 75k diverse | — | — | — | 78.30% | **0.0965** | — |
| `Bumblebee-Hybrid-v6` | MiniLM+Set, 90k 100%-Jev-grounded | — | — | — | 78.17% *(pk 78.80%)* | 0.0967 | — |
| `EntityBot-v1` (1.4 MB) | `d=64, 4h, 2+1L`, 1,692g | 79.23% | 0.1424 | 0.4340 | 78.88% | 0.0915 | 91.23% / 0.0986 |
| `EntityBot-Mega-L` | `d=128, 8h, 3+2L`, 3,769g | 80.02% | **0.1330** | **0.4049** | 80.02% | 0.0844 | 92.98% / 0.0937 |
| `EntityBot-ST-M` | Mega-M + Super-Teacher-R1 | 80.56% | — | 0.4381 | 79.75% | 0.0860 | 91.03% *(pure v18)* |
| `EntityBot-ST-L` | Mega-L + Super-Teacher-R1 + fresh Noul | 79.36% | — | — | 79.73% | 0.0840 | 93.57% / 0.0931 |
| `EntityBot-ST3-M` | Mega-M + Wave-2 Diverse + ST-v2 | 78.79% | 0.1516 | 0.4789 | 80.31% | 0.0848 | 92.20% / 0.0972 |
| **Rung 7 `EntityLinkBot-M`** | **`d=96`, 32 ent + `opp_gy` + Links, 4,367g** | **81.40%** | 0.1399 | 0.4528 | **81.34%** *(pk 81.45%)* | **0.0691** | 92.26% / 0.0918 |
| **Rung 7 `EntityLinkBot-L`** | **`d=128`, 32 ent + `opp_gy` + Links, 4,367g** | 77.22% *(pk 81.07%)* | 0.1491 | 0.4498 | 80.98% *(pk **81.67%**)* | **0.0677** | **93.75%** / **0.0895** |

*(Rung 5–6b evaluated on `entity_v1.etf` held-out game split `N=10,465 V / 7,873 P / 513 N`; Rung 7 `EntityLinkBot` evaluated on `v2_core_v16_18.etf` strict game split `N=5,452 V / 5,122 P / 336 N`.)*

---

## 3. Grand Championship vs. Full-Strength Cloud `Jev v18` (ALL 14 Matchups, 1,120+ Games)

### 3a. Pure-Elixir Local ML vs. `Jev v18` (`$0` Local Inference, `0` Fallbacks)

| Championship Bot | Seed Blocks | Games | Record (W-L-D) | Win % | Sweeps | 4 Synergy Matchups (64g) |
|---|---|---:|---:|---:|---:|---:|
| *Zero-Imitation `PureRL-G7-SP` (0 data)* | *`2M` (11m)* | *44* | *14–30–0* | *31.82%* | *1–9* | — |
| *Ref: `Gemini Decision 2` vs. `Jev v4`* | *Sprint 1* | *140* | *46–94–0* | *32.86%* | — | — |
| *Ref: `Heuristic` vs. `Jev v18`* | *`1_600_000`* | *110* | *40–69–1* | *36.70%* | — | — |
| Rung 4: `Bumblebee-ISMCTS-v3` | `2M + 3M` | 224 | 97–126–1 | 43.50% | 10–25 | 20–44 (**31.3%**) |
| Rung 6a: `Ultimate-Cross-ISMCTS` | `4M + 5M` | 224 | 105–118–1 | 47.09% | 14–20 | 32–32 (**50.0%**) |
| **Rung 6b: `Ultimate-ST-v2` (PEAK ALL-14)** | **`8M + 9M`** | **224** | **125–99–0** | **55.80%** | **23–10 (`p=0.035`)** | **39–25 (60.9%, `+29.6 pp`!)** |
| Rung 6b+Div: `Ultimate-ST-v3` | `10M + 11M` | 224 | 113–111–0 | 50.45% | 15–14 | 32–32 (50.0%) |
| Rung 7: `Ultimate-Link-v4` | `20M + 21M` | 224 | 110–112–2 | 49.55% | 12–13 | 33–31 (51.6%) |
| **POOLED SUPER-TEACHER LOCAL CHAMPIONS** | **`8M–11M + 20M–21M`** | **672** | **348–322–2** | **51.94%** | **50–37** | **104–88 (54.2%)** |

#### Per-Matchup 224-Game Progression (`Ultimate-ST-v2`, `Ultimate-ST-v3`, `Ultimate-Link-v4` vs. `Jev v18`, 16g/matchup)

| Matchup | Rung 4 (`BB-v3`) | Rung 6b (`ST-v2`) | Rung 6b+Div (`ST-v3`) | Rung 7 (`Link-v4`) |
|---|---:|---:|---:|---:|
| `2004-affinity-vs-uw-control` ★ | 4–12 (25.0%) | **11–5 (68.8%)** | 9–7 (56.3%) | 7–9 (43.8%) |
| `classic-goblins-vs-elves` | 9–7 (56.3%) | **11–5 (68.8%)** | 6–10 (37.5%) | 8–8 (50.0%) |
| `unseen-reanimator-vs-tempo` ★ | 5–11 (31.3%) | **11–5 (68.8%)** | 8–8 (50.0%) | 6–10 (37.5%) |
| `unseen-elves-vs-reanimator` ★ | 5–11 (31.3%) | 9–7 (56.2%) | 7–9 (43.8%) | **11–5 (68.8%)** |
| `2006-pt-honolulu-zoo-vs-orzhov` | 9–7 (56.3%) | 10–6 (62.5%) | **11–5 (68.8%)** | 7–9 (43.8%) |
| `2009-jund-vs-uw-control` | 6–10 (37.5%) | **10–6 (62.5%)** | 8–8 (50.0%) | 9–7 (56.3%) |
| `2015-jeskai-vs-abzan` | 7–9 (43.8%) | 6–10 (37.5%) | 8–8 (50.0%) | **9–7 (56.3%)** |
| `cross-jeskai-vs-uw09` | 8–8 (50.0%) | **10–6 (62.5%)** | **10–6 (62.5%)** | 8–8 (50.0%) |
| `cross-jund-vs-abzan` | 5–11 (31.3%) | 8–8 (50.0%) | 8–8 (50.0%) | **9–7 (56.3%)** |
| `unseen-cats-vs-red-aggro` ★ | 6–10 (37.5%) | 8–8 (50.0%) | 8–8 (50.0%) | **9–7 (56.3%)** |
| `pauper-terror-vs-burn` | 9–7 (56.3%) | **9–7 (56.2%)** | 6–10 (37.5%) | 8–8 (50.0%) |
| `unseen-tempo-vs-red-aggro` | 8–8 (50.0%) | **9–7 (56.2%)** | **9–7 (56.3%)** | 7–9 (43.8%) |
| `1998-draw-go-vs-white-weenie` | 9–6–1 (60.0%) | 8–8 (50.0%) | 8–8 (50.0%) | 7–7–2 (50.0%) |
| `cross-affinity-vs-burn` | 7–9 (43.8%) | 5–11 (31.2%) | 7–9 (43.8%) | 5–11 (31.3%) |
| **TOTAL (224g)** | **97–126–1 (43.50%)** | **125–99–0 (55.80%)** | **113–111–0 (50.45%)** | **110–112–2 (49.55%)** |

### 3b. Hybrid Super-Teacher Across 3 Waves: `Jev v18 + Local Entity-ISMCTS` vs. Vanilla `Jev v18` (456 Games, `$0` Extra API Cost)

| Wave / Deck Pool | Games | Record (W-L-D) | Win % | Mirror Sweeps |
|---|---:|---:|---:|---:|
| Wave 1 (`6M + 7M`, 11 Classics/Foundations) | 176 | **97–78–1** | **55.43%** | **11–2 (`p = 0.0225`)** |
| Wave 2 (`15M`, 5 Brand-New Diverse Matchups, 91 new cards) | 140 | **75–65–0** | **53.57%** | **10–5** |
| Wave 3 (`18M`, 5 Brand-New Diverse Matchups, 65 new cards) | 140 | **79–61–0** | **56.43%** | **12–3** |
| **POOLED HYBRID SUPER-TEACHER (3 WAVES)** | **456** | **251–204–1** | **55.16%** | **33–10 (`p = 0.0006`)** |

---

## 4. True Zero-Shot Generalization: Locked 85-Card Never-Seen OOD Suite

Six brand-new 60-card decks across 3 unseen archetypes (**Izzet Spellslinger vs. Selesnya Tokens**, **Mono-Black Devotion vs. Boros Humans**, **Golgari Rock vs. Simic Flash Ramp**; programmatically verified **85 unique non-basic cards, `0%` overlap with all 31 training decks across Waves 1, 2, and 3**):

| Evaluation on 85 Locked Never-Seen Cards | `Izzet vs Selesnya` | `Mono-B vs Boros` | `Golgari vs Simic` | **Pooled** | **Sweeps** |
|---|---:|---:|---:|---:|---:|
| **Pure Architecture Proof (0 search, `$0`, 72g): `EntityLink-L` (R7) vs. `ST-L` (R6b)** | **`13–11` (`54.2%`)** | **`12–12` (`50.0%`)** | **`17–7` (`70.8%`)** | **`42–30–0` (`58.3%`)** | **`8–2`** |
| `Ultimate-ST-v2` (R6b, `$0`) vs. Cloud `Jev v18` *(72g, `12.5M`)* | `13–11` (`54.2%`) | `12–12` (`50.0%`) | `11–13` (`45.8%`) | `36–36–0` (`50.00%`) | `5–5` |
| `Ultimate-ST-v3` (R6b+Div, `$0`) vs. Cloud `Jev v18` *(144g, `12.5M+14M`)* | `18–30` (`37.5%`) | `22–26` (`45.8%`) | **`27–21` (`56.3%`)** | `67–77–0` (`46.53%`) | `8–13` |
| **`Ultimate-Link-v4` (Rung 7, `$0`) vs. Cloud `Jev v18` *(144g, `12.5M+14M`)*** | **`25–23` (`52.1%`, `+14.6 pp`!)** | **`24–24` (`50.0%`)** | `22–26` (`45.8%`) | **`71–73–0` (`49.31%`)** | **`11–12`** |
| `Ultimate-ST-v2` (R6b, `$0`) vs. `Heuristic` *(72g, `12M`)* | `10–14` (`41.7%`) | `17–7` (`70.8%`) | `16–8` (`66.7%`) | `43–29–0` (`59.7%`) | `12–5` |
| **`Ultimate-ST-v3` (R6b+Div, `$0`) vs. `Heuristic` *(72g, `12M`)*** | **`12–12` (`50.0%`)** | **`16–8` (`66.7%`)** | **`17–7` (`70.8%`)** | **`45–27–0` (`62.5%`)** | **`12–3`** |
| `Ultimate-Link-v4` (Rung 7, `$0`) vs. `Heuristic` *(72g, `12M`)* | `12–12` (`50.0%`) | `15–9` (`62.5%`) | `16–8` (`66.7%`) | `43–29–0` (`59.7%`) | `11–4` |
| `PureRL-G7-SP` (0 Imitation, `<1 ms`) vs. `Heuristic` *(72g, `12M`)* | `7–17` (`29.2%`) | `7–17` (`29.2%`) | **`13–11` (`54.2%`)** | `27–45–0` (`37.5%`) | `5–14` |

---

## 5. Automated Deck Tuning (`PremeMl.DeckLab`) — Live `$0` Tuning Verified by Cloud `Jev v18`

Testing `PremeMl.DeckLab.tune_deck/5` end-to-end on `OOD Simic Flash Ramp` against a 2-deck gauntlet (`OOD Golgari Rock` + `OOD Izzet Spellslinger`):

### 5a. Base Deck 17Lands-Style Per-Card Impact Report (`Axon-v3`, 48g in `30.2s`, `$0`)

| Card | Qty | GIH N | GIH WR | GND WR | **IWD** | OH WR | Play% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Breeding Pool` | 4 | 32 | 50.0% | 12.5% | **+37.5 pp** | 50.0% | 100.0% |
| `Experiment One` | 4 | 38 | 44.7% | 10.0% | **+34.7 pp** | 33.3% | 97.4% |
| `Arbor Elf` | 4 | 34 | 47.1% | 14.3% | **+32.8 pp** | 40.0% | 97.1% |
| `Growth Spiral` | 3 | 38 | 42.1% | 20.0% | **+22.1 pp** | 52.6% | 97.4% |
| `Shardless Agent` | 4 | 35 | 42.9% | 23.1% | +19.8 pp | 37.5% | 91.4% |
| `Frilled Mystic` | 4 | 34 | 35.3% | 42.9% | -7.6 pp | 33.3% | 55.9% |
| `Trygon Predator` | 3 | 30 | 33.3% | 44.4% | **-11.1 pp** | 37.5% | 96.7% |
| `Merfolk Trickster` | 3 | 40 | 35.0% | 50.0% | **-15.0 pp** | 44.4% | 95.0% |

### 5b. Stage-1 Coarse Screen (`Axon-v3`, 432 games, `$0`) → Greedy Composition → Holdout Verification

Stage 1 screened 8 swap candidates on identical paired seeds (`48g` each), correctly rejecting `-3 Growth Spiral +3 Rancor` (`-14.6 pp`, `p = 0.0391`) and selecting the top 4 non-conflicting upgrades:
1. `-3 Merfolk Trickster +3 Strangleroot Geist` (`+16.7 pp`, `+13/-5` flips)
2. `-4 Shardless Agent +4 Mana Leak` (`+12.5 pp`, `+12/-6` flips)
3. `-2 Trygon Predator +2 Elder Gargaroth` (`+4.2 pp`)
4. `-2 Primeval Titan +2 Scavenging Ooze` (`+4.2 pp`)

| Holdout Verification (48 fresh paired games each) | `vs Golgari Rock` | `vs Izzet Spellslinger` | **Overall Record** | **Delta** | **Paired Flips (McNemar `p`)** |
|---|---:|---:|---:|---:|---:|
| **Stage 2: Local Rung 7 `Ultimate-Link-v4` (`$0`)** | `23.8% -> 30.0%` (`+6.2 pp`) | `41.7% -> 58.3%` (`+16.6 pp`) | `15–30 -> 20–24` | **`+12.2 pp`** | `+9 / -4` (`p = 0.2668`) |
| **Stage 3: Independent Cloud `Jev v18`** | `12.5% -> 25.0%` (`+12.5 pp`) | `33.3% -> 66.7%` (`+33.4 pp`) | `11–37 -> 22–26` | **`+22.9 pp`** | **`+12 / -1` (`p = 0.0034`)** |

---

## 6. Zero-Imitation Pure RL League (`PremeMl.PureRl`, `$0`, 2,990 Self-Play Games)

Learning *Magic* strictly from binary win/loss `z ∈ {0, 1}` (zero Jev, zero Gemini, zero Heuristic data; `53m 42s` on RTX 3070):

| Gen | SP Games | Mode | Held-Out `V_sp` | Held-Out `Pi_sp` | vs. `Heuristic` SP (44g) |
|---:|---:|---|---:|---:|---:|
| **0** | 0 | Random Tabula Rasa | — | — | `6–36–2` (**14.3%**, `0–15` swp) |
| 2 | 703 | Pure League AWR | `75.2%` / `0.5332` LL | `0.6653` / `38.9%` | `17–27–0` (38.6%, `2–7` swp) |
| 4 | 1,407 | Pure League AWR | `73.5%` / `0.5877` LL | `0.6893` / `40.6%` | `19–25–0` (43.2%, `5–8` swp) |
| **7** | **2,331** | **League + Tac Pure-Search** | **`77.0%` / `0.4871` LL** | **`0.6636` / `44.6%`** | **`21–23–0` (`47.7%`, `5–6` swp, `7.2s`)** |
| 10 | 2,990 | League + Tac Pure-Search | `72.2%` / `0.6017` LL | `0.5636` / `48.3%` | `17–26–1` (39.5%, `2–7` swp) |

Peak **`PureRL-G7-SP`** (`<1 ms/dec`, ZERO imitation data) final showdowns:
- **vs. `Scholar-v2` (Supervised 44k, 44g):** **`24–20–0` (`54.5%`, `5–3` sweeps)** — tabula rasa Pure RL beat supervised linear ML!
- **vs. `Heuristic` (88g replication, `23.3s`):** **`40–47–1` (`46.0%`, `7–10` sweeps)** — **`38–33–1` (`53.5%`, `7–4` sweeps)** on the 9 non-graveyard-spell matchups (`6–2` Goblins/Elves, `6–2` Unseen Cats, `5–3` Unseen Tempo, `4–3–1` Affinity).
- **vs. `Axon-v2` (Same 767 KB arch, Supervised 44k, 44g):** `15–29–0` (`34.1%`, `2–9` sweeps).
- **vs. Cloud `Jev v18` (`2M` ladder, 44g):** `14–30–0` (`31.8%`, `1–9` sweeps — within `1.1 pp` of cloud `Gemini Decision 2` vs. `Jev v4`).

---

## 7. Key Scientific & Engineering Findings

1. **Structural Option-to-Entity Linking Unlocks True Zero-Shot OOD Transfer:** Stripping card names from entity texts prevents memorization but breaks option-to-entity binding on never-seen cards. Adding card-name-free `[mentioned?, is_source?, is_target?, is_hand_cast?]` links in `EntityLinkBot` cut Policy KL **`-19.4%` (`0.0840 -> 0.0677`)**, beat Rung 6b **`42–30` (`58.3%`, `8–2` sweeps)** single-pass on 85 locked never-seen cards, and swung `ood-izzet-vs-selesnya` **`+14.6 pp`** (`37.5% -> 52.1%`) vs. `Jev v18`.
2. **Self-Distillation Drift Law (`55.80% -> 50.45%`) & Value Calibration Law:** Feeding standalone `:local` ML championship replays into **Value `V(s)`** always helps (objective `z ∈ {0, 1}` outcomes), whereas feeding standalone `:local` moves into **Policy `pi(a|s)`** causes echo-chamber drift (`ST-v3` beat `ST-v2` `53.4%` locally while slipping `55.80% -> 50.45%` vs. `Jev v18`). Similarly, keeping Value ensemble weights anchored on best-LogLoss checkpoints (`Mega-L` `0.4049` LL + `ST-M` `80.56%` acc) outperforms mixing higher-capacity overfitted Value heads (`0.450` LL).
3. **Why Combat Minimax & Neural Rollouts Tied Vanilla Tactical ISMCTS (`44–44` / `36–36` across 248g):** A rigorous 248-game `$0` ablation showed `IsmctsBot` with 4-plan `CoordinatedDecision` combat minimax (`44–44` Classics, `36–36` OOD) and `Axon-v3` opponent rollouts (`44–44`) tied vanilla `Heuristic`-settled tactical ISMCTS — confirming `Preme`'s `Heuristic` blocker settlement is already near-optimal during short tactical rollouts and that model representation quality (`EntityLinkBot`) is the true lever.
4. **BEAM / EXLA GPU & Memory Engineering (`<3.5 GiB` Host RAM, `<1.5 GiB` VRAM):** Storing `EntityLinkBot`'s `{N, 16, 32}` link matrices as 1-byte `:u8` bitmasks on `Nx.BinaryBackend` (`16×` RAM savings — `61 MB` for 116k decisions!) and unpacking to `{B, 16, 32, 4}` `f32` inside the GPU JIT step enabled training 32-entity Transformers on 258k states cleanly on a 31 GiB / RTX 3070 workstation.
5. **Local `$0` Deck Tuning Generalizes Across Pilots (`+22.9 pp`, `p = 0.0034` under `Jev v18`):** Because `PremeMl.DeckLab` combines fast neural paired-seed screening (`Axon-v3`) with 17Lands-style `IWD` diagnostics and exact McNemar statistics, locally discovered upgrades aren't overfitted to one bot's quirks — they transferred with an even larger **`+22.9 pp` (`+12/-1` flips)** lift when piloted cold by frontier cloud `Jev v18`.

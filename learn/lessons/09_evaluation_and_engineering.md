# Lesson 09 — Evaluation Rigor, `DeckLab` & Production BEAM/GPU ML Engineering

*Proving improvements statistically (not by luck), attributing per-card win rates like 17Lands, scaling Elixir ML to 230k+ examples in 3 GB RAM, and a complete ML Debugging Field Guide.*

**Code in `preme-ml`:**
- [`lib/preme_ml/bench.ex`](../../lib/preme_ml/bench.ex) — Mirror-paired duplicate-bridge arena runner
- [`lib/preme_ml/entity_bot.ex`](../../lib/preme_ml/entity_bot.ex) (`train_from_chunks/4`) & [`lib/preme_ml/bumblebee_bot.ex`](../../lib/preme_ml/bumblebee_bot.ex) — Low-RAM streaming binary packing & `:binary.part/3` host gathering
- [`lib/preme_ml/deck_lab.ex`](../../lib/preme_ml/deck_lab.ex) & [`lib/mix/tasks/preme_ml.playtest.ex`](../../lib/mix/tasks/preme_ml.playtest.ex) — Paired-seed A/B deck comparison, exact two-sided McNemar test, 17Lands-style `OH WR` / `GIH WR` / `IWD` attribution, and two-stage deck tuning

**Exercise:** [`learn/exercises/lesson_09.ex`](../exercises/lesson_09.ex) (`mix preme_ml.learn --lesson 9`)

---

## 1. Variance Reduction: Duplicate-Bridge Mirror Pairing (`Bench`)

Magic: The Gathering has huge inherent variance:
- Some matchups are naturally 65–35 favored for one deck (`2004 Affinity` vs. `UW Control`).
- One player might draw 2 lands and stall while the other curves out perfectly.

If you play 44 un-paired random games and Bot A wins `25–19` (`56.8%`), is Bot A genuinely better, or did it just get luckier shuffles? (With 44 independent coin flips, `25–19` happens `~45%` of the time by pure chance!)

**The fix used in [`PremeMl.Bench`](../../lib/preme_ml/bench.ex): Duplicate-Bridge Mirror Pairing!**

Every shuffle `seed` is played **twice**:
- **Game 1 (`swap: false`):** Bot A plays `deck1` (Seat 1), Bot B plays `deck2` (Seat 2) — exact RNG `seed`.
- **Game 2 (`swap: true`):** Bot B plays `deck1` (Seat 1), Bot A plays `deck2` (Seat 2) — **exact same RNG `seed`**!

```text
Duplicate-Bridge Mirror Pair (Identical Shuffle Seed S = 1,600,001):

  Game 1 (swap: false):  [Bot A · Deck 1]  vs  [Bot B · Deck 2]   (Exact same library order!)
  Game 2 (swap: true):   [Bot B · Deck 1]  vs  [Bot A · Deck 2]   (Seats swapped, same cards!)

  Possible Pair Outcomes:
    • Deck 1 had an unstoppable god-draw -> Both bots win with Deck 1 -> 1-1 SPLIT (variance cancels!)
    • Bot A wins with BOTH Deck 1 AND Deck 2                          -> 2-0 SWEEP for A (pure skill!)
    • Bot B wins with BOTH Deck 1 AND Deck 2                          -> 0-2 SWEEP for B
```

Look what happens to variance:
- If `deck1`'s opening hand on `seed = 1600001` was an unstoppable god-draw, BOTH bots win once with it (`1–1` split — variance cancels to zero!).
- The **only** way Bot A scores a **Mirror Sweep (`2–0`)** is by winning with *both* sides of the exact same shuffle — beating Bot B with the strong hand AND outplaying Bot B with the weak hand!

Counting Mirror Sweeps (`sweeps_a` vs. `sweeps_b`, ignoring `1–1` ties) gives a razor-sharp **paired statistical test** — which brings us directly to `DeckLab` and **McNemar's Exact Test**!

---

## 2. Paired-Seed A/B Testing & Exact Two-Sided McNemar Test (`DeckLab`)

Now flip the question from *"which bot is stronger?"* to *"does swapping 2 copies of Card X for 2 copies of Card Y actually make my Magic deck stronger?"*

In `PremeMl.DeckLab`, `compare_variants/5` plays `Base Deck` and `Variant Deck` against the exact same gauntlet on the **exact same shuffle seeds and seat assignments**.

For every paired game key `{opp_id, pair_idx, seat_swap}`, there are 4 possible outcomes:

| | Base Won | Base Lost |
|---|---|---|
| **Variant Won** | Both won (tie — ignore) | **`flips_won` ($b$)** |
| **Variant Lost** | **`flips_lost` ($c$)** | Both lost (tie — ignore) |

Under the null hypothesis ("the card swap does nothing"), every **discordant pair** (a game where Base and Variant got opposite results) is a fair 50/50 coin flip between `flips_won` ($b$) and `flips_lost` ($c$)!

**Exact Two-Sided McNemar Binomial $p$-value** (`DeckLab.mcnemar_exact_p/2`):
Let $n = b + c$ and $k = \min(b, c)$. If you flip a fair coin $n$ times, there are $2^n$ equally likely sequences, and the **binomial coefficient** $\binom{n}{i} = \frac{n!}{i!(n-i)!}$ ("$n$ choose $i$") counts how many of those sequences have *exact* count $i$ tails.
- Example (`11–2` sweeps, $n = 13$): $2^{13} = 8{,}192$ total sequences; $\binom{13}{0} = 1$, $\binom{13}{1} = 13$, $\binom{13}{2} = \frac{13 \times 12}{2 \times 1} = 78$.
- Summing both tails (two-sided: *"better OR worse"*) gives the exact probability of seeing an imbalance at least as extreme as $(b, c)$ by pure luck:

$$p = \min\!\left(1.0,\; 2 \sum_{i=0}^{k} \binom{n}{i} \left(\frac{1}{2}\right)^n\right)$$

```text
Null Distribution of Discordant Flips (n = 13 fair coin flips, e.g., Super-Teacher 11-2 sweeps):

  Prob
       │                     █ █
       │                   █ █ █ █
       │                 █ █ █ █ █ █
       │  ▓▓▓          █ █ █ █ █ █ █ █          ▓▓▓
       └──▓▓▓──────────█─█─█─█─█─█─█─█──────────▓▓▓──
          0 1 2        4 5 6 7 8 9 ...          11 12 13   flips_won (b)
          └─┬─┘                                 └──┬──┘
       Left tail (i <= 2)                    Right tail (i >= 11)
       p = 2 * (1 + 13 + 78) / 8192 = 0.0225 (< 0.05 -> statistically significant!)
```

### Log-Space $\ln\binom{n}{i}$ & What a $p$-Value Actually Means

Notice how `DeckLab` avoids `200!` overflowing `float64` (`> 1.8e308`): since $\binom{n}{k} = \prod_{i=1}^m \frac{n - m + i}{i}$ (where $m = \min(k, n - k)$), taking `ln` turns the product into an overflow-free sum:
$$\ln\binom{n}{k} = \sum_{i=1}^m \Big(\ln(n - m + i) - \ln(i)\Big)$$
Then `exp(log_choose(n, i) - n * ln(2))` works cleanly even for $n = 10{,}000$!

> **Reading $p$-values accurately (avoid the #1 stats trap!):**
> - **What $p = 0.0225$ DOES mean:** *"Assuming the change actually does NOTHING (fair 50/50 coin), there is only a `2.25%` chance of observing `11–2` or more extreme by pure luck."*
> - **What it does NOT mean:** It is *not* "a 97.75% probability the new bot is better" — and if you run 15 useless tests at `p < 0.05`, the chance at least one false-positives by luck is **$1 - 0.95^{15} = 53.7\%$** (see Stage 2 holdout verification below!).

Check two real examples from `preme-ml`:
- **Hybrid Super-Teacher vs. `Jev v18`:** `11–2` mirror sweeps ($b = 11, c = 2, n = 13$) $\implies$ exact two-sided $p = 2 \cdot \frac{\binom{13}{0} + \binom{13}{1} + \binom{13}{2}}{2^{13}} = 2 \cdot \frac{1 + 13 + 78}{8192} = \mathbf{0.0225}$ ($< 0.05$ statistically significant!).
- **`Ultimate-ST-v2` vs. `Jev v18`:** `23–10` mirror sweeps ($b = 23, c = 10, n = 33$) $\implies$ exact two-sided $p = \mathbf{0.035}$!

---

## 3. 17Lands-Style Card Attribution (`OH WR`, `GIH WR`, `IWD`) & Observational Bias

Playing 200 games tells you a deck's overall win rate, but *which specific cards* are carrying the deck and which are dead weight?

`DeckLab.card_impact_report/2` computes the exact metrics popularized by [17Lands](https://www.17lands.com/) for Magic data science:

- **`OH WR` (Opening-Hand Win Rate):** Win rate in games where this card was in your **kept opening hand** (captured on Turn 1 *after* mulligans so mulliganed-away hands aren't misattributed!).
- **`GIH WR` (Games-In-Hand Win Rate):** Win rate in games where you saw this card in your hand (opening hand OR drawn during the game).
- **`GND WR` (Games-Not-Drawn Win Rate):** Win rate in games where you **never drew** this card.
- **`IWD` (Improvement When Drawn):**
  $$\text{IWD} = \text{GIH WR} - \text{GND WR} \quad (\text{in percentage points})$$
- **`Play%` & `AvgT`:** Fraction of games drawn where the card actually hit the stack/battlefield, and average earliest turn played.

### Crucial Data-Science Warning: Observational Confounding!

Never blindly cut every card with negative `IWD` or max out every card with `+15 pp` `IWD`! Why?

**Observational metrics suffer from survivorship / game-length selection bias!**
- **Fast Aggro Deck:** Games you *win* end on Turn 4 (you only draw 10 cards). Games you *lose* drag out to Turn 9 (you draw 15 cards). Therefore, almost *every* card in a fast aggro deck has slightly negative `IWD` just because drawing *more cards* correlates with a longer game (which correlates with losing)!
- **Late-Game Control Finisher:** A 6-mana finisher (`Grave Titan`) might show huge positive `GIH WR`, partly because you only survive long enough to draw it in games where you didn't get run over on Turn 3!

```mermaid
flowchart LR
    subgraph Bias["Why Observational IWD Can Mislead (Confounder!)"]
        GL["Confounder:\nGame Length (Turns)"] -->|"Longer game = more draws"| GIH["Card Seen in Hand\n(GIH = true)"]
        GL -->|"Aggro loses long games;\nControl wins long games"| OUT["Win / Loss Outcome"]
        GIH -.->|"Spurious correlation!\n(Not pure causal impact)"| OUT
    end
```

**That is why `DeckLab` pairs observational attribution with controlled experiments (`tune_deck/5`)!**

```mermaid
flowchart LR
    OBS["17Lands Telemetry\n(OH / GIH / IWD / Screw)"] -->|"Generate swap hypotheses"| ST1["Stage 1: Coarse Paired Screen\nFast Pilot (100-350 g/min)\nscreen_seed_base"]
    ST1 -->|"Greedy compose\nnon-conflicting delta >= min"| COMP["Tuned 60-Card Deck"]
    COMP --> ST2["Stage 2: Unseen Holdout Verify\nStronger Pilot · FRESH Seeds\nverify_seed_base (defeats p-hacking!)"]
    ST2 -->|"Exact McNemar p-value"| SHIP["Ship Only Verified Upgrades"]
```
1. Use `IWD` / `OH WR` / `screw_rate` / `flood_rate` to generate **hypotheses** (candidate swaps).
2. **Stage 1 (Coarse Screen):** Run paired-seed A/B experiments (`compare_variants/5`) on a fast local pilot (`100–350 games/min`) to find positive swaps.
3. **Stage 2 (Unseen Holdout Verification):** Combine top non-conflicting swaps and re-test `Tuned` vs. `Base` on **brand-new unseen `:verify_seed_base` seeds** (optionally with a stronger pilot like `EntityBot` or `Ultimate-ST-v2`)!

**Why is the unseen holdout stage mandatory?** Because if you test 20 random card swaps on the same seeds, by pure luck one swap will look like `+4 pp` (**multiple-comparisons overfitting / p-hacking**). Only gains that survive on *fresh unseen seeds* are real!

### Live Proof: `$0` Local Deck Tuning Verified by Frontier Cloud `Jev v18`

Starting from `OOD Simic Flash Ramp` against `OOD Golgari Rock + OOD Izzet Spellslinger`, `DeckLab` spotted the two worst-IWD cards (`Merfolk Trickster` `-15.0 pp`, `Trygon Predator` `-11.1 pp`), screened 8 candidate swaps locally at `$0` on fast `Axon-v3` (432 games), greedily composed 4 non-conflicting upgrades, and verified on **48 fresh unseen holdout seeds**:

| Verification Pilot (48 fresh paired games each) | Base Deck | DeckLab-Tuned (4 swaps) | Delta | Paired Flips (McNemar `p`) |
|---|---:|---:|---:|---:|
| **Local Rung 7 `Ultimate-Link-v4` (`$0`)** | `15–30` (`33.3%`) | **`20–24` (`45.5%`)** | **`+12.2 pp`** | `+9 / -4` (`p = 0.2668`) |
| **Independent Cloud `Jev v18`** | `11–37` (`22.9%`) | **`22–26` (`45.8%`)** | **`+22.9 pp`** | **`+12 / -1` (`p = 0.0034`)** |

The locally tuned deck didn't overfit to `Axon-v3`'s quirks — it **doubled win rate (`22.9% -> 45.8%`, `p = 0.0034`) when piloted cold by frontier cloud `Jev v18`**!

---

## 4. Production BEAM / EXLA Memory Engineering

Most ML tutorials run on tiny datasets that fit trivially in RAM. In `preme-ml`, scaling `EntityBot` to **4,167 games (`230,000+` Value states, `166,000+` Policy decisions)** on a single RTX 3070 (`8 GB` VRAM) and desktop RAM initially exploded past **`20 GiB` RAM** and crashed with CUDA OOM!

Look at how `EntityBot.train_from_chunks/4`, `BumblebeeBot.train/3`, and `EntityLinkBot` (and the retired `PureRl` prototype) solved it — cutting peak RAM **7×** (`>20 GiB -> ~3 GiB`) and keeping GPU VRAM **`<1.2 GiB`**:

```mermaid
flowchart LR
    DISK["Disk: ~400-game .etf Chunks\n(4,167 games total)"] -->|"Stream 1 chunk at a time\n+ :erlang.garbage_collect()"| PACK["Flat f32 Host Binary\nNx.BinaryBackend (~3 GiB RAM)"]
    PACK -->|":binary.part/3 zero-copy slice\n(256 rows per mini-batch)"| BATCH["Tiny Mini-Batch\n{256, ...}"]
    BATCH -->|"Nx.backend_transfer()"| GPU["RTX 3070 GPU VRAM (<1.2 GiB)\nEXLA.jit step_fn\n+ GC every 20 batches reaps NIFs"]
```

1. **Stream Small Chunks & Immediately GC Elixir Lists:**
   A list of `230,000` Elixir maps containing nested float lists takes `~15 GiB` on the BEAM heap (each list cell = 16 bytes + boxed 64-bit floats!). Loading one `~400`-game `.etf` chunk at a time, packing it directly into flat 32-bit `Nx.BinaryBackend` binaries (`4` bytes per float, zero pointer overhead!), concatenating flat binaries (`concat_host_tensors/1`), and calling `:erlang.garbage_collect()` drops memory by **10×**.
2. **Keep Full Datasets on Host (`Nx.BinaryBackend`), Transfer Only Mini-Batches to GPU (`:binary.part/3`):**
   Never put a 1.5 GB dataset tensor on `EXLA.Backend` (it eats VRAM, and `Nx.take(x_tr, perm)` allocates a *second* 1.5 GB shuffled copy every epoch -> instant CUDA OOM!).
   Instead, keep `x_tr` in host RAM as an `Nx.BinaryBackend` tensor, and gather each 256-row mini-batch with **zero-copy sub-binary slicing**:
   ```elixir
   # From BumblebeeBot / EntityLinkBot
   out_bin =
     for i <- idx_list, into: <<>> do
       :binary.part(bin, i * row_bytes, row_bytes)
     end
   Nx.from_binary(out_bin, type, backend: Nx.BinaryBackend)
   |> Nx.reshape(List.to_tuple([length(idx_list) | tail_dims]))
   ```
   Only that tiny `256`-row batch ever touches the GPU!
3. **Periodic `:erlang.garbage_collect()` inside the batch loop:**
   Because EXLA GPU tensors are represented on the BEAM heap as tiny NIF resource handles (~32 bytes), the BEAM GC doesn't realize each handle pins megabytes of CUDA VRAM! Calling `:erlang.garbage_collect()` every `20–25` batches frees dead NIF handles immediately, keeping RTX 3070 VRAM pinned below **`1.2 GiB`**!
4. **Always Set `preallocate: false` in `config/config.exs`:**
   By default XLA grabs 75% of GPU VRAM at startup. Setting `cuda: [platform: :cuda, preallocate: false]` lets EXLA allocate only what it needs and play nicely with other local processes.

---

## 5. The `preme-ml` ML Debugging Field Guide

Bookmark this table — every single row happened in real life during `preme-ml`, and every single one recurs across real-world ML engineering:

| Symptom | Actual Root Cause in `preme-ml` | How to Catch & Fix |
|---|---|---|
| Val Top-1 `78%`, live win rate **`8%`** | **Temporal leakage** (`beat[i].projection` post-action state) | Thread `prev_proj`; verify live features match offline byte-for-byte |
| Model aces training decks, bombs unseen decks | **Card-name / deck memorization** or leaky beat/game-ID val split | Strip card names; split strictly by deal `phash2({matchup_id, seed})`; test on 0%-overlap OOD decks |
| Naive MCTS drops **`-11.4 pp`** vs. simpler search | **Missing quiescence** (evaluating mid-stack or mid-combat) | Resolve stack/combat cleanly (`quiesce_to_settled`) before calling `V(s)` |
| Pure RL search collapses to **`2.3%`** ("pass forever") | Searching empty-stack main phase with shallow `V(s')` | Restrict lookahead to tactical decisions (combat, stack, targets) |
| Scaling data `2×` improves Value LL (`0.4049`) but **hurts** live play | **Stale teacher dilution** (`v8–v15` policy & `24.6%` over-mulligan) | Pretrain Value broadly; fine-tune Policy & `reset_noul?` on peak-ELO data |
| Naive self-play regresses (`39.1%`) | Short-horizon main-phase bias in MCTS targets | Use Hybrid Super-Teacher (`Jev + local search`) + DAgger distillation |
| New local model beats old local model (`53.4%`) yet drops vs. `Jev` (`55.8% -> 50.5%`) | **Self-distillation echo-chamber drift** (training Policy on standalone `:local` moves) | Feed `:local` games into **Value** (`z ∈ {0,1}`), keep **Policy** anchored on Super-Teacher |
| RL oscillates after Gen 7 (`47.7% -> 34.9%`) | Small rolling buffer forgets earlier diverse meta | Keep anchor buffers & historical league checkpoints (PFSP) |
| Saved `.etf` model loads garbage / crashes on CPU | Serialized `EXLA.Backend` NIF refs instead of float bytes | `Nx.backend_copy(t, Nx.BinaryBackend)` in `save!/2` |
| CUDA OOM / 20 GB RAM during training | Shuffling huge dataset on GPU + holding Elixir lists | Flat `f32` `Nx.BinaryBackend` packing + `:binary.part/3` + periodic GC |
| "Improved" deck swap loses on next run | Unpaired noise or **multiple-comparisons p-hacking** | Paired seeds + McNemar exact $p$ + mandatory unseen holdout seeds |

---

## 6. Concept Check

**Q1.** In a paired-seed A/B test of 100 games (`Base` vs. `Variant`), `Base` wins `52` games and `Variant` wins `60` games. Looking at the paired outcomes: both won `48`, both lost `36`, Variant flipped `12` losses into wins (`flips_won = 12`), and Variant flipped `4` wins into losses (`flips_lost = 4`).
Why is McNemar's test on `(12, 4)` far more statistically powerful than an unpaired two-proportion test on `52/100` vs. `60/100`?

<details>
<summary>Answer & Explanation</summary>

An unpaired test treats `52/100` vs. `60/100` as two noisy independent samples (giving $p \approx 0.25$ — completely inconclusive!). Paired seeds hold the exact shuffles and matchups constant, canceling the `84` identical outcomes and revealing a crisp `12 vs. 4` directional imbalance ($p = 0.0768$, almost 3× sharper!). When seeds are paired, you measure the *pure effect of the change* without shuffle noise.

</details>

**Q2.** In `DeckLab.extract_telemetry/2`, why must `oh_cards` (Opening Hand) be captured on the **first Turn 1 non-pregame beat** rather than `initial_projection`, and why must `gih_cards` ignore pregame beats?

<details>
<summary>Answer & Explanation</summary>

Because players can **mulligan** during `:pregame`! If you capture hands during `:pregame`, cards you shipped back into your library on a mulligan would falsely be counted as "in your opening hand" and "drawn in hand" — polluting both `OH WR` and `GIH WR` (especially making cards in mulliganed-away 0-land hands look artificially terrible!). Waiting until Turn 1 (`phase != :pregame`) captures the exact *kept* opening hand.

</details>

**Q3.** Why does `BumblebeeBot` / `EntityLinkBot` call `:erlang.garbage_collect()` every 20 batches even though Elixir has automatic garbage collection?

<details>
<summary>Answer & Explanation</summary>

EXLA GPU tensors are represented on the BEAM process heap as tiny NIF resource pointers (~32 bytes each) that own megabytes of off-heap CUDA GPU VRAM. Because the BEAM GC triggers based on *BEAM heap growth*, thousands of tiny 32-byte handles can accumulate before the BEAM bothers to run GC — exhausting 8 GB of GPU VRAM while BEAM RAM looks tiny! Explicit periodic `:erlang.garbage_collect()` reaps those dead NIF handles promptly and triggers EXLA's C++ destructors to free VRAM.

</details>

**Q4.** You test 15 candidate 2-card swaps in `DeckLab` on 40 games each, pick the single best swap (`+5.0 pp`, `p = 0.04`), and immediately ship it without Stage 2 holdout verification. Why might that swap actually make your deck *worse*?

<details>
<summary>Answer & Explanation</summary>

**Multiple-comparisons problem (winner's curse):** Even if *all 15 swaps have zero true effect* (`0.0 pp`), testing 15 independent hypotheses at `p = 0.05` has a $1 - 0.95^{15} \approx \mathbf{53.7\%}$ chance of producing at least one false positive! Selecting the maximum of 15 noisy estimates strongly biases the observed delta upward. Re-evaluating the composed tuned list on **fresh unseen seeds** (`verify_seed_base`) gives an unbiased estimate of the true gain.

</details>

---

## 7. Hands-On Exercise

Open [`learn/exercises/lesson_09.ex`](../exercises/lesson_09.ex) and implement the exact evaluation, binomial statistics, attribution, and host-streaming primitives of `Bench`, `DeckLab`, and `EntityBot`:

1. `mirror_sweep_summary/1` — Given paired game results (`[%{matchup_id, pair_idx, winner_side: "A" | "B" | "D"}, ...]`), compute `%{wins_a, wins_b, draws, win_pct, sweeps_a, sweeps_b}` where a sweep requires both games of a `{matchup_id, pair_idx}` pair to be won by the same side.
2. `fair_coin_exact_prob/2` & `mcnemar_exact_p/2` — Compute exact single-point binomial probabilities $\binom{n}{k}(1/2)^n$ and the exact two-sided McNemar binomial $p$-value in log space (`log_choose(n, i) - n * ln(2)`) so large $n$ (like `n = 200`) never overflows `float64`!
3. `card_impact_report/2` — Implement 17Lands-style per-card attribution (`oh_n`, `oh_wr`, `gih_n`, `gih_wr`, `gnd_n`, `gnd_wr`, `iwd = gih_wr - gnd_wr`, `played_pct`, `avg_first_turn`) on decisive games (`outcome in [:win, :loss]`), sorted by `{-iwd, -gih_wr, card}`.
4. `gather_host_rows/2` — Implement the low-RAM `:binary.part/3` host row gather on an `Nx.BinaryBackend` tensor of arbitrary rank `{N, d1, d2, ...}` and any numeric type (`:f32`, `:s32`, `:u8`), returning a gathered `Nx.BinaryBackend` tensor of shape `{length(idx_list), d1, d2, ...}`.

Run the automated verifier:

```sh
mix preme_ml.learn --lesson 9
```

---

## Where to Go Next

Congratulations! If you've worked through Lessons 00–09 and solved the exercises, you have implemented — from scratch in Elixir and `Nx` — the entire modern machine learning stack:
- Classical linear models & closed-form Ridge normal equations (`Scholar`)
- Residual deep networks, autodiff, AdamW, masking & Set-Context (`Axon`, `Polaris`)
- Transfer learning with frozen Transformers & ETS memoization (`Bumblebee`)
- Imperfect-information determinized search, quiescence & combat minimax (historical `IsmctsBot`, retired in D2; succeeded by `NativeNn.Search`)
- Multi-Head Self-Attention & Cross-Attention Transformers (`EntityBot`)
- Multi-ply Minimax PUCT MCTS, virtual loss, Product-of-Experts ensembles, DAgger & Super-Teacher distillation (historical `MctsBot` / `SelfPlay`, retired in D2; succeeded by `NativeNn.Search` / `NativeNn.ExpertIteration`)
- Structural graph attention biases & entity linking for zero-shot OOD generalization (`EntityLinkBot`)
- Tabula rasa Reinforcement Learning with Gumbel exploration, Counterfactual AWR & self-play leagues (historical `PureRl`, retired in D2; succeeded by `NativeNn.ExpertIteration`)
- Duplicate-bridge evaluation, McNemar tests, 17Lands attribution & production BEAM/GPU memory streaming (`Bench`, `DeckLab`)

Next, explore the live codebase in `lib/preme_ml/` and `test/`, run `mix preme_ml.learn --solutions` to compare your implementations against the reference solutions, or try training your own mini-bot on `PremeAgents.Demo.setup()`!

# Lesson 06 — Rung 6: Multi-Ply MCTS, Ensembling & Super-Teacher Distillation (`MctsBot`, `SelfPlay`, `blend_scorers`)

*Breaking the imitation ceiling via multi-ply search, ensembling, and distillation.*

> **Note:** `lib/preme_ml/mcts_bot.ex` and `lib/preme_ml/self_play.ex` were removed because their lookahead failed silently; their source remains in git at commit `b2c6209` (`git show b2c6209:lib/preme_ml/mcts_bot.ex`, `git show b2c6209:lib/preme_ml/self_play.ex`). `EntityBot.blend_scorers/1` remains in `lib/preme_ml/entity_bot.ex`. Past benchmark results cited in this lesson are **historical and unreliable**. The self-contained exercise for this lesson still runs via `mix preme_ml.learn --lesson 6`.

**Code:**
- `lib/preme_ml/mcts_bot.ex` *(removed; in git at `b2c6209`)* — Wave-batched multi-ply Minimax PUCT Information-Set MCTS with belief weighting and quiescence
- `lib/preme_ml/self_play.ex` *(removed; in git at `b2c6209`)* — AlphaZero-style Expert Iteration self-play loop & dataset merger
- [`lib/preme_ml/entity_bot.ex`](../../lib/preme_ml/entity_bot.ex) — `blend_scorers/1` cross-paradigm Product-of-Experts ensembling

**Exercise:** [`learn/exercises/lesson_06.ex`](../exercises/lesson_06.ex) (`mix preme_ml.learn --lesson 6`)

---

## 1. Beyond 1-Ply Lookahead: Multi-Ply Information-Set MCTS (`MctsBot`)

In Lesson 04 (`IsmctsBot`), search only branched at the root (1 ply) and rolled out linearly. What about a 2- or 3-step sequence like:
1. Activate `Arcbound Ravager` (sacrifice an artifact) →
2. Equip `Cranial Plating` to `Ornithopter` →
3. Opponent casts `Mana Leak` or chooses optimal blocks?

To explore multi-step trees without blowing up exponentially, AlphaZero introduced **Neural-Guided Monte Carlo Tree Search (PUCT)**, adapted to imperfect information as **Single-Observer Information-Set MCTS (`SO-ISMCTS`)**.

### The PUCT Selection Formula

Every tree node tracks total visits $N$, and every child action $a$ tracks:
- $n_a$: visit count (sum of world belief weights)
- $w_a$: cumulative backed-up win value (from the **root viewer's** perspective!)
- $p_a = \pi(a \mid s)$: neural policy prior
- $vl_a$: temporary **virtual loss** (for wave batching)

At every tree node, we pick the child maximizing **PUCT** (Predictor + Upper Confidence Bound for Trees):

$$\text{PUCT}(a) = \underbrace{V_{\text{actor}}(a)}_{\text{Exploitation}} + \underbrace{c_{\text{puct}} \cdot p_a \cdot \frac{\sqrt{N}}{1 + n_a + vl_a}}_{\text{Exploration}}$$

Look at `select_puct_child/3` in `lib/preme_ml/mcts_bot.ex` *(git `b2c6209`)*:

```elixir
eff_n = ch.n + ch.vl
q = if eff_n > 0.0, do: ch.w / eff_n, else: 0.5
val_term = if maximize?, do: q, else: 1.0 - q
val_term + c_puct * ch.p * sqrt_n / (1.0 + eff_n)
```

Notice three elegant ideas packed into four lines:
1. **Exploitation vs. Exploration:** High-value moves (`val_term`) get re-visited; high-prior moves (`p_a`) with few visits (`1 + eff_n` small) get tried early; as `eff_n` grows, the exploration bonus shrinks and search focuses on the true best lines.
2. **Minimax Sign-Flip (`if maximize?, do: q, else: 1.0 - q`):** Every node stores `w` from the **root viewer's** point of view. When `node.actor != viewer_id` (it's the opponent's turn to block or respond!), the opponent tries to **minimize** our win probability — which is identical to maximizing **`1.0 - q`**!
3. **Neural internal priors (`fast_policy_fn`):** Instead of using `Heuristic` inside the tree, `MctsBot` expands internal nodes using a fast `<1 ms` neural policy (`AxonBot`/`ScholarBot`).

### Wave Batching & Virtual Loss

If you evaluate 1 leaf per EXLA call, GPU/CPU batching is wasted. So `MctsBot` runs **waves** of `wave_size = 8` simulations, evaluates all 8 leaves in **one** batched EXLA call, and then backpropagates all 8 results!

```mermaid
flowchart LR
    SEL["1. Select (x8 sims)\nMinimax PUCT + Add Virtual Loss vl"] --> EXP["2. Expand New Node\nfast_policy_fn (<1 ms priors)"]
    EXP --> QUI["3. Quiesce Leaf\nResolve stack & combat cleanly"]
    QUI --> EVAL["4. Single Batched EXLA Call\nEvaluate all 8 settled leaves V(s')"]
    EVAL --> BP["5. Backpropagate\nUndo vl, add (weight, weight * V)"]
    BP -->|"Next wave (until time_budget_ms)"| SEL
```

**Wait — subtle concurrency bug!** If you traverse the exact same tree 8 times *before* backpropagating any values, wouldn't all 8 simulations walk down the **exact same path**?!

**Yes!** And the fix is **Virtual Loss (`virtual_loss = 0.18`)**:

```text
Wave of 2 Parallel Simulations (Before EXLA Returns):

                  [Root: Viewer (maximize Q)]
                     /                   \
      Edge A (n=1, w=0.60)           Edge B (n=1, w=0.60)
         │  ▲                           ▲
         │  │ Sim 1 picks A & adds      │ Sim 2 sees A penalized
         │  │ vl = +0.18 -> Q drops     │ (0.508 < 0.600) so it
         │  │ from 0.600 -> 0.508!      │ FANS OUT to Edge B!
         ▼
   [Child: Opponent (minimize Q -> maximize 1 - Q)]
         │
         ▼  Quiesce -> Leaf s' -> Batch EXLA V(s') -> Backprop: vl -= 0.18, n += w, w += w*V
```
- While Simulation 1 descends through edge `(node, a)`, it temporarily adds `vl = 0.18` to `ch.vl` and `node.visits` (without adding to `ch.w`).
- Because `q = ch.w / (ch.n + ch.vl)` temporarily drops (for the maximizing player) AND `1 / (1 + eff_n)` shrinks, Simulation 2 sees edge `a` as slightly less attractive and naturally **fans out to explore alternative branches**!
- After the batched EXLA evaluation returns, `backprop/5` subtracts `vl` back out and adds the true `(weight, weight * value)`!

### Belief-Weighted Determinization (100% Legal)

Suppose it's your turn and your opponent passed with **2 untapped Islands and cards in hand**. In real Magic, that publicly observed behavior makes it *much more likely* they're holding an instant or flash card than a random shuffle of their library predicts!

Look at `world_belief_weight/3` in `lib/preme_ml/mcts_bot.ex` *(git `b2c6209`)*:
- It checks ONLY public information (`opp_holding_open_mana?`: opponent has $\ge 2$ untapped lands and $\ge 1$ card in hand on our turn).
- When inspecting each legally sampled determinized world, if that sample dealt an `:instant` or `:flash` card to opponent's hand, it weights that world **`1.25`** (otherwise **`0.85`**) during backpropagation! Zero hidden-info cheating, smarter counterspell awareness!

### Quiescence in Multi-Ply MCTS (`+11.4 pp` Discovery!)

Just like in Rung 4, an early `MctsBot v1` evaluated newly expanded internal nodes *immediately* (often mid-stack or right after declaring attackers), scoring only `38.6%` vs. `Bumblebee-ISMCTS-v3`. Adding `quiesce_to_settled/6` — resolving pending stack/combat cleanly before calling `V(s)` — immediately jumped **`+11.4 pp`** (`50.0%` vs. `BB-ISMCTS-v3`, `53.5%` / `0` losing matchups vs. `EntityBot-v1`)!

---

## 2. Cross-Paradigm Ensembling: Product of Experts (`blend_scorers/1`)

Why did `EntityBot` (`ST-M`, `ST-L`) AND `Bumblebee-Hybrid-v4` work better **together** than either alone?

Because different model families make **uncorrelated errors**:
- `EntityBot` (Multi-Head Self-Attention + Cross-Attention) understands card-to-card board synergies and graveyard combos.
- `Bumblebee-Hybrid` (Role-header conditioning + MiniLM option text + Set-Context) has sharper archetype-level text instincts.

How should you combine probability distributions $P^{(1)}, P^{(2)}, \dots, P^{(M)}$ with weights $w_1, \dots, w_M$ ($\sum w_m = 1$)?

You have two choices:
1. **Linear Probability Averaging (Mixture of Experts):** $p_i = \sum_m w_m P^{(m)}_i$
2. **Geometric Mean in Log-Space (Product of Experts):**
   $$\log \tilde{p}_i = \sum_{m=1}^M w_m \ln P^{(m)}_i, \qquad p = \text{softmax}(\log \tilde{p})$$

Look at `EntityBot.blend_scorers/1`: it uses **Product of Experts** for `"choice"` distributions (and linear averaging for binary `"noul"` probabilities).

> **Why log-space addition = geometric multiplication:** Remember Lesson 01's log rule: $w_1 \ln p_1 + w_2 \ln p_2 = \ln(p_1^{w_1} \cdot p_2^{w_2})$. Exponentiating inside `softmax` literally multiplies the experts' probabilities together (weighted geometric mean) without ever risking `float64` underflow!

**Why Product of Experts?** Suppose Model A says `[0.90, 0.10]` (very confident Move 1 wins) and Model B says `[0.55, 0.45]` (mildly prefers Move 1), while on a blunder Model A says `[0.001, 0.999]` (veto!).
- Linear averaging lets one uncertain model dilute a veto (`0.5 * 0.001 + 0.5 * 0.40 = 0.20`).
- Product of Experts multiplies probabilities (adds log-probs), so **every expert holds a soft veto** (`ln(0.001) = -6.9` heavily suppresses blunders) while preserving crisp, calibrated sharpness!

```text
When Expert A spots a blunder (P = 0.001) and Expert B is unsure (P = 0.50), equal weights (0.5 / 0.5):

  Linear Average (Mixture):    P(blunder) = 0.5*0.001 + 0.5*0.50 = 0.251  █████         (still 25%!)
  Product of Experts (log):    P(blunder) = softmax(0.5*ln(0.001)...) = 0.031  ▋        (vetoed!)
```

---

## 3. Why Naive Self-Play Regressed — and How Super-Teacher Distillation Broke `50%`!

This is the climax of the entire 6-rung supervised/search ladder. Follow the real scientific story from [`docs/ELIXIR_ML_RESULTS.md`](../../docs/ELIXIR_ML_RESULTS.md):

### The Imitation Ceiling (`47.09%`)
By Rung 6a, `Ultimate-Cross-ISMCTS` (5-layer `Mega-M/L-v18` + `BB-v3` + `0.4049 LL` Value + 12-world ISMCTS) crushed `Heuristic` **`69.8%`** (`81.3%` on Unseen Foundations!) — yet against full-strength cloud `Jev v18`, it plateaued at **`47.09%`** (`105–118–1` over 224 games).

Why? **Behavioral cloning hits an imitation ceiling** — and suffers from **covariate shift**:
- During training, our local model only ever sees boards reached by `Jev v18` playing against `Jev v18`.
- During live play, the moment our local model makes a tiny mistake, it enters a slightly unfamiliar board state never seen in `Jev`'s replays — causing compounding errors!

### Attempt 1 (Negative Finding!): Naive AlphaZero Self-Play (`39.1%`)
We tried `PremeMl.SelfPlay`: play self-play games with `EntityBot + MctsBot` (`mode: :synergy`), distill `pi_mcts` back into `EntityBot-RL-Gen2`. Result? **Regressed to `39.1%` (`34–53–1`) vs. `EntityBot-v1`!**

Why? Because in Magic, 2-ply main-phase search still has **horizon bias** — it over-values immediate board development and under-values long-term card advantage / holding up counterspells, corrupting the distilled policy!

### Attempt 2 (Breakthrough!): Hybrid Super-Teacher + DAgger Distillation (`55.80%`!)

We flipped the problem on its head with a three-step closed loop:

```mermaid
flowchart TD
    JEV["Cloud Jev v18\n(Base Teacher)"] --> ST["Hybrid Super-Teacher\nJev v18 + Local Entity Value (0.4049 LL)\n+ 12w Tactical ISMCTS ($0 extra API)"]
    LOC["Local Entity Value\n(RTX 3070)"] --> ST
    ST -->|"176g vs Jev v18:\n55.43% (11-2 sweeps, p=0.0225)"| DATA["Super-Teacher (175g)\n+ Rung 6a DAgger (223g)\n+ Pure v18 Replays"]
    R6A["Rung 6a Losses vs Jev\n(DAgger Covariate-Shift Audit)"] --> DATA
    DATA -->|"Distill + reset_noul?: true"| ENS["100% Local Ensemble\nST-M (80.56% Val) + ST-L (93.57% Noul)\n+ Bumblebee-Hybrid-v4 (0.0992 KL)"]
    ENS -->|"blend_scorers + 16w ISMCTS"| CHAMP["Ultimate-ST-v2 (100% Local, $0)\n125-99 vs Cloud Jev v18 (55.80%, p=0.035!)"]
```

```
Step 1: Build a HYBRID SUPER-TEACHER ($0 extra Jev API calls!)
   Wrap cloud Jev v18 with our local RTX 3070 Entity Value Ensemble (0.4049 LL)
   + 12-world Tactical ISMCTS.
   Result: Beat vanilla Jev v18  97–78–1  (55.43%, 11–2 sweeps, p = 0.0225) over 176 games!

Step 2: Audit the 224 Rung 6a losses (Error Analysis + DAgger!)
   Auditing real replays exposed 3 concrete leaks:
     (a) 24.6% vs 19.7% over-mulliganing from stale v8–v15 noul weights
     (b) Blue control/tempo passivity
     (c) Under-trained Bumblebee-Hybrid-v3 (only 25k older decisions)
   AND those 223 games of Rung 6a playing against Jev v18 are pure DAgger
   (Dataset Aggregation) gold: they show how Jev v18 punishes our own bot's states!

Step 3: Distill Super-Teacher + DAgger back into 100% LOCAL models!
   - ST-M (80.56% Value acc)
   - ST-L (0.0840 Policy KL + from-scratch pure-v18 93.57% Noul acc via reset_noul?: true)
   - Bumblebee-Hybrid-v4 (50k pure v18 + ST decisions -> 0.0992 KL / 78.19% top-1)
   - Pair via blend_scorers + 16-world Tactical ISMCTS -> Ultimate-ST-v2!
```

### The Result: Breaking 50% Purely Locally at `$0` Inference!

| Championship Bot vs. Cloud `Jev v18` (224 Fresh Unseen Games, All 14 Matchups) | Record | Win % | Sweeps | 4 Synergy Matchups |
|---|---|---:|---:|---:|
| Rung 4: `Bumblebee-ISMCTS-v3` | `97–126–1` | `43.50%` | `10–25` | `31.3%` (`20–44`) |
| Rung 6a: `Ultimate-Cross-ISMCTS` | `105–118–1` | `47.09%` | `14–20` | `50.0%` (`32–32`) |
| **Rung 6b: `Ultimate-ST-v2` (Batch 1, `8M`)** | **`61–51–0`** | **`54.46%`** | **`9–4`** | — |
| **Rung 6b: `Ultimate-ST-v2` (Batch 2, `9M`)** | **`64–48–0`** | **`57.14%`** | **`14–6`** | — |
| **Rung 6b: `Ultimate-ST-v2` POOLED** | **`125–99–0`** | **`55.80%`** | **`23–10` (`p=0.035`)** | **`60.9%` (`+29.6 pp`!)** |

`Ultimate-ST-v2` finished `>= 50%` on **12 of 14 matchups**, surged **`+43.8 pp`** on `2004 Affinity` (`25.0% -> 68.8%`) and **`+37.5 pp`** on `Unseen Reanimator vs Tempo` (`31.3% -> 68.8%`), and ran **100% locally at `$0` per game**!

---

## 4. Concept Check

**Q1.** In `MctsBot.select_puct_child/3`, suppose a node belongs to the **opponent** (`actor != viewer_id`). Child A has `w = 0.2, n = 1.0` (`q = 0.20`, meaning *viewer* only has 20% win rate if opponent picks A). Child B has `w = 0.8, n = 1.0` (`q = 0.80`). Assuming equal priors `p_A = p_B`, which child will PUCT pick for the opponent and why?

<details>
<summary>Answer & Explanation</summary>

Because `maximize?` is `false`, `val_term = 1.0 - q`. Child A gets `val_term = 1.0 - 0.20 = 0.80` (great for opponent!), while Child B gets `val_term = 1.0 - 0.80 = 0.20`. PUCT picks **Child A** — modeling an adversary choosing the response that minimizes the root viewer's win probability.

</details>

**Q2.** What breaks in wave-batched MCTS if you set `virtual_loss = 0.0`? And what breaks if you forget to subtract `vl` during `backprop/5`?

<details>
<summary>Answer & Explanation</summary>

- If `virtual_loss = 0.0`: All `wave_size = 8` simulations inside a wave see identical `(n, w, visits)` before EXLA returns, so every simulation walks down the **exact same path** — wasting 7/8 of your batch!
- If you forget to undo `vl` in `backprop/5`: Every visit permanently adds fake zero-value denominator weight `vl`, systematically biasing `Q = w / n` downward toward `0.0` for frequently visited nodes!

</details>

**Q3.** Explain **covariate shift** and why mixing the 223 games of `Ultimate-Cross-ISMCTS vs. Jev v18` into training (DAgger) was so valuable even though `Ultimate-Cross-ISMCTS` lost `47.1%` of those games!

<details>
<summary>Answer & Explanation</summary>

When a student bot plays live, its own slightly imperfect moves steer games into board states that never appear in pure `Jev vs. Jev` replays (covariate shift). In `Ultimate-Cross-ISMCTS vs. Jev v18`, **every `Jev v18` decision** in those 223 games is an expert demonstration *explicitly conditioned on the distribution of states our local bot actually creates* — teaching our bot both how to punish opponent mistakes and how to recover from its own!

</details>

**Q4.** Compare linear averaging vs. Product-of-Experts (`blend_scorers`) when combining Model 1 (`[0.80, 0.20]`) and Model 2 (`[0.20, 0.80]`) with weights `(0.75, 0.25)`. Why does Product of Experts assign a slightly *higher* probability to option `"a"` than linear averaging (`0.65`)?

<details>
<summary>Answer & Explanation</summary>

- Linear average: `0.75 * 0.80 + 0.25 * 0.20 = 0.65`.
- Product of Experts: $\tilde{p}_a = 0.80^{0.75} \cdot 0.20^{0.25} \approx 0.5657$, $\tilde{p}_b = 0.20^{0.75} \cdot 0.80^{0.25} \approx 0.2828$. Normalizing gives $p_a = \frac{0.5657}{0.5657 + 0.2828} = \mathbf{0.6667}$ (exact 2:1 odds, since odds multiply as $4^{0.75} \cdot (1/4)^{0.25} = 4^{0.5} = 2$!). Product of Experts pools **log-odds** linearly, preserving calibrated Bayesian updating!

</details>

---

## 5. Hands-On Exercise

Open [`learn/exercises/lesson_06.ex`](../exercises/lesson_06.ex) and implement the exact search & ensembling mechanics of Rung 6:

1. `select_puct_child/3` — Given a node `%{actor: actor, visits: total_n, children: %{key => %{n, w, vl, p}}}`, `viewer_id`, and `c_puct`, select the `{key, child}` maximizing Minimax PUCT (`val_term + c_puct * p * sqrt(max(total_n, 1.0)) / (1.0 + n + vl)`, flipping `1.0 - q` when `actor != viewer_id`).
2. `apply_virtual_loss/4` & `backprop/5` — Apply temporary virtual loss down a `{node_id, key}` edge and cleanly undo virtual loss while adding `(weight, weight * value)` across the entire simulation path during backpropagation.
3. `world_belief_weight/3` — Implement `MctsBot`'s legal open-mana belief weighting (`1.25` if opponent holds open mana AND the determinized world's opponent hand contains an `:instant` or `:flash` card, `0.85` if open mana without instant/flash, `1.0` otherwise).
4. `blend_choice_probs/1` — Implement `EntityBot.blend_scorers/1`'s weighted Product-of-Experts log-probability pooling over `[{probs_map, weight}, ...]`, normalizing weights and returning a calibrated probability map summing to `1.0`.

Run the automated verifier:

```sh
mix preme_ml.learn --lesson 6
```

When all tests pass, continue to **[Lesson 07 — Rung 7: Structural Grounding & Zero-Shot OOD](07_structural_grounding.md)**.

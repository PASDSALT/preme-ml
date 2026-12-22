# Lesson 08 — Zero-Imitation Pure RL (`PureRl`)

*Throwing away every teacher replay and every heuristic rule: learning Magic: The Gathering completely from scratch using only binary win/loss `z ∈ {0, 1}`.*

> **Note:** `lib/preme_ml/pure_rl.ex` and `test/pure_rl_test.exs` were removed because the lookahead failed silently; the full source remains in git at commit `b2c6209` (`git show b2c6209:lib/preme_ml/pure_rl.ex`). Past benchmark results cited in this lesson are **historical and unreliable**. The self-contained exercise for this lesson still runs via `mix preme_ml.learn --lesson 8`.

**Code in git (`b2c6209`):**
- `lib/preme_ml/pure_rl.ex` *(removed; in git at `b2c6209`)* — Tabula rasa initialization, Gumbel exploration, Counterfactual AWR, 60/40 historical league self-play, and tactical-only pure-neural lookahead
- `test/pure_rl_test.exs` *(removed; in git at `b2c6209`)* — End-to-end offline tabula rasa self-play + Gen 1 training test

**Exercise:** [`learn/exercises/lesson_08.ex`](../exercises/lesson_08.ex) (`mix preme_ml.learn --lesson 8`)

---

## 1. What Makes Reinforcement Learning Fundamentally Harder Than Supervised Learning?

In Rungs 1–7, every decision came with an explicit teacher label: *"On Turn 3, `Jev v18` put `0.78` on `Cast Lightning Bolt` and `0.22` on `Pass`."* That is **Supervised Learning**.

Now throw away **everything**:
- **Zero** `Jev` replays
- **Zero** `Gemini` replays
- **Zero** `Heuristic` demonstrations
- **Zero** `Heuristic` rollouts inside search!

Start with **random neural network weights** (`PureRl.init_random_bundle/1`). Play games against yourself on `Preme.Engine`. At the end of a 12-turn, 60-decision game, the engine gives you **one single bit**: `z = 1.0` (you won) or `z = 0.0` (you lost).

That is **Tabula Rasa Reinforcement Learning** — and it confronts three notoriously brutal challenges:

1. **Exploration:** A random bot plays terrible Magic (`14.3%` vs. `Heuristic`). Once it starts learning, if it always plays greedily (`argmax`), it stops discovering better lines!
2. **Credit Assignment:** You made 60 decisions in a game you won. Maybe 55 were good, 3 were irrelevant, and 2 were awful blunders you won *in spite of*. Which moves deserve the credit?
3. **Non-Stationarity (Moving Target):** In supervised learning, the dataset is fixed. In self-play RL, **your own policy generates the dataset** — so if your policy gets weird, your data gets weird, which makes your next policy even weirder (feedback collapse!).

Let's see how `PremeMl.PureRl` solves all three in pure Elixir!

```mermaid
flowchart LR
    GEN["Gen g Weights\n(starts random at Gen 0!)"] --> SP["60/40 League Self-Play\non Preme.Engine + Gumbel Noise"]
    SP -->|"ETS Trajectories\n+ exact z in {0, 1}"| VAL["1. Train Value V_g(s)\n(Strict game-ID split)"]
    VAL --> ADV["2. Compute Advantage\nA = z - V_g(s)"]
    ADV --> AWR["3. Counterfactual AWR\n(+ Optional Tactical Search Blend)"]
    AWR --> POL["4. Train Policy pi_g & Noul\n-> Gen g+1 Weights"]
    POL -->|"Next generation"| GEN
    POL -.->|"Archive past checkpoint"| LEAGUE["Historical League Pool\n(40% of self-play games)"]
    LEAGUE -.-> SP
```

---

## 2. Exploration via the Gumbel-Max Trick (`add_gumbel_noise/2`)

During self-play, how do we sample diverse moves while still favoring higher-probability actions?

Look at `add_gumbel_noise/2` in `lib/preme_ml/pure_rl.ex` *(git `b2c6209`)*:

```elixir
defp add_gumbel_noise(prob_map, temp) do
  logits =
    Map.new(prob_map, fn {k, p} ->
      u = max(:rand.uniform(), 1.0e-7) |> min(1.0 - 1.0e-7)
      g = -:math.log(-:math.log(u))
      {k, :math.log(max(p, 1.0e-5)) + temp * g}
    end)

  softmax_map(logits)
end
```

That formula $g = -\ln(-\ln(u))$ for $u \sim \text{Uniform}(0, 1)$ is the **Gumbel distribution**!
Why is it magic? By the **Gumbel-Max Theorem**:
- When `temp = 1.0`, taking $\arg\max_k (\ln p_k + g_k)$ samples action $k$ with **exact probability $p_k$**!
- When `temp < 1.0` (e.g., `0.45`), it smoothly interpolates between greedy `argmax` (`temp = 0`) and exact categorical sampling (`temp = 1`), injecting controlled exploration in early turns (`turn <= explore_max_turn`) while playing sharply late game!

---

## 3. Credit Assignment: Value Baselines & Counterfactual AWR

Suppose you just finished 350 self-play games. How do you turn `(state, legal_options, chosen_idx, z)` into Policy updates?

### Step 1: Train the Value Network First (`V_g(s)`)
Every turn $t \ge 1$ state $s$ has an exact, unbiased outcome label $z \in \{0, 1\}$! So we train `V_g(s)` via Binary Cross-Entropy (with mild label smoothing `0.03 -> [0.03, 0.97]` and strict game-ID `phash2` train/val split!).

### Step 2: Compute Empirical Advantage ($A = z - V(s)$)
Now score every state with `V_g(s)`. Since $V(s) = \mathbb{E}[z \mid s]$ is our **expected** win rate from board $s$, **Advantage** is literally **Actual Outcome minus Expected Outcome**:

$$A(s, a) = z - V(s) = \text{actual} - \mathbb{E}[\text{outcome} \mid s] \in [-1, +1]$$

Look at the intuition:
- Suppose `V(s) = 0.20` (you were way behind!) and after taking move $a$, you **came back and won** (`z = 1.0`). Then $A = +0.80$ — **huge positive surprise!** Reinforce move $a$ strongly!
- Suppose `V(s) = 0.95` (you were already crushing!) and you won (`z = 1.0`). Then $A = +0.05$ — mild reinforcement; almost any move would have won.
- Suppose `V(s) = 0.80` (you were ahead!) and after move $a$, you **threw the game and lost** (`z = 0.0`). Then $A = -0.80$ — **huge negative surprise!** Move $a$ was probably a throw!

### Step 3: Why Classic REINFORCE Explodes — and How Counterfactual AWR Fixes It

In textbook Policy Gradients (**REINFORCE**), you weight the log-probability gradient directly by $A$:
$$\nabla \mathcal{L}_{\text{REINFORCE}} = - A \cdot \nabla \log \pi(a \mid s)$$
When $A < 0$, maximizing $-\log \pi(a \mid s)$ is **unbounded below** — pushing $\pi(a \mid s) \to 0$ drives the gradient toward $\infty$ and blows up neural networks on noisy Magic games!

Standard **Advantage-Weighted Regression (AWR)** uses positive exponential weights $w = \exp(\beta A)$ on the chosen move — which is super stable, **but** when $A < 0$, standard AWR still puts a small *positive* weight on the losing action!

Look at `attach_awr_targets/4` in `lib/preme_ml/pure_rl.ex` *(git `b2c6209`)* — **Counterfactual AWR**:

```elixir
# Positive advantage (A >= 0): reinforce taken move with exp(beta * A) clamped to [0.75, 4.0]
one_hot = for i <- 0..(k - 1), do: if(i == chosen_idx, do: 0.94 + 0.06 / k, else: 0.06 / k)

# Negative advantage (A < 0): shift mass AWAY from losing move onto other legal moves!
other_p = 0.94 / (k - 1) + 0.06 / k
anti_chosen = for i <- 0..(k - 1), do: if(i == chosen_idx, do: 0.06 / k, else: other_p)

{awr_probs, awr_w} =
  if adv >= 0.0 do
    {one_hot, :math.exp(beta * adv) |> max(0.75) |> min(4.0)}
  else
    {anti_chosen, (0.45 * abs(adv)) |> max(0.08) |> min(0.65)}
  end
```

LOOK HOW CLEVER THAT IS:
- When you **win** ($A \ge 0$), the target is a smoothed one-hot on your chosen move with weight $\exp(\beta A) \in [0.75, 4.0]$.
- When you **lose** ($A < 0$), instead of multiplying cross-entropy by a negative sign (unstable!), the target is a **valid probability distribution** (`anti_chosen`) that puts almost zero mass (`0.06/k`) on the losing move and spreads the rest across the other legal moves, with bounded weight `0.45 * |A| ∈ [0.08, 0.65]`!
- Every single loss term stays **strictly convex and bounded** — you push probability *off* losing actions with zero REINFORCE gradient explosion!

```text
Counterfactual AWR Target Distribution (k = 4 legal moves, bot played Move 1):

  Case A: Positive Surprise (V=0.20, WON z=1.0 -> A = +0.80, weight = 4.00)
    Move 0: ▏                    0.015
    Move 1: ███████████████████  0.955   <-- Strongly reinforce winning move!
    Move 2: ▏                    0.015
    Move 3: ▏                    0.015

  Case B: Negative Surprise (V=0.75, LOST z=0.0 -> A = -0.75, weight = 0.34)
    Move 0: ██████▌              0.328   <-- Shift mass AWAY from Move 1 onto
    Move 1: ▏                    0.015       alternatives (bounded convex CE!)
    Move 2: ██████▌              0.328
    Move 3: ██████▌              0.328
```

---

## 4. Self-Play Leagues & Tactical-Only Pure-Neural Search

Two more crucial ingredients turned `PureRl` from a neat toy into a bot that **beat supervised `Scholar-v2` (`54.5%`)**:

### Ingredient 1: 60/40 Historical Self-Play League
If Gen $g$ only plays against Gen $g$, self-play can drift into bizarre rock-paper-scissors loops (forgetting how to beat simple aggro because its twin stopped playing aggro!).

`PureRl.generate_self_play/4` runs a **league**:
- **60%** of games: current Gen $g$ vs. current Gen $g$ (pushes the frontier)
- **40%** of games (`rem(p_idx + m_idx, 5) in [3, 4]`): current Gen $g$ vs. a historical checkpoint from `league_rts` (anchors fundamentals and prevents catastrophic forgetting!)

### Ingredient 2: Tactical-Only Pure-Neural Lookahead (and the `2.3%` Collapse Story!)

In Gen 7, `PureRl` turned on **pure-neural lookahead** (`run_pure_neural_lookahead/4`) — using *only* the bot's own `V_g` and `pi_g` to settle combat/stack (ZERO `Heuristic`!).

**The hilarious failure along the way:**
> An earlier prototype ran 1-ply `V(s')` search on **empty-stack main-phase `:priority`**. Win rate immediately collapsed to **`2.3%`**!
>
> **Why?** Because in early generations, `V(s)` learned *"more cards in hand + more untapped lands = higher win rate."* So when evaluating `"Cast 2-drop creature"` vs. `"Pass priority"` in Main Phase 1, casting the spell immediately reduced hand size by 1 and tapped 2 lands — making `V(after_cast) < V(after_pass)`! The bot concluded the optimal strategy in Magic was to **never cast a spell and pass until dead**!

```text
Why Empty-Stack Main-Phase 1-Ply Search Collapsed to 2.3% ("Pass Forever"):

  Main Phase 1 (Empty Stack):
    ├── Cast 2/2 Creature ──▶ hand: 5->4, untapped lands: 2->0, creature summoning-sick ──▶ V = 0.46 ❌
    └── Pass Priority     ──▶ hand: 5,    untapped lands: 2    (looks "rich"!)         ──▶ V = 0.51 ✅ (TRAP!)

  Fix: tactical_only_search? blocks empty-stack Main Phase; searches ONLY combat, targets, and stack!
```

Restricting pure-neural search strictly to **tactical decisions** (`:attackers`, `:blockers`, `:targets`, and `:priority` ONLY when stack is non-empty or `phase == :combat`) completely eliminated the "pass forever" artifact and triggered the **Gen 7 breakout**:

```text
Zero-Imitation Pure RL Learning Curve (Win % vs. Heuristic, 0 Imitation Data, $0):

  50% ┤                                         ● G7 (47.7% — Tactical Pure-Search!)
  45% ┤                     ● G4 (43.2%)       ╱ ╲
  40% ┤         ● G2 (38.6%)│        ╭────────╯   ╲             ● G10 (39.5%)
  35% ┤        ╱ ╲         ╱│       ● G6 (36.4%)   ● G8 (34.9%)╱
  30% ┤       ╱   ● G3    ╱ │      ╱                ╲         ╱
  25% ┤      ╱    (28.6%)╱  ● G5  ╱                  ● G9 (33.3%)
  20% ┤  ● G1               (27.3%)                    (rolling buffer forgets G1-G6!)
  15% ┤ ● G0 (14.3% random)
      └───────────────────────────────────────────────────────────────────
        G0   G1   G2   G3   G4   G5   G6        G7   G8   G9   G10   Generation
        ├────── Pure League Counterfactual AWR ─────┤ ├── +Tac Search ───┤
```

| Gen | Cum. Games | Mode | Held-Out `V_sp` LL | vs. `Heuristic` (44g) |
|---:|---:|---|---:|---:|
| 0 | 0 | Random Tabula Rasa | — | `14.3%` (`6–36–2`) |
| 1 | 352 | Pure League AWR | `0.5790` | `18.2%` (`8–36–0`) |
| 2 | 703 | Pure League AWR | `0.5332` | `38.6%` (`17–27–0`) |
| 4 | 1,407 | Pure League AWR | `0.5877` | `43.2%` (`19–25–0`) |
| **7** | **2,331** | **League + Tactical Pure-Search** | **`0.4871`** | **`47.7%` (`21–23–0`)** |
| 8–10 | 2,990 | League + Tactical Pure-Search | `0.50 -> 0.60` | `34.9% -> 39.5%` |

### Final Showdowns for Peak Zero-Imitation `PureRL-G7-SP` (`<1 ms`, 0 Imitation Data)
- **Beat supervised `Scholar-v2` (44k Jev/Gemini data): `54.5%` (`24–20–0`, `5–3` sweeps)!**
- **vs. `Heuristic` (88g replication): `46.0%` (`40–47–1`)** — and **`53.5%` (`38–33–1`)** on the 9 non-graveyard-spell matchups (`6–2` Goblins/Elves, `6–2` Unseen Cats, `13–11` on never-seen OOD `Golgari vs Simic`)!
- **vs. Cloud `Jev v18`: `31.8%` (`14–30–0`)** — within `1.1 pp` of frontier cloud `Gemini Decision 2` (`32.9%` vs. `Jev v4`)!

### And Why Did Gen 8–10 Oscillate (`47.7% -> 34.9% -> 39.5%`)?
Look at the table: as `Pi` sharpened (`KL 0.664 -> 0.564`), the **4-generation rolling replay buffer** evicted the broad, messy board states from Gen 1–6! Without diverse anchor states, `V_sp` over-specialized to a narrow self-play mutual meta (`V_sp` LL drifted from `0.4871` up to `0.6017`) — a textbook demonstration of why large-scale AlphaStar/AlphaZero leagues keep **Prioritized Fictitious Self-Play (PFSP)** and broad anchor buffers!

---

## 5. Concept Check

**Q1.** Suppose you have `k = 4` legal options, you took `chosen_idx = 1`, `V(s) = 0.75`, and you **lost** (`z = 0.0`). Compute the empirical advantage `adv`, and explain what target probability distribution and weight Counterfactual AWR assigns to this decision (with `beta = 2.2`).

<details>
<summary>Answer & Explanation</summary>

- `adv = z - V(s) = 0.0 - 0.75 = -0.75` (negative advantage: you threw a winning position!).
- Since `adv < 0`, Counterfactual AWR uses `anti_chosen`:
  - `chosen_idx = 1` gets `0.06 / 4 = 0.015`.
  - The other `3` legal options each get `0.94 / 3 + 0.06 / 4 = 0.31333 + 0.015 = 0.32833`.
  - Sum = `0.015 + 3 * 0.32833 = 1.0`.
- Weight = `clamp(0.45 * 0.75, 0.08, 0.65) = 0.3375`.
Notice how the network gets a smooth, bounded, valid-distribution gradient pushing probability *away* from the move that threw the game!

</details>

**Q2.** Explain why enabling 1-ply `V(s')` search during empty-stack Main Phase 1 caused early Pure RL to collapse to `2.3%` ("pass forever").

<details>
<summary>Answer & Explanation</summary>

Before `V(s)` has learned nuanced tempo/board-development trade-offs (or when a creature has summoning sickness and hasn't dealt damage yet), casting a spell immediately drops `my_hand_count` by 1 and reduces `my_untapped_lands`. A shallow 1-ply lookahead compares `V(post-cast)` against `V(pass)` before the cast permanent pays off on future turns — making `Pass` look falsely superior every turn! Scoping pure-neural search strictly to `:attackers`, `:blockers`, `:targets`, and combat/non-empty-stack `:priority` ensures search only runs where actions have immediate, resolvable tactical consequences.

</details>

**Q3.** Why does `PureRl.generate_self_play/4` record trajectories in an in-memory `:ets` table (`[:bag, :public]`) instead of writing `.json.gz` replay files to disk?

<details>
<summary>Answer & Explanation</summary>

Pure RL generates **thousands** of fast self-play games (`2,990` games across 10 generations at up to ~367 games/min!). Serializing/compressing thousands of full JSON replays to disk and re-parsing them would bottleneck on disk I/O and JSON encoding. An in-memory public `:bag` ETS table lets 10 concurrent BEAM workers stream `{game_id, step}` tuples directly into memory with near-zero lock contention and immediate cleanup via `:ets.delete(ets)`.

</details>

**Q4.** Look at `PureRl`'s `noul` target mapping:
`{yes?, won?} = {true, true} -> 0.85`, `{false, false} -> 0.70`, `{true, false} -> 0.30`, `{false, true} -> 0.15`.
Why does `{false, false}` ("I said NO, and I lost") map to `0.70` ("probably should have said YES"), while `{true, true}` ("I said YES, and I won") maps to `0.85` (not `1.0`)?

<details>
<summary>Answer & Explanation</summary>

1. If you declined (`false`) and lost (`false`), the counterfactual signal suggests saying `yes` might have been better — hence `> 0.5` (`0.70`), though slightly softer than direct positive confirmation (`0.85`).
2. Using `0.85 / 0.15` instead of hard `1.0 / 0.0` is built-in **label smoothing** — acknowledging that a single mulligan or `may` trigger only partially caused the game's outcome 10 turns later, preventing overconfident `noul` logits!

</details>

---

## 6. Hands-On Exercise

Open [`learn/exercises/lesson_08.ex`](../exercises/lesson_08.ex) and implement the core Zero-Imitation RL mechanics of `PureRl`:

1. `gumbel_sample_probs/3` — Implement the Gumbel-Max exploration perturbation (`log(max(p, 1e-5)) + temp * (-log(-log(u)))` followed by softmax) taking a deterministic list of uniform draws `us` so tests can verify exact mathematical properties (at `temp == 0.0` returns original probs; at `temp > 0` perturbs cleanly and sums to `1.0`).
2. `counterfactual_awr_target/5` — Given `k`, `chosen_idx`, `y` (`0.0` or `1.0`), `v_hat`, and `beta`, compute `{target_probs, weight}` using `PureRl`'s exact Counterfactual AWR equations (positive advantage -> smoothed one-hot with clamped `exp(beta * adv)`; negative advantage -> `anti_chosen` with clamped `0.45 * abs(adv)`).
3. `blend_search_and_awr/4` — When `searched? == true` and `use_search_targets? == true`, blend `0.70 * search_probs + 0.30 * awr_probs` with weight `clamp(exp(1.2 * adv), 0.45, 2.5)`; otherwise return `{awr_probs, awr_w}`.
4. `select_league_opponent/5` & `tactical_only_search?/2` — Implement `PureRl`'s 60/40 historical league opponent selector (`rem(p_idx + m_idx, 5) in [3, 4]`) and its strict tactical-only search gate (never allowing empty-stack main-phase `:priority`!).

Run the automated verifier:

```sh
mix preme_ml.learn --lesson 8
```

When all tests pass, continue to our final lesson: **[Lesson 09 — Evaluation Rigor, `DeckLab` & Production BEAM/GPU ML Engineering](09_evaluation_and_engineering.md)**.

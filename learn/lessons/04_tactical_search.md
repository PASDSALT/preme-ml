# Lesson 04 — Rung 4: Tactical Search Meets Learning (`IsmctsBot`)

*Combining fast neural intuition ("System 1") with exact rules-engine lookahead ("System 2"), determinization, quiescence, and combat minimax.*

> **Note:** `lib/preme_ml/ismcts_bot.ex` was removed because its lookahead failed silently; the full source remains in git at commit `b2c6209` (`git show b2c6209:lib/preme_ml/ismcts_bot.ex`). Past benchmark results cited in this lesson are **historical and unreliable**. The self-contained exercise for this lesson still runs via `mix preme_ml.learn --lesson 4`.

**Code in git (`b2c6209`):**
- `lib/preme_ml/ismcts_bot.ex` *(removed; in git at `b2c6209`)* — Hidden-information-safe determinized lookahead, tactical stopping rules, static-padded batched value evaluation, logit fusion, and (Rung 7 upgrade) opponent combat minimax

**Exercise:** [`learn/exercises/lesson_04.ex`](../exercises/lesson_04.ex) (`mix preme_ml.learn --lesson 4`)

---

## 1. System 1 vs. System 2 in Game AI

Up through Rung 3, our bots only used **Policy** ($\pi(a \mid s)$) to play live games. Where was our **Value** network ($V(s)$)? Sitting unused on disk!

Think about how humans play chess or Magic:
- **System 1 (Policy $\pi$):** Instant pattern recognition (*"these 3 moves look plausible, these 8 moves look crazy"*). Fast (`~1 ms`), great at strategic instincts, terrible at exact multi-step calculation.
- **System 2 (Search + Value $V$):** *"Wait — if I attack with everything, what happens after blocks, combat damage, lifelink, and death triggers settle? Who is actually winning the resulting board?"*

Because `Preme.Engine` is a pure functional Elixir rules engine (`Engine.handle_action(gs, pid, action) -> {:ok, next_gs, events}`), our bot can **clone the game state in microseconds and play out candidate moves forward**, then ask the neural Value network $V(s')$ how good each resulting board is!

```mermaid
flowchart TD
    S["Contested Tactical Decision"] --> PI["System 1: Policy Prior pi(a|s)\nSelect Top-B Candidates (+ Pass)"]
    PI --> DET["Sample M Determinized Worlds\n(Reshuffle hidden zones only)"]
    DET --> SIM["Rollout Each (Candidate, World)\non Pure Preme.Engine Until Settled"]
    SIM -->|"Game Ended"| TERM["Exact Terminal Score\nWin = 1.0 · Loss = 0.0"]
    SIM -->|"Settled Board"| BATCH["Single Static-Padded {16, ...}\nBatched EXLA Call to V(s')"]
    TERM --> AVG["Average Q(s, a) Across M Worlds"]
    BATCH --> AVG
    AVG --> FUSE["Logit Fusion\nw_p * log(pi) + w_v * logit(Q) +/- 6.0"]
    PI --> FUSE
    FUSE --> OUT["Calibrated Final Probabilities"]
```

---

## 2. Imperfect Information & Determinization

In Chess or Go, both players see the entire board (**perfect information**). You can simulate forward directly from the true state.

In Magic, the opponent's hand and both players' libraries are **hidden** (**imperfect information**). You are **NOT allowed** to peek at the real `GameState` to simulate!

How do you simulate forward legally? **Determinization!**

At a contested decision, `preme-agents` provides a legal `req.determinize_fn.(seed)`:
1. It keeps **all public zones** (battlefield, stack, graveyards, exile, life totals) and the **viewer's own hand** untouched.
2. It merges the opponent's unseen hand + opponent's library, shuffles them with `seed`, and re-deals the opponent a plausible random hand of the exact same size (and shuffles the viewer's own library).
3. `IsmctsBot` samples **`M` independent determinized worlds** (`num_worlds`: 3 → 6 → 12 → 16 across rungs), simulates every candidate move $a$ in every world $w$, and averages the resulting Value scores:

```text
True Game State (Partially Hidden)
  ┌──────────────────────────┐    ┌─────────────────────────────────────┐
  │ LOCKED (Observed):       │    │ HIDDEN (Merged & Reshuffled per w): │
  │ • Battlefield & Stack    │    │ • Opponent Hand (size = 3)          │
  │ • Graveyards & Life      │    │ • Opponent Library                  │
  │ • Viewer's Own Hand      │    │ • Viewer's Library                  │
  └──────────────────────────┘    └─────────────────────────────────────┘
                │                                    │
                ▼                                    ▼
      World 1 (seed + 1*7919): Opp dealt [Mana Leak, Island, Plains]
      World 2 (seed + 2*7919): Opp dealt [Wrath of God, Island, Decree]
      ...
      World M (seed + M*7919): Opp dealt [Exalted Angel, Plains, Thirst]
```

$$Q(s, a) = \frac{1}{M} \sum_{w=1}^M V\big(\text{rollout}(w, a)\big)$$

> **Math intuition — Conditional Probability $P(A \mid B)$ & Expected Value $\mathbb{E}[X]$:**
> Read the vertical bar `|` as *"given that we know..."*: $V(s) = P(\text{win} \mid s)$ is your win chance **given board $s$**, and $\pi(a \mid s)$ is the move probability **given board $s$**. **Expected Value** $\mathbb{E}[X] = \sum_x P(x)\cdot x$ is simply a probability-weighted average — so averaging $V(\text{rollout}(w, a))$ over $M$ sampled worlds estimates $\mathbb{E}_w[V(\text{rollout}(w, a))]$, your *expected* win rate across all plausible opponent hands!

> **Subtle engineering gotcha in `IsmctsBot`:** Look at `normalize_determinized_zones/1`! When shuffling cards between `{:hand, opp_id}` and `{:library, opp_id}`, each `%Preme.Object{}` also stores a `:zone` field that must match the `zones` map. Defensive normalization keeps engine invariants intact during lookahead so rollouts never error out.

---

## 3. Quiescence: Why Evaluating Mid-Action States Is Catastrophic

One of the single most important lessons in game-AI search (discovered in 1960s chess engines and rediscovered brutally in `preme-ml`!):

Suppose you cast `Lightning Bolt` at your opponent's `3/3` creature, and you immediately call `V(s')` **while Lightning Bolt is still on the stack** (before it resolves!).
What does `V(s')` see?
- Your hand dropped by 1 card!
- Your Mountain is now tapped!
- Opponent's `3/3` is **still alive** on the battlefield!

So `V(s')` says: *"Casting Lightning Bolt made your position WORSE than Passing Priority!"*

The exact same trap happens during combat: if you evaluate right after declaring attackers — **before combat damage and triggers resolve** — attacking just looks like "all your creatures got tapped and opponent's life didn't change!"

### The Fix: Tactical Stopping Rules (Quiescence)

```text
Casting Lightning Bolt targeting Opponent's 3/3 Creature:

  t=0 (Before Cast)       t=1 (MID-STACK — UNSETTLED!)         t=2 (POST-STACK — QUIESCENT!)
  • Hand: 3 cards         • Hand: 2 cards  (-1!)               • Hand: 2 cards
  • Untapped lands: 2     • Untapped lands: 1 (-1!)            • Untapped lands: 1
  • Opp 3/3: ALIVE        • Opp 3/3: STILL ALIVE!              • Opp 3/3: DEAD (in graveyard!)
  • Stack: []             • Stack: [Lightning Bolt]            • Stack: []
                                   │                                    │
                                   ▼                                    ▼
                          ❌ Naive V(s) = 0.42                 ✅ Quiescent V(s) = 0.64
                          ("Casting Bolt looks BAD!")          ("Killing the 3/3 is GREAT!")
```

Look at `IsmctsBot`'s `:tactical` mode and stopping rules:
- **When to search:** Only on tactical decisions (`:attackers`, `:blockers`, `:targets`, non-empty stack `:priority`, combat `:priority`, and optional low-life lethal checks `low_life_main?: true`). Never distort quiet empty-stack main-phase sequencing with greedy 1-ply rollouts!
- **When to stop simulating (`stop_rule`):**
  - On `:attackers` / `:blockers` -> `:post_combat` (keep stepping until `stack` is empty, no `pending_prompt`, and `phase != :combat` or turn advanced!).
  - On `:targets` or non-empty stack -> `:stack_clear` (keep stepping until the entire stack finishes resolving!).
  - And during tactical resolution, **the viewer passes priority** so `Heuristic` never "rescues" a candidate move where the bot skipped casting a spell!

Only once the dust has settled — spells resolved, creatures dead, damage dealt, lifelink gained — do we ask `V(s')` to evaluate the board.

---

## 4. Static-Padded Batched Evaluation & Logit Fusion

Suppose we evaluate `B = 4` candidate actions across `M = 6` worlds = `24` leaf states.

Calling EXLA 24 separate times with batch size `1` wastes huge dispatch overhead. Instead, `IsmctsBot` collects **all** non-terminal leaves across all `(candidate, world)` pairs first:
- Any terminal leaf (`status: :finished`) gets an **exact** score (`1.0` for win, `0.0` for loss, `0.5` for draw) — no neural estimate needed!
- All non-terminal leaves are sent in **one single batched call** to `value_fn`, padded in chunks of `16` so EXLA compiles **one** static `{16, ...}` kernel!

### Combining Policy Prior $\pi(a|s)$ with Search Value $Q(s, a)$

Now each candidate action $k$ has:
- Prior probability $p_k = \pi(a_k \mid s)$ from our neural Policy network
- Search win-rate $q_k = Q(s, a_k) \in [0, 1]$ from simulated rollouts

How do we fuse them? In **logit space**, with an explicit forced-win / forced-loss override!

```elixir
# From PremeMl.IsmctsBot.enhance_with_lookahead/4
q = Map.get(q_by_key, k, min_q)
q_clamped = q |> max(0.01) |> min(0.99)
v_logit = :math.log(q_clamped / (1.0 - q_clamped))

terminal_bonus =
  cond do
    Map.has_key?(q_by_key, k) and q >= 0.99 -> 6.0
    Map.has_key?(q_by_key, k) and q <= 0.01 -> -6.0
    true -> 0.0
  end

p_logit = :math.log(max(p, 1.0e-4))
combined_logit = cfg.prior_weight * p_logit + cfg.value_weight * v_logit + terminal_bonus
```

Notice **three subtle, brilliant safeguards** in those 15 lines:
1. **Unsearched tail options inherit `min_q`:** Because we only simulate the top-$B$ candidates (say 4 out of 10), what value $q$ should the 6 unsimulated options get? If you gave them `0.50` while you're losing (`q = 0.20`), search would accidentally *promote* an unsearched terrible move above every searched move! Giving unsearched tail options `min_q` guarantees search **never promotes an unsearched option**.
2. **Clamping `q` to `[0.01, 0.99]`:** Prevents $\text{logit}(1.0) = +\infty$ or $\text{logit}(0.0) = -\infty$.
3. **Exact `±6.0` terminal bonus:** If a candidate wins on the spot in *every* simulated world (`q >= 0.99`), `+6.0` in logit space multiplies its odds by $e^6 \approx 403\times$, overriding any timid policy prior so the bot **always takes forced lethal** (and `-6.0` avoids forced suicide)!

---

## 5. Rung 7 Search Upgrade: Combat Minimax (`combat_minimax?: true`)

In Rung 4's original `IsmctsBot`, when simulating an attack plan $a$ in world $w$, the opponent's blocks were chosen by `Heuristic.answer_prompt`.

**What's the flaw?** Suppose `Heuristic` chooses a clumsy block that lets your 4/4 live, whereas a clever opponent (`Jev v18`) sees a double-block that cleanly kills your 4/4! Standard rollouts become **optimistic** and walk straight into traps.

The **Combat Minimax** upgrade (`combat_minimax?: true` in the Rung 7 `IsmctsBot` upgrade) fixes this cleanly:

```mermaid
flowchart TD
    ATK["Candidate Attack Plan a"] --> W1["World w = 1"]
    ATK --> W2["World w = 2"]
    W1 --> B1["Opp Block b1 (Heuristic)\nV = 0.68"]
    W1 --> B2["Opp Block b2 (Double-Block!)\nV = 0.31"]
    W1 --> B3["Opp Block b3 (No Blocks)\nV = 0.82"]
    W2 --> B4["Opp Block b1\nV = 0.70"]
    W2 --> B5["Opp Block b2\nV = 0.50"]
    B1 --> MIN1["min_b = 0.31"]
    B2 --> MIN1
    B3 --> MIN1
    B4 --> MIN2["min_b = 0.50"]
    B5 --> MIN2
    MIN1 --> AVG["Average across worlds\nQ_minimax(s, a) = 0.405"]
    MIN2 --> AVG
```

For each `(candidate a, world w)`, instead of taking a single opponent response, `simulate_minimax_blockers` expands up to `minimax_blocks` distinct legal opponent blocker plans (via `CoordinatedDecision.plan_blockers/3` + `Heuristic` + `%{}`), settles each, batch-evaluates all leaves together, and computes the **worst-case (minimax) value** across opponent blocks before averaging across worlds:

$$Q_{\text{minimax}}(s, a) = \frac{1}{M} \sum_{w=1}^M \min_{b \in \mathcal{B}(w, a)} V\big(\text{settle}(w, a, b)\big)$$

Look how cleanly that maps to Elixir pipes:
```elixir
# Minimax across opponent blocker branches within each (k, w), then average across worlds w!
q_by_key =
  (term_vals ++ non_term_vals)
  |> Enum.group_by(fn {k, w, _v} -> {k, w} end, &elem(&1, 2))
  |> Enum.map(fn {{k, _w}, vs} -> {k, Enum.min(vs)} end)
  |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
  |> Map.new(fn {k, w_vals} -> {k, Enum.sum(w_vals) / length(w_vals)} end)
```

> **Real-world ML science lesson (measure every "clever" upgrade!):**
> In a rigorous **248-game `$0` ablation** on `preme-ml`, both 4-plan `combat_minimax?` (`44–44` Classics, `36–36` OOD) and neural `Axon-v3` opponent rollouts (`44–44`) **tied** vanilla `Heuristic`-settled tactical ISMCTS! That negative result was hugely informative: it proved `Preme`'s `Heuristic` blocker settlement was *already* near-optimal inside short tactical rollouts, and that **model representation** (Rung 5 `EntityBot` & Rung 7 `EntityLinkBot`) was the real lever worth investing compute in.

---

## 6. How Much Did Rung 4 Jump — and Where Did It Hit Its Wall?

Tactical lookahead delivered massive, statistically significant gains on **both** Rung 2 and Rung 3:

| Head-to-Head Ablation | Games | Record | Win % | Sweeps | $p$-value |
|---|---:|---:|---:|---:|---:|
| `Axon-ISMCTS-v2` vs. `Axon-v2` (no search) | 87 | `53–33–1` | **`61.6%`** | **`11–1`** | `0.0063` |
| `Bumblebee-ISMCTS-v2` vs. `Bumblebee-Hybrid-v1` | 44 | `29–15–0` | **`65.9%`** | **`7–0`** | `0.0156` |
| `Bumblebee-ISMCTS-v3` vs. `Heuristic` | 86 | `58–28–0` | **`67.4%`** | **`16–1`** | — |
| `Bumblebee-ISMCTS-v3` vs. **Cloud `Jev v18`** | 224 | `97–126–1` | `43.5%` | `10–25` | — |

Now look at the **diagnostic breakdown** of those 224 games against `Jev v18`:
- On **10 standard matchups**: `Bumblebee-ISMCTS-v3` was ALREADY **`48.4%`** (`77–82–1`) — practically neck-and-neck with frontier cloud `Jev v18`!
- On **4 multi-card synergy matchups** (`2004 Affinity`, `Unseen Cats`, `Unseen Reanimator vs Tempo`, `Unseen Elves vs Reanimator`): it got crushed **`20–44` (`31.3%`)**!

```text
Rung 4 (Bumblebee-ISMCTS-v3) vs. Cloud Jev v18 — Where Did the Losses Come From?
  10 Standard Matchups (160g):  48.4%  ███████████████████▍  (nearly dead even!)
   4 Synergy Matchups  ( 64g):  31.3%  ████████████▌         <-- -17.1 pp synergy cliff!
                                       0%       25%       50%
```

**Why?!** Because `Features` pools the whole board into flat sums (`artifacts: 5`, `creatures: 3`, `my_gy_max_pow: 7`). It literally **cannot see individual cards or relationships between two specific objects** — like *Cranial Plating + Ornithopter*, *Arcbound Ravager + artifact lands*, or *Zombify in hand + Sire of Seven Deaths in the graveyard*!

That exact empirical diagnosis led directly to **Rung 5: Entity-Attention Transformers (`EntityBot`)**.

---

## 7. Concept Check

**Q1.** Why does `IsmctsBot` skip search when `max_p >= confidence_skip` (e.g., `0.90`), EXCEPT on `:attackers`, `:blockers`, or low-life positions (where it only skips at `0.98`)?

<details>
<summary>Answer & Explanation</summary>

Searching every trivial decision (like playing your only land on Turn 1 where `pi = 0.99`) wastes compute without changing the choice. However, in combat or when either player is at `<= 6` life, a single missed lethal or bad block ends the game immediately — even when the policy prior is `95%` confident in the wrong line! Lowering the skip bar on ordinary turns while raising it to `0.98` in life-or-death combat concentrates compute exactly where search adds the most Elo.

</details>

**Q2.** In `enhance_with_lookahead/4`, suppose you are losing badly and the 4 searched candidates have values `q = [0.22, 0.18, 0.15, 0.10]`. What goes wrong if you assign unsearched options `default_q = 0.50` instead of `min_q = 0.10`?

<details>
<summary>Answer & Explanation</summary>

`logit(0.50) = 0.0`, while `logit(0.22) = -1.27`. The unsearched 5th option (which the policy thought was terrible!) would receive a `+1.27 * value_weight` boost over the best searched option, potentially tricking the bot into playing an unverified blunder! Assigning `min_q` ensures unsearched options can never leapfrog searched candidates.

</details>

**Q3.** Why does Combat Minimax compute `min_b` *inside* each world `w` and then `mean_w` across worlds, rather than `mean_w` first and `min_b` second?

<details>
<summary>Answer & Explanation</summary>

First, the set of legal opponent blockers can differ slightly by world (e.g., if opponent flashed in a creature or tapped differently in world $w$), and second, in any real game the opponent chooses their best block *knowing their own cards in that actual world*! Taking $\min_b$ inside each world $w$ and then averaging over worlds $w$ models an intelligent opponent responding to our attack in each possible reality.

</details>

**Q4.** During `:tactical` mode rollouts on `:priority`, why does `choose_rollout_priority/5` force the *viewer* to `:pass_priority` while letting the *opponent* act?

<details>
<summary>Answer & Explanation</summary>

Suppose the bot is comparing Candidate A (`Cast Removal Spell`) vs. Candidate B (`Pass priority`). If `Heuristic` were allowed to play *for the viewer* during Candidate B's rollout, `Heuristic` might immediately cast the same removal spell one step later — making Candidate B look just as good as Candidate A, and tricking the bot into passing forever! Forcing the viewer to pass during tactical settlement isolates the exact incremental effect of the root candidate action.

</details>

---

## 8. Hands-On Exercise

Open [`learn/exercises/lesson_04.ex`](../exercises/lesson_04.ex) and implement the exact decision-fusion, quiescence, and minimax primitives of `IsmctsBot`:

1. `settled?/3` — Implement the exact quiescence stopping predicate for `:stack_clear`, `:post_combat`, and `:turn_advance` given a game-state map (`%{stack: ..., pending_prompt: ..., phase: ..., turn_number: ...}`), `start_turn`, and `stop_rule`.
2. `should_search?/3` — Implement the tactical search trigger predicate (checking `:tactical` vs `:full` mode, `:attackers`/`:blockers`/`:targets`, non-empty stack, combat phase, `low_life_main?`, `confidence_skip`, and the `0.98` combat/low-life override).
3. `fuse_prior_and_value/4` — Fuse `prior_probs` (`%{key => p}`) with search `q_by_key` (`%{key => q}`) in logit space (`prior_weight * log(p) + value_weight * logit(clamp(q)) + terminal_bonus`), assigning `min_q` to unsearched keys and returning normalized softmax probabilities.
4. `aggregate_minimax_worlds/1` — Given simulated leaf tuples `[{cand_key, world_idx, value}, ...]`, compute `min` across branches inside each `{cand_key, world_idx}`, then average across worlds for each `cand_key` (matching `IsmctsBot`'s combat minimax aggregator).

Run the automated verifier:

```sh
mix preme_ml.learn --lesson 4
```

When all tests pass, continue to **[Lesson 05 — Rung 5: Attention & Transformers](05_entity_attention.md)**.

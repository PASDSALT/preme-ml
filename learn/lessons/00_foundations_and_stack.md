# Lesson 00 — Foundations & the Elixir ML Stack

*Turning Magic: The Gathering into tensors, preventing leakage, and understanding `Nx` + `EXLA`.*

**Code in `preme-ml`:**
- [`lib/preme_ml/features.ex`](../../lib/preme_ml/features.ex) — universal board, option, and yes/no feature extraction
- [`lib/preme_ml/dataset.ex`](../../lib/preme_ml/dataset.ex) — parallel `.json.gz` replay extraction & deal-level splitting
- [`config/config.exs`](../../config/config.exs) — `Nx` backend and `EXLA` compiler configuration
- [`test/features_test.exs`](../../test/features_test.exs) — automated hidden-information invariant tests

**Exercise:** [`learn/exercises/lesson_00.ex`](../exercises/lesson_00.ex) (`mix preme_ml.learn --lesson 0`)
**Symbol cheat sheet:** Keep the [Math-to-Elixir Decoder Ring](../README.md#math-to-elixir-decoder-ring) open whenever a symbol looks unfamiliar.

---

## 1. What Machine Learning Actually Is (In Programmer Terms)

In traditional software engineering, you write a function `f(input) -> output` by hand. In `preme`, the built-in `Heuristic` bot is exactly that: hundreds of `cond` branches written by a programmer encoding rules like *"attack if our power is higher"* or *"remove the biggest creature."*

In **machine learning**, you instead write:

1. A **parameterized function family** `f(params, input) -> output` (a linear dot product, a neural network, or a Transformer), where `params` is a big map of floating-point numbers (called **weights**).
2. A **dataset** of `(input, target)` examples — in `preme-ml`, either recorded games from strong players (`Jev`, `Gemini`) or self-play games (`NativeNn.ExpertIteration`; the earlier `PureRl` prototype was retired in D2).
3. A **loss function** `loss(prediction, target) -> float` measuring how bad a prediction is.
4. An **optimizer** that searches for `params` minimizing `loss` over the training data.

That's it. Everything in ML — from a 3.7 KB linear model to GPT-scale Transformers — is a variation on those four ingredients.

```mermaid
flowchart LR
    subgraph Trad["Traditional Programming (Heuristic Bot)"]
        TI["Game State"] --> TR["Hand-Written Rules\n(cond / if-else)"] --> TO["Move"]
    end
    subgraph ML["Machine Learning (preme-ml)"]
        MI["Game State + Legal Options"] --> MF["f(params, input)"] --> MO["Prediction"]
        MO --> MLoss["Loss(pred, target)"]
        MT["Dataset Target\n(Winner / Teacher Probs)"] --> MLoss
        MLoss -->|"Optimizer nudges weights"| MF
    end
```

### The Three Decisions Every `preme-ml` Bot Must Learn

A game of Magic asks a player three fundamentally different kinds of questions. Rather than forcing one awkward interface onto all three, every rung of `preme-ml` learns **three specialized heads** (functions):

```mermaid
flowchart LR
    P["%Preme.Projection{}\n(Legal Viewer View)"] --> FE["PremeMl.Features"]
    FE -->|"state_vec {58}"| VH["Value Head V(s)\nOutput: P(win) in (0, 1)"]
    FE -->|"K option rows {K, 122}"| PH["Policy Head pi(a|s)\nOutput: K probs summing to 1"]
    FE -->|"noul_vec {66}"| NH["Binary (noul) Head\nOutput: P(yes / keep) in (0, 1)"]
```

| Head | Question | Input | Output | ML Task Type |
|---|---|---|---|---|
| **Value** $V(s)$ | *"Who is winning from this board?"* | Current board state $s$ | Single probability $p \in (0, 1)$ | Binary classification / probability estimation |
| **Policy** $\pi(a \mid s)$ | *"Which of these $K$ legal moves should I take?"* | Board state $s$ + $K$ legal options $a_1 \dots a_K$ | Probability distribution $\sum_{i=1}^K p_i = 1$ | Ranking / conditional distribution matching |
| **Binary (`noul`)** | *"Keep this opening hand? Pay optional cost? Trigger `may`?"* | Board state $s$ + question context | Single probability $p \in (0, 1)$ | Binary probability regression |

Look at how clean the separation is:
- **Supervised Learning (Imitation / Distillation):** Train Policy and `noul` to imitate the probability distributions of a stronger teacher (`Jev v18`), and train Value on the true game outcome (`1.0` if this seat won, `0.0` if it lost).
- **Reinforcement Learning (`NativeNn.ExpertIteration`; historical `PureRl` prototype in Lesson 08):** Throw away the teacher completely and learn from exact win/loss outcomes $z \in \{0, 1\}$ and search targets.

---

## 2. Feature Engineering: Turning a Game State Into Numbers

ML models cannot read an Elixir `%Preme.GameState{}` struct directly. They operate on **vectors** (1D arrays of floats) and **tensors** ($N$-dimensional arrays of floats). Translating rich domain state into numerical vectors is called **feature engineering**.

Open [`lib/preme_ml/features.ex`](../../lib/preme_ml/features.ex). Notice how `Features.state_features/2` compresses an entire Magic board into an exact **58-float vector**:

```elixir
# Excerpt from PremeMl.Features.state_features/2
[
  # Life, urgency, turn (8 features)
  clamp(my_life / 20.0, -0.5, 2.5),
  clamp(opp_life / 20.0, -0.5, 2.5),
  clamp((my_life - opp_life) / 20.0, -2.0, 2.0),
  low_life_flag(my_life),
  low_life_flag(opp_life),
  clamp(turn / 20.0, 0.0, 2.5),
  my_lethal,
  opp_lethal,
  # Creature combat board (18 features)
  clamp(my_c.creatures / 8.0, 0.0, 2.5),
  ...
]
```

Look closely at **four crucial engineering choices** inside `Features`:

1. **Scale normalization & clamping (`my_life / 20.0`, `clamp(..., -2.0, 2.0)`):**
   Why divide `my_life` by `20.0` and `turn` by `20.0`? Because raw life might range from `0` to `40`, while a binary flag like `is_my_turn` is `0.0` or `1.0`. Putting every feature roughly into `[-2, 2]` prevents huge outliers (e.g., an infinite-life combo giving `life = 1000`) from blowing up floating-point gradients.
2. **Pre-computed differences & domain cues (`my_life - opp_life`, `my_lethal`):**
   Linear models (Rung 1) can only compute weighted sums like $w_1 \cdot \text{my\_power} + w_2 \cdot \text{opp\_life}$. They *cannot* natively represent an `if untapped_power >= opp_life` threshold! Giving them an explicit `my_lethal` indicator lets even a tiny 3.7 KB model see lethal immediately.
3. **One-hot encoding for categoricals:**
   Look at `option_features/5`: a decision `kind` (`:priority`, `:attackers`, `:blockers`, `:targets`, ...) is an enum, not an ordinal number. You must **never** map `:priority => 1, :attackers => 2, :blockers => 3` — that falsely tells the model that `:blockers` is "3× bigger" than `:priority` and halfway between `:attackers` and `:targets`! Instead, you create 10 separate binary (`0.0`/`1.0`) flags, with exactly one set to `1.0`. That is **one-hot encoding**.
4. **Within-decision relative features (`relative_features/2`):**
   Suppose you have 4 legal options with mana values `[1, 2, 4, 0]`. Whether casting a 2-mana spell is good depends on *what else you could do this turn*. `Features.featurize_options/4` appends **16 relative features** (`value - mean(options)` plus `is_highest_mv`) to every option row, turning:
   - `state_dim` (`58`) + `option_dim` (`48`) + `rel_dim` (`16`) = **`122` floats per candidate option**.

### Zero Card-Name Memorization

Notice what is **absent** from `Features`: there is no lookup table of card names (`"Lightning Bolt" => 17`). Why?

If a model memorizes `"Lightning Bolt" -> good`, then the moment you hand it a brand-new deck with `"Flame Slash"` or `"Abrade"`, it goes completely blind. By extracting *universal mechanics* (mana value, power/toughness, card type, keywords, tactical cues), a bot trained on 19 decks can play **85 never-seen cards** out of the box.

---

## 3. The Three Deadly Sins of Game-AI Data Pipelines

An expert programmer's instinct for invariants and testing is a superpower in ML — because ML bugs almost **never crash**. Instead, they silently give you *suspiciously amazing* offline metrics while failing horribly in production!

`preme-ml` enforces three strict invariants. Every single one corresponds to a classic ML failure mode:

### Sin 1: Hidden-Information Leakage (Cheating)

In `preme-agents`, recorded replays sometimes store a *broadcast* projection containing both players' hands. If your feature extractor accidentally reads `opp.hand` card contents, your model learns to cheat during offline training — and then collapses in real play (or fails audit) when `opp.hand` is masked to `%{count: 3}`.

Look at how [`test/features_test.exs`](../../test/features_test.exs) turns this into an ironclad property test:
1. Build a projection where `seat2` holds `"Secret Dragon"`.
2. Swap `seat2`'s hand to `%{count: 1}`, AND swap it to `["Island"]`.
3. Assert **bit-for-bit identical** feature vectors (`v_broadcast == v_scoped == v_alt_secret`).

In Rung 5+, `EntityFeatures` applies the exact same test to **face-down morph permanents**, masking an opponent's face-down `"Exalted Angel"` (4/5 flying lifelink) into a generic `2/2` creature with zero keywords and `"creature face-down 2/2"` text.

### Sin 2: Temporal Leakage (Peeking at the Future!)

This actually happened during `preme-ml`'s development — and it is one of the best cautionary tales in applied ML:

```text
Replay timeline:
  initial_proj ──▶ [Decision d_0] ──▶ beat[0].projection ──▶ [Decision d_1] ──▶ beat[1].projection
                        ▲                     │                    ▲                     │
                        │                     ▼                    │                     ▼
                   CORRECT!             BUGGY (LEAK!)         CORRECT!             BUGGY (LEAK!)
                 Use prev_proj        Post-action board!    Use prev_proj        Bolt already on stack!
                 (72.4% val ->        (78.0% val ->         (58.6% live!)        (8.0% live collapse!)
                  58.6% live)          8.0% live!)
```

> In `PremeAgents.Replay`, each beat `beat[i]` stores both the `decision` that was made AND `beat[i].projection` — which is the board state **after** that decision executed!
>
> An early `Axon` prototype accidentally trained on `beat[i].projection`. On validation data, it scored an incredible **`78.0%` top-1 policy accuracy**! Then it played live games and won **`8.0%`** of them.

**Why?!** Because `beat[i].projection` already showed the spell on the stack or the land on the battlefield! The network learned the trivial cheat: *"if Mountain is newly tapped or Lightning Bolt is on the stack, pick 'Cast Lightning Bolt'!"* In live play, you have to choose *before* the move executes, so the future clue wasn't there.

Look at [`lib/preme_ml/dataset.ex`](../../lib/preme_ml/dataset.ex) lines 146–170:

```elixir
Enum.reduce(
  replay.beats,
  {replay.initial_projection, [], [], [], [], [], []},
  fn beat, {prev_proj, vs, ps, ns, ts, evs, eps} ->
    # Extract features from `prev_proj` (BEFORE beat's decision executes!)
    {vs2, ps2, ns2, ts2, evs2, eps2} = extract_beat(beat, prev_proj, ...)
    # THEN advance `next_proj` for the following beat
    next_proj = Map.get(beat, :projection) || prev_proj
    {next_proj, vs2, ps2, ns2, ts2, evs2, eps2}
  end
)
```

Threading `prev_proj` immediately dropped offline accuracy to an *honest* `72.4%` — and live win rate jumped from **`8.0%` to `58.6%`**.

> **Rule of thumb:** Whenever an ML model looks "too good to be true" on its first run, assume you have leakage until proven otherwise.

### Sin 3: Train/Validation Split Leakage

To measure whether a model actually generalizes, you must hold out a **validation set** that the optimizer never trains on.

**Trap:** What if you collect 100,000 board states across 2,000 games, shuffle all 100,000 states randomly, and put 10% into validation?

Turn 5 of Game #42 goes into `train`, and Turn 6 of Game #42 (nearly identical board, exact same winner!) goes into `val`! The model memorizes the game state and scores artificially high validation accuracy.

**Fix in `Dataset.extract_replay`:** Split strictly at the **deal level** (`{matchup_id, seed}`) using a deterministic hash so both mirrored games of a deal (and any duplicate runs of the same deal across folders) always land on the same side:

```text
❌ Leaky Beat-Level Random Split:
   Game #42: [Turn 1] [Turn 2] [Turn 3] [Turn 4] [Turn 5] [Turn 6]
               train    train     VAL     train    train     VAL   <-- Model memorizes Game #42!

❌ Leaky Game-ID Split (when mirror-paired):
   Deal (M, seed=42) Game A (swap=false) ──▶ TRAIN
   Deal (M, seed=42) Game B (swap=true)  ──▶ VAL   <-- Identical opening hands & library orders leak across splits!

✅ Clean Deal-Level Hash Split (phash2({matchup_id, seed}, 10) == 0):
   Deal (M, seed=41) [Both mirrored games] ──▶ 100% TRAIN
   Deal (M, seed=42) [Both mirrored games] ──▶ 100% VAL    <-- Neither mirrored game of Deal 42 is seen in training!
   Deal (M, seed=43) [Both mirrored games] ──▶ 100% TRAIN
```

```elixir
split = Dataset.split_for_deal(replay.matchup_id, replay.seed, val_mod)
# i.e. if :erlang.phash2({matchup_id, seed}, val_mod) == 0, do: :val, else: :train
```

Every beat from both mirrored games of a deal goes into *either* `train` *or* `val`, never both. And because `:erlang.phash2/2` is deterministic, adding new replay directories later never contaminates your existing validation split!

---

## 4. The Elixir Numerical Stack: `Nx`, `EXLA`, and `defn`

Why can't we do ML with normal Elixir `Enum.map/2` and linked lists?

Because linked lists scatter boxed 64-bit floats across the BEAM heap with pointer chasing and GC overhead. Multiplying two `512 × 512` matrices requires $512^3 \approx 134\text{ million}$ multiply-adds — seconds in pure Elixir lists, **microseconds** in SIMD/GPU native memory.

### Tensors & Shapes

An **`Nx.Tensor`** is a flat contiguous binary buffer + a **type** (usually `:f32`, 4 bytes per float) + a **shape** tuple:

```text
Rank 0 (Scalar)   shape: {}            [ 3.14 ]

Rank 1 (Vector)   shape: {58}          [ f0, f1, f2, ..., f57 ]   <-- 1 board state

Rank 2 (Matrix)   shape: {B, 58}       ┌ f0 .. f57 ┐  example 0
                                       │ f0 .. f57 │  example 1   <-- batch of B boards
                                       └ f0 .. f57 ┘  example B-1

Rank 3 (Cube)     shape: {B, K, 122}     axis 2: D = 122 features per option
                                         ┌─────────────────────┐
                                        /│ opt 0  [122 floats] │
                            axis 0: B  / │ opt 1  [122 floats] │ axis 1: K = 16 options
                            decisions /  │  ...                │
                                     ┌─────────────────────┐   │
                                     │ opt 0  [122 floats] │   ┘
                                     │ opt 1  [122 floats] │  /
                                     └─────────────────────┘ /
```

```elixir
# Scalar: shape {}
t0 = Nx.tensor(3.14, type: :f32)

# Vector (1D): shape {58} — one Magic board state
t1 = Nx.tensor(state_vec, type: :f32)

# Matrix (2D): shape {256, 58} — a batch of 256 board states
# Rank-3 Tensor (3D): shape {256, 16, 122} — 256 decisions × up to 16 options × 122 features
```

Reading tensor shapes like types is the single fastest way to understand any ML codebase. In `preme-ml`, letters follow a standard convention:
- `B` = **Batch size** (how many independent examples we process in parallel, e.g. `256`)
- `K` = **Max candidate options** per decision (`16`)
- `E` = **Max visible entities** on the board (`24` in Rung 5–6, `32` in Rung 7)
- `D` = **Feature or hidden embedding dimension** (`58`, `122`, `384`, `d_model`)

### Backends vs. Compilers (`config/config.exs`)

Look at [`config/config.exs`](../../config/config.exs):

```elixir
config :nx,
  default_backend: EXLA.Backend,
  default_defn_options: [compiler: EXLA]

config :exla,
  preferred_clients: [:cuda, :host],
  clients: [
    cuda: [platform: :cuda, preallocate: false],
    host: [platform: :host]
  ]
```

Two concepts to keep distinct:

```mermaid
flowchart LR
    DEFN["Elixir defn Function"] -->|"1. Symbolic trace"| EXPR["Nx.Defn.Expr Graph"]
    EXPR -->|"2. Compile once per {shape, type}"| CACHE["EXLA Kernel Cache"]
    CACHE -->|"3. Native fused execution"| EXEC["CPU (AVX/NEON) or CUDA GPU"]
    EXEC -->|"Nx.backend_copy(..., Nx.BinaryBackend)"| DISK["Portable .etf File"]
```

1. **Backend** = *where tensor bytes live in memory*:
   - `Nx.BinaryBackend` stores bytes as a normal Erlang binary in CPU RAM. Slow for math, **100% portable** for serialization (`:erlang.term_to_binary/2`) and cheap host slicing (`:binary.part/3`).
   - `EXLA.Backend` stores bytes in native XLA buffers (CPU RAM or CUDA GPU VRAM). Fast for math, **not directly serializable** (it holds a C++ NIF resource reference!). That's why every `save!/2` in `preme-ml` first calls `Nx.backend_copy(t, Nx.BinaryBackend)`!
2. **Compiler (`defn` + `EXLA`)** = *how numerical code executes*:
   - Functions defined with `defn` (or `defnp`) don't execute op-by-op in the BEAM. Instead, `Nx` **traces** the function symbolically into a computation graph, and `EXLA` compiles that entire graph into one fused native XLA kernel (CPU AVX/NEON or CUDA GPU) cached by **input shapes and types**.
   - **Critical consequence:** Calling a `defn` function with a new tensor shape triggers a fresh XLA recompilation! That is why `preme-ml` always pads inference batches to fixed shapes like `{16, ...}` — compile **once**, run at `<1 ms` forever.

### Fast Binary Packing

A subtle Elixir/BEAM trick you will see throughout `preme-ml`: instead of calling `Nx.tensor(giant_nested_list)` (which recursively traverses millions of Erlang list cells), `preme-ml` packs floats straight into native 32-bit binaries:

```elixir
bin = for row <- rows, v <- row, into: <<>>, do: <<v::float-native-32>>
Nx.from_binary(bin, :f32) |> Nx.reshape({n, d})
```

This is often **10× faster** and uses a fraction of the BEAM heap!

---

## 5. Math Toolkit: Linear Algebra Without Tears

Before we train our first model in Lesson 01, there are **four simple vector/matrix building blocks** that power *every single rung* from `ScholarBot` to `EntityLinkBot`. None of them require anything beyond lists, `Enum.zip_with`, and shape checking.

### 1. Vectors as Data Records *and* Arrows + Length ($\|v\|_2$)

A vector `v = [3.0, 4.0]` has two simultaneous mental pictures:

```text
  1. PROGRAMMER VIEW (Data Record)           2. GEOMETRY VIEW (Arrow in Space)
                                                   y
     slot 0: my_creatures = 3.0                  4 ┤         ● (3, 4)
     slot 1: my_lands     = 4.0                    │       ╱ │
                                                   │     ╱   │ height = 4
     Length (D) = 2 floats                       2 ┤   ╱ len │
                                                   │ ╱  = 5  │
                                                 0 ●─────────┴─── x
                                                   0    3
```

How long is that arrow? Just Pythagoras ($a^2 + b^2 = c^2$):
$$\|v\|_2 = \sqrt{3^2 + 4^2} = \sqrt{25} = 5.0$$

That is literally all the scary symbol **$\|v\|_2$ ("L2 norm")** means! In 384 dimensions (like MiniLM embeddings in Lesson 03), it is the exact same formula summed over 384 squares:
```elixir
l2_norm = fn v -> v |> Enum.map(&(&1 * &1)) |> Enum.sum() |> :math.sqrt() end
```
Dividing every slot by `l2_norm` (`[3/5, 4/5] = [0.6, 0.8]`) is **L2 normalization** — keeping the exact same direction while making the arrow length `1.0`.

### 2. The Dot Product ($a \cdot b$): The Single Most Important Operation in ML

Given two equal-length vectors $a$ and $b$, multiply matching slots and sum:
$$a \cdot b = \sum_{i=1}^D a_i b_i \qquad \Longleftrightarrow \qquad \texttt{Enum.zip\_with(a, b, \&(\&1 * \&2)) |> Enum.sum()}$$

Why does one multiply-and-add power ALL of ML? Because it has **two killer interpretations**:
- **Weighted scorecard:** `weights · features` scores a Magic board (`ScholarBot` and every `Axon.dense` neuron!).
- **Alignment / similarity detector:** Geometrically, $a \cdot b = \|a\|_2 \|b\|_2 \cos(\theta)$, where $\theta$ is the angle between the arrows:

```text
  Same direction (θ = 0°)       Perpendicular (θ = 90°)       Opposite (θ = 180°)
     a ──▶                           ▲ a
     b ──▶                           │                         ◀── b   a ──▶
                                     └───▶ b
  cos(0°) = +1.0                cos(90°) = 0.0                cos(180°) = -1.0
  a · b is LARGE POSITIVE       a · b = 0 (unrelated!)        a · b is LARGE NEGATIVE
```

When both arrows have length `1.0`, `a · b` IS literally $\cos(\theta) \in [-1, +1]$ — powering both `BumblebeeBot` (Lesson 03) and Transformer Attention `Q · K` (Lesson 05)!

### 3. Matrix Multiplication = Just a Grid of Dot Products!

Forget every confusing rule from school and remember **one sentence**:

> **Matrix multiplication $C = A \times B$ just computes the dot product of EVERY row of $A$ with EVERY column of $B$.**

```text
         Matrix A {2, 3}                 Matrix B {3, 2}              Output C {2, 2}
                                         col 0   col 1
      row 0: [ 1,  2,  3 ]             ┌   7      8   ┐           ┌ row0·col0   row0·col1 ┐
      row 1: [ 4,  5,  6 ]      ×      │   9     10   │     =     │                       │
                                       └  11     12   ┘           └ row1·col0   row1·col1 ┘

  4 simple dot products:
    C[0, 0] = [1, 2, 3] · [7,  9, 11] =  7 + 18 + 33 =  58
    C[0, 1] = [1, 2, 3] · [8, 10, 12] =  8 + 20 + 36 =  64
    C[1, 0] = [4, 5, 6] · [7,  9, 11] = 28 + 45 + 66 = 139
    C[1, 1] = [4, 5, 6] · [8, 10, 12] = 32 + 50 + 72 = 154
```

Read every `Nx.dot` call in `preme-ml` using the **Golden Shape Rule** (just like type checking!):

```text
     {  M ,  K  }   ×   {  K ,  N  }   ──▶   {  M ,  N  }
             ▲             ▲
             └─ MUST MATCH ┘
          (contracted / summed away!)
```

When `Axon.dense(192)` multiplies `x {256, 58}` by weights `W {58, 192}`, it scores **all 192 learned feature detectors on all 256 Magic boards in one fused GPU call**, outputting `{256, 192}`!

### 4. Broadcasting: Virtual Stretching Without Copying Memory

How can `Nx` subtract a `{58}` mean vector from a `{256, 58}` batch matrix? **Broadcasting!**
Line up shapes from the **right**: two axes match if they are equal OR one of them is `1` (or missing on the left). Size-`1` axes stretch virtually using zero extra memory:

```text
  StandardScaler:                      Masking in Set-Context (Lesson 02):
    x:     { 256,  58 }                  h:    { 256,  16, 128 }
    mean:  {       58 } -> stretched     m3:   { 256,  16,   1 } -> stretched to 128
    out:   { 256,  58 }                  out:  { 256,  16, 128 }
```

That's why `preme-ml` uses `Nx.new_axis(mask, -1)` to turn `{B, K}` into `{B, K, 1}` before multiplying by `{B, K, D}`!

---

## 6. Concept Check

Try answering these before expanding the answers.

**Q1.** Why does `Features.option_features/5` encode the decision `kind` (`:priority`, `:attackers`, `:blockers`, ...) as 10 separate `0.0`/`1.0` flags instead of a single integer `0..9`?

<details>
<summary>Answer & Explanation</summary>

A single integer imposes a bogus linear ordering and equal spacing (`:blockers = 2` is "twice" `:attackers = 1`, and `:targets = 3` is further from `:priority = 0` than `:attackers` is). In a linear model $w \cdot x$, one weight can only scale that integer monotonically. One-hot encoding gives each decision kind its own independent weight (or input neuron) with zero spurious ordering assumptions.

</details>

**Q2.** Suppose you train a Value model on 1,000 recorded games and achieve `94%` validation accuracy, whereas `EntityBot-Mega-L` on 3,769 games only hits `80%`. You check your dataset pipeline and notice two lines:
1. `Enum.shuffle(all_beats) |> Enum.split(round(n * 0.9))`
2. Features are extracted from `beat.projection` instead of `prev_proj`.

Explain how *each* line artificially inflated your `94%` accuracy.

<details>
<summary>Answer & Explanation</summary>

1. **Beat-level shuffle split:** Adjacent turns from the exact same game (nearly identical boards, identical life trajectories, identical final winner!) land in both `train` and `val`. The model memorizes the game rather than evaluating unseen games. Always split by whole game ID (`:erlang.phash2(game_key, val_mod) == 0`).
2. **Post-decision `beat.projection`:** On the final beat of a game (or after a lethal spell resolves), `beat.projection` already reflects the post-action state (e.g., opponent at 0 life!), making outcome prediction trivially easy offline while broken at actual pre-decision time.

</details>

**Q3.** Why does `AxonBot.save!/2` convert every `%Nx.Tensor{}` to `Nx.BinaryBackend` before calling `:erlang.term_to_binary/2`? What happens if you skip that step?

<details>
<summary>Answer & Explanation</summary>

An `EXLA.Backend` tensor struct wraps an opaque C++ NIF resource reference pointing to native CPU or GPU memory — not the raw float bytes. If you serialize that struct directly with `:erlang.term_to_binary/2`, the NIF resource becomes an invalid empty reference when deserialized in a new BEAM VM (or on another machine without CUDA), losing all trained weights! Copying to `Nx.BinaryBackend` materializes the actual IEEE-754 float binary inside the Erlang term, making `.etf` checkpoints 100% portable between CUDA GPUs and CPU hosts.

</details>

**Q4.** Why do `EntityBot` and `EntityLinkBot` pad a batch of 7 leaf states up to `{16, ...}` before calling EXLA instead of passing `{7, ...}` directly?

<details>
<summary>Answer & Explanation</summary>

`EXLA` JIT-compiles a separate native executable for every distinct input shape tuple. Passing `{1, ...}`, `{2, ...}`, ..., `{16, ...}` would trigger 16 expensive XLA compilations mid-game (each taking hundreds of milliseconds to seconds). Padding every chunk to a fixed static shape `{16, ...}` compiles **one** XLA kernel on the first call, and every subsequent call runs in `<1 ms`, discarding the padded outputs afterward.

</details>

**Q5.** Predict the output shape (or error!) for each `Nx.dot` using the Golden Shape Rule:
1. `{64, 58}` dot `{58, 192}`
2. `{64, 58}` dot `{192, 58}`
3. Why can't `Nx` directly multiply `h` (`{B, 16, 128}`) by `mask` (`{B, 16}`), and how does `Nx.new_axis(mask, -1)` fix it?

<details>
<summary>Answer & Explanation</summary>

1. **`{64, 192}`** — inner `58` matches `58` and contracts away.
2. **Shape mismatch error!** Inner `58 != 192` (you'd need `Nx.transpose` on the second matrix first).
3. Broadcasting aligns shapes from the **right**: `{B, 16, 128}` vs `{B, 16}` tries to match `128` against `16` (incompatible!). `Nx.new_axis(mask, -1)` gives `{B, 16, 1}`, aligning `1` with `128`, `16` with `16`, and `B` with `B`.

</details>

---

## 7. Hands-On Exercise

Open [`learn/exercises/lesson_00.ex`](../exercises/lesson_00.ex) and implement six foundational building blocks (data pipeline + linear algebra):

1. `dot_and_cosine/2` — Compute dot product, L2 norms (`||a||_2`, `||b||_2`), and cosine similarity from scratch so vector geometry clicks immediately.
2. `matmul_from_dots/2` — Implement 2D matrix multiplication (`{M, K} × {K, N} -> {M, N}`) as a grid of pure dot products (verified directly against `Nx.dot/2`!).
3. `safe_state_summary/2` — Extract a **hidden-information-safe** 8-float board summary vector (`my_life/20`, `opp_life/20`, `(my_life - opp_life)/20`, `my_creatures/8`, `opp_creatures/8`, `my_hand_count/7`, `opp_hand_count/7`, `is_my_turn`), strictly ignoring opponent hand card contents whether given a broadcast list or `%{count: n}`, and clamping ratios cleanly.
4. `relative_option_features/1` — Given a list of `K` option feature vectors, append within-decision relative deltas (`val - mean`) for each feature so models can compare competing choices in the same decision.
5. `split_by_game/2` — Partition replay records into `%{train: [...], val: [...]}` strictly by whole `game_id` using `:erlang.phash2/2` so no game ever leaks across splits.
6. `extract_pre_decision_pairs/2` & `pack_f32_matrix/1` — Thread `prev_proj` across beats to avoid temporal leakage, and pack a 2D list of floats into an `:f32` `Nx.Tensor` of shape `{rows, cols}` via native binary packing.

Run the automated verifier:

```sh
mix preme_ml.learn --lesson 0
```

When all tests pass, continue to **[Lesson 01 — Rung 1: Classical Linear Models](01_classical_linear_models.md)**.

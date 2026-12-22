# Learn Machine Learning Through `preme-ml`

*A hands-on, code-first ML curriculum for expert programmers with little to no machine learning background — built entirely on the Elixir ML stack (`Nx`, `EXLA`, `Scholar`, `Axon`, `Polaris`, `Bumblebee`) and a real Magic: The Gathering game-AI ladder.*

> **Note on retired code and historical results:** Lessons **04**, **06**, and **08** teach `IsmctsBot`, `MctsBot` / `SelfPlay`, and `PureRl`. Those four modules were removed from `lib/` because their lookahead failed silently, and their code remains available in git at commit `b2c6209`. The self-contained exercises for Lessons 04, 06, and 08 still run via `mix preme_ml.learn`. All past arena win rates and validation numbers cited across this curriculum are **historical and unreliable** (produced before `preme-agents` recording fixes and with those retired bots) and should not be treated as current baselines.

---

## Who This Is For

You already know how to build production software. You understand pure functions, immutability, data pipelines, hash partitioning, memory layout, caches, concurrency, and unit testing. What you *haven't* done yet is build ML systems from scratch — or when you open an ML paper or codebase, words like *logit*, *KL divergence*, *LayerNorm*, *Set-Context*, *cross-attention*, *PUCT*, *quiescence*, *DAgger*, *AWR*, and *McNemar p-value* feel like a wall of opaque math.

This course tears down that wall using one concrete, unforgiving system: **`preme-ml`**, a pure-Elixir suite of local Magic: The Gathering bots that climbed a **7-rung complexity ladder + a zero-imitation pure-RL track** — starting from a **3.7 KB** linear model and ending with a 100% local, `$0`/game Elixir ensemble that **beat frontier hosted `Jev v18` (`55.80%` over 224 games, `p = 0.035`)** and played dead even (`50.0%`) on **85 brand-new never-seen cards**.

Every ML concept in this curriculum is introduced **only when the previous rung hits a real, measured failure** in the arena — and every piece of required math (linear algebra, logs & logits, calculus/gradients, information theory, and binomial statistics) is woven directly into the exact lesson where you first need it, explained visually and in Elixir code. No toy iris datasets. No separate math prerequisite track. Every equation maps directly to Elixir and `Nx` code you can read, run, break, and verify with `ExUnit`.

---

## The Ladder at a Glance

```mermaid
flowchart TD
    R0["Rung 0: Foundations\nFeatures, Dataset, Nx/EXLA"] --> R1["Rung 1: Linear ML (ScholarBot)\n3.7 KB · 53.5% vs Heuristic"]
    R1 -->|"Wall: linear sums miss feature interactions"| R2["Rung 2: Deep Nets (AxonBot + Polaris)\n767 KB · 58.6% vs Heuristic"]
    R2 -->|"Wall: tabular stats cannot read card text"| R3["Rung 3: Pretrained Embeddings (BumblebeeBot)\nFrozen MiniLM + Hybrid · 60.9% vs Heuristic"]
    R3 -->|"Wall: O(1) intuition blunders tactical lines"| R4["Rung 4: Tactical Lookahead (IsmctsBot)\nDeterminized Rollouts + Minimax · 67.4% vs Heuristic"]
    R4 -->|"Wall: flat board sums miss 2-card combos (31.3%)"| R5["Rung 5: Entity-Attention Transformers (EntityBot)\n24 Entities · +18.7 pp on synergy matchups"]
    R5 -->|"Wall: behavioral cloning ceilings at 47.1% vs Jev"| R6["Rung 6: Multi-Ply MCTS + Super-Teacher\nPUCT + PoE + Distillation · 55.8% vs Jev v18!"]
    R6 -->|"Wall: stripping card names breaks target binding"| R7["Rung 7: Structural Grounding (EntityLinkBot)\n-19.4% KL (0.0677) · 58.3% vs R6b on 85 OOD cards"]

    R0 -.->|"Zero imitation track (z in {0,1} only)"| RL["Zero-Imitation Pure RL (PureRl)\nCounterfactual AWR + League · 54.5% vs Scholar-v2"]
    R7 --> EV["Evaluation & Production Eng.\nBench, DeckLab (McNemar, 17Lands IWD), Streaming"]
    RL --> EV
```

### Historical Win-Rate Climb Across the Ladder *(historical, unreliable — see note above)*

```text
vs. Hand-Written Heuristic (1.6M Ladder Seeds, $0 local inference)
  PureRL G0 (Random)     14.3%  █████
  PureRL G7 (0 data!)    46.0%  ██████████████████
  Rung 1: Scholar-v2     53.5%  █████████████████████
  Rung 2: Axon-v2        58.6%  ███████████████████████
  Rung 3: Bumblebee-v1   60.9%  ████████████████████████
  Rung 4a: Axon+ISMCTS   63.6%  █████████████████████████
  Rung 4b: BB+ISMCTS     67.4%  ███████████████████████████
  Rung 6a: UltimateCross 69.8%  ████████████████████████████
                                0%        25%       50%       75%

vs. Frontier Cloud Jev v18 (224 Fresh Unseen Games, All 14 Matchups)
  Heuristic (ref)        36.7%  ██████████████▌
  Rung 4: BB-ISMCTS-v3   43.5%  █████████████████▍
  Rung 6a: UltimateCross 47.1%  ██████████████████▊
  Rung 6b: Ultimate-ST2  55.8%  ██████████████████████▎   <-- Beats Jev v18 locally! (p=0.035)
                                0%        25%       50%       75%
```

### How the Elixir ML Stack Fits Together

```mermaid
flowchart LR
    subgraph Engine["Game & Harness Layer"]
        PE["Preme.Engine\n(Pure Functional Rules)"]
        PA["PremeAgents\n(:local_scorer + Replays)"]
    end
    subgraph Core["Numerical Compute Layer"]
        NX["Nx\n(Tensors, defn, Autodiff)"]
        EX["EXLA\n(XLA JIT: CPU / CUDA)"]
    end
    subgraph ML["Modeling Libraries"]
        SC["Scholar\n(Rung 1: Linear)"]
        AX["Axon + Polaris\n(Rungs 2-7: Nets & AdamW)"]
        BB["Bumblebee\n(Rungs 3-7: MiniLM BERT)"]
    end
    subgraph Runtime["BEAM / OTP Systems"]
        OTP["Task.async_stream · ETS Cache · :binary.part/3"]
    end

    PE --> PA --> ML
    ML --> NX --> EX
    OTP --> PA
    OTP --> ML
```

---

## Curriculum Map

| # | Lesson | Core ML Concepts | Elixir Ecosystem | Exercise |
|---|---|---|---|---|
| **00** | [Foundations & the Elixir ML Stack](lessons/00_foundations_and_stack.md) | Features, tensors, Value/Policy/Noul, hidden-info legality, game-level splits, temporal leakage | `Nx`, `EXLA`, `defn`, `Features`, `Dataset` | `exercises/lesson_00.ex` |
| **01** | [Rung 1: Classical Linear Models](lessons/01_classical_linear_models.md) | Standardization, Logistic Regression, Sigmoid, Accuracy/Brier/LogLoss, Ridge ($L_2$), Primal normal equations, Softmax, temperature, KL divergence | `Scholar`, `Nx.LinAlg.solve/2`, `ScholarBot` | `exercises/lesson_01.ex` |
| **02** | [Rung 2: Neural Networks & Set-Context](lessons/02_neural_networks_and_sets.md) | Nonlinearity, `LayerNorm`, `SiLU`, Residual blocks, Autodiff (`value_and_grad`), AdamW, cosine decay, padding/masking (`-1e9`), Set-Context pooling, soft distillation | `Axon`, `Polaris`, `EXLA.jit`, `AxonBot` | `exercises/lesson_02.ex` |
| **03** | [Rung 3: Pretrained Embeddings & Transfer](lessons/03_pretrained_embeddings.md) | Tokenization, BERT embeddings (`all-MiniLM-L6-v2`), mean pooling, L2 norm, cosine similarity, frozen backbone + head, `:text_only` vs `:hybrid`, ETS caching | `Bumblebee`, `Nx.Serving`, ETS, `BumblebeeBot` | `exercises/lesson_03.ex` |
| **04** | [Rung 4: Tactical Search Meets Learning](lessons/04_tactical_search.md) | System 1 vs System 2, imperfect information & determinization, bounded rollouts, **quiescence**, prior+value logit fusion, static-padded batching, **combat minimax** | `Preme.Engine`, `IsmctsBot` *(retired, git `b2c6209`)* | `exercises/lesson_04.ex` |
| **05** | [Rung 5: Attention & Transformers](lessons/05_entity_attention.md) | Flat pooling bottleneck, entity tokens + `[CLS]`, Scaled Dot-Product Attention ($QK^T/\sqrt{d_k}$), Multi-Head Self-Attention, Cross-Attention, vocab tables, data alignment | `EntityFeatures`, `EntityBot` | `exercises/lesson_05.ex` |
| **06** | [Rung 6: Multi-Ply MCTS & Super-Teacher](lessons/06_mcts_and_super_teacher.md) | SO-ISMCTS, PUCT, minimax sign-flip, wave batching & virtual loss, belief weights, Product-of-Experts ensembles, DAgger, breaking the imitation ceiling | `MctsBot` & `SelfPlay` *(retired, git `b2c6209`)*, `blend_scorers` | `exercises/lesson_06.ex` |
| **07** | [Rung 7: Structural Grounding & OOD](lessons/07_structural_grounding.md) | Entity-binding bottleneck under card-name anonymization, sparse 4-bit link graphs, `:u8` bitmask unpacking, per-head attention bias, linked-entity gather, zero-shot OOD | `EntityLinkBot`, `EntityFeatures` v2 | `exercises/lesson_07.ex` |
| **08** | [Zero-Imitation Pure RL](lessons/08_zero_imitation_pure_rl.md) | Tabula rasa RL, Gumbel exploration, credit assignment & Advantage ($z - V(s)$), Counterfactual AWR, self-play leagues, tactical-only ExIt, replay buffer drift | `PureRl` *(retired, git `b2c6209`)*, ETS trajectories | `exercises/lesson_08.ex` |
| **09** | [Evaluation, DeckLab & Production Eng.](lessons/09_evaluation_and_engineering.md) | Mirror-paired duplicate bridge, paired A/B & exact two-sided McNemar test, 17Lands (`OH`/`GIH`/`IWD`) & selection bias, 2-stage tuning, flat `f32` streaming & VRAM hygiene, debugging field guide | `Bench`, `DeckLab`, `:binary.part/3` | `exercises/lesson_09.ex` |

---

## How to Study & Check Your Understanding

Every lesson has **two layers of verification**:

1. **Concept & Debugging Checks (inside each Markdown lesson):** Short diagnostic questions based on real bugs and design tradeoffs encountered while building `preme-ml`. Think through each answer before expanding the `<details>` key.
2. **Hands-On Elixir/Nx Coding Exercises (verified with ExUnit):** You implement the core algorithms of each rung in `learn/exercises/lesson_NN.ex` and verify your implementation against automated tests in `learn/test/lesson_NN_test.exs`.

### Running the Exercise Checker

All exercises run **100% offline** (no GPU, no HuggingFace downloads, no replays, no API keys required):

```sh
# List all 10 lessons and their exercise files
mix preme_ml.learn --list

# Check your work on a single lesson (e.g., Lesson 00)
mix preme_ml.learn --lesson 0

# Check all 10 lessons at once
mix preme_ml.learn

# Verify all reference solutions (all 10 lessons should pass!)
mix preme_ml.learn --solutions
mix preme_ml.learn --lesson 5 --solutions

# Optional: force pure-Elixir Nx.BinaryBackend + Evaluator (skip EXLA JIT compilation)
mix preme_ml.learn --lesson 2 --evaluator
```

### Suggested Workflow per Lesson

1. Read `learn/lessons/NN_*.md` from top to bottom.
2. Open the referenced `lib/preme_ml/*.ex` file side-by-side when a section points to it.
3. Answer the **Concept Check** questions in your head (or on paper) before opening the answers.
4. Open `learn/exercises/lesson_NN.ex` and replace each `raise "TODO: ..."` stub.
5. Run `mix preme_ml.learn --lesson NN` until every test is green.
6. Compare your code against `learn/solutions/lesson_NN.ex` — especially noting vectorization, numerical stability tricks, and edge cases.

---

## Elixir ML Ecosystem Cheat Sheet

If you know Python's ML stack by reputation, here is the 1-to-1 mental map to Elixir:

| Layer | Elixir Library | Mental Model / Python Equivalent | Role in `preme-ml` |
|---|---|---|---|
| **Tensors & Math** | [`Nx`](https://hexdocs.pm/nx) | NumPy + JAX `jit`/`grad` | Multi-dimensional typed arrays (`:f32`, `:s32`, `:u8`), `defn` numerical functions, automatic differentiation (`Nx.Defn.value_and_grad/2`) |
| **Compiler / GPU** | [`EXLA`](https://hexdocs.pm/exla) | Google XLA / JAX runtime | Compiles `defn` graphs into fused native CPU or CUDA GPU kernels (`EXLA.jit/1`) |
| **Classical ML** | [`Scholar`](https://hexdocs.pm/scholar) | scikit-learn | `StandardScaler`, `LogisticRegression`, `RidgeRegression` (Rung 1) |
| **Neural Networks** | [`Axon`](https://hexdocs.pm/axon) | Keras / PyTorch `nn.Module` | Declarative functional DAGs of layers (`Axon.dense`, `Axon.layer_norm`, custom `Axon.layer` blocks) |
| **Optimizers** | [`Polaris`](https://hexdocs.pm/polaris) | Optax / `torch.optim` | `Polaris.Optimizers.adamw/1`, `Polaris.Schedules.cosine_decay/2`, `Polaris.Updates.apply_updates/2` |
| **Pretrained Models** | [`Bumblebee`](https://hexdocs.pm/bumblebee) | HuggingFace `transformers` | Loads HuggingFace tokenizers & weights (`all-MiniLM-L6-v2`) into `Axon` + `Nx.Serving` |
| **Concurrency / Caching** | BEAM / OTP / ETS | No single Python equivalent | Parallel game arenas (`Task.async_stream`), zero-copy ETS embedding caches, `:binary.part/3` host slicing |

---

## Math-to-Elixir Decoder Ring

Never loved school math? You don't have to memorize proofs or compute integrals by hand — `Nx` and `EXLA` handle all the arithmetic. Almost every equation in this course is a 5-line Elixir pipe written in compressed notation. Keep this cheat sheet handy whenever a symbol pops up:

| Math Symbol | Spoken Name | Exact Elixir / `Nx` Equivalent | Where It Shows Up |
|---|---|---|---|
| $x \in \mathbb{R}^{58}$ | "58-dim float vector" | `Nx.Tensor` of shape `{58}` | `state_features/2` (Lesson 00) |
| $X \in \mathbb{R}^{N \times D}$ | "$N \times D$ matrix" | `Nx.Tensor` of shape `{N, D}` | Batch of `N` boards (Lesson 00) |
| $z \in \{0, 1\}$ | "`0` or `1`" | `z in [0, 1]` | Loss (`0`) or Win (`1`) |
| $p \in (0, 1)$ vs $[0, 1]$ | open vs closed range | `0 < p and p < 1` vs `<=` | Sigmoid output is `(0, 1)` |
| $\sum_{i=1}^K a_i$ | "sum over $i$" | `Enum.sum(list)` / `Nx.sum(t)` | Dot product, Softmax, Loss |
| $\prod_{i=1}^K a_i$ | "product over $i$" | `Enum.product(list)` | Probabilities (done via sum of logs!) |
| $\hat{y}$, $\tilde{x}$, $\mu$, $\sigma$ | pred, normalized, mean, std/sigmoid | `pred`, `(x-m)/s`, `Nx.mean`, `Nx.standard_deviation` | `StandardScaler`, `V(s)` (Lesson 01) |
| $\|v\|_2$ | "L2 norm / length" | `Nx.sqrt(Nx.sum(v * v))` | Unit vectors & MiniLM (Lessons 00, 03) |
| $a \cdot b$ | "dot product" | `Nx.dot(a, b)` / `sum(a_i * b_i)` | Linear scores, cosine, Attention |
| $A^T$ | "transpose of $A$" | `Nx.transpose(a)` | Swap rows & cols (Lesson 01) |
| $\arg\max_i f(i)$ | "*index* of the max" | `Nx.argmax(t)` / `Enum.max_by` | Best move index (not its score!) |
| $\min_b f(b)$ | "smallest *value*" | `Enum.min(vals)` | Worst-case opponent block (Lesson 04) |
| $P(A \mid B)$, $\mathbb{E}[X]$ | "prob of $A$ *given* $B$", average | `f(b)`, `Enum.sum(xs) / length(xs)` | `V(s)`, world averages (Lessons 04, 08) |
| $\frac{\partial L}{\partial w}$, $\nabla L$ | "slope w.r.t. $w$", all slopes | `Nx.Defn.value_and_grad/2` | Backpropagation (Lesson 02) |
| $\binom{n}{k}$ | "$n$ choose $k$" | Combinations (computed via `log_choose`) | Exact McNemar $p$-value (Lesson 09) |
| $\epsilon$, $\alpha$, $\beta$ | safety constant / hyperparam | `1.0e-7`, `ridge_alpha`, `awr_beta` | Numeric safety & tuning knobs |

---

## Core ML Glossary (Quick Reference)

- **Tensor:** An $N$-dimensional typed array stored in contiguous binary memory (`{256, 16, 122}` of `:f32` = 256 decisions × 16 candidate actions × 122 features).
- **Logit:** An unconstrained real number $z \in (-\infty, +\infty)$ representing log-odds before converting to a probability via `sigmoid(z)` (binary) or `softmax(z_1..z_K)` (multi-choice).
- **Value Function $V(s)$:** Predicts "given board state $s$, what is my probability of winning this game?" Returns a scalar in $(0, 1)$.
- **Policy Function $\pi(a \mid s)$:** Predicts a probability distribution over the $K$ legal actions $a_1, \dots, a_K$ available right now.
- **Loss Function:** A differentiable score measuring *how wrong* the model's prediction is (lower is better). Training = adjusting weights to minimize loss.
- **Gradient:** The vector of partial derivatives telling you which direction (and how far) to nudge each weight to reduce the loss.
- **Overfitting vs. Generalization:** Memorizing quirks of training examples (low training loss, high validation loss) vs. learning principles that hold on unseen games and unseen cards.
- **Data Leakage:** Accidentally giving the model information during training that won't exist at decision time (e.g., future board state, opponent's hidden hand, or same game in both train and val).
- **Distillation:** Training a fast small ("student") model to match the full soft probability distribution of a slow big ("teacher") model or search algorithm.
- **Determinization:** Sampling concrete guesses for hidden cards (opponent's hand, libraries) consistent with public knowledge so a deterministic rules engine can simulate forward.
- **OOD (Out-of-Distribution):** Evaluating on inputs from a genuinely different distribution than training (here, 85 Magic cards with `0%` overlap with all 19 training decks).

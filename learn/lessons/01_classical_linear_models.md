# Lesson 01 — Rung 1: Classical Linear Models (`ScholarBot`)

*Building a 3.7 KB bot that beats the hand-written heuristic using standardization, Logistic Regression, primal Ridge normal equations, and calibrated Softmax.*

**Code in `preme-ml`:**
- [`lib/preme_ml/scholar_bot.ex`](../../lib/preme_ml/scholar_bot.ex) — Rung 1 Value, Policy, and Binary (`noul`) models

**Exercise:** [`learn/exercises/lesson_01.ex`](../exercises/lesson_01.ex) (`mix preme_ml.learn --lesson 1`)

---

## 1. Why Start With Linear Models?

Before reaching for deep neural networks or Transformers, experienced ML engineers **always build a simple linear baseline first**. Why?

1. **Fast sanity check:** If a linear model can't beat random or a basic heuristic, your features or dataset pipeline probably have a bug (e.g., leakage or misaligned labels). A deep net will only hide the bug behind slow training runs.
2. **Interpretable & tiny:** A linear model has literally one weight per feature. `ScholarBot` serializes to **3.7 KB** and runs in **<1 ms** in pure Elixir with zero GPU or NIF contention across 16 BEAM cores.
3. **Surprisingly strong floor:** `Scholar-v2` immediately scored **`53.5%`** against `Heuristic` (`46–40–1`) and **`43.2%`** against cloud `Jev v18`!

```mermaid
flowchart LR
    DS["Dataset\n(Game-Split Replays)"] --> SC["StandardScaler\n(fit on TRAIN only!)"]
    SC -->|"state {N, 58}"| LR["Value: LogisticRegression\n(w1 - w0, b1 - b0 -> sigmoid)"]
    SC -->|"options {N, 122}"| PR["Policy: Primal Weighted Ridge\n(122x122 Nx.LinAlg.solve -> temp softmax)"]
    SC -->|"noul {N, 66}"| NR["Binary: Cholesky RidgeRegression\n(log-odds -> sigmoid)"]
    LR --> BUNDLE["3.7 KB .etf Bundle\nPure-Elixir dot_loop (<1 ms/dec)"]
    PR --> BUNDLE
    NR --> BUNDLE
```

---

## 2. Standardization (`StandardScaler`): Mean, Variance & Standard Deviation

Even after rough hand-scaling in `Features`, different features still have different centers and spreads. Look at two Magic bots that both average `50%` win rate across 4 matchups:
- Bot A: `[50%, 50%, 50%, 50%]` — rock steady!
- Bot B: `[100%, 100%, 0%, 0%]` — wildly swingy!

Same **mean** $\mu = \frac{1}{N}\sum x_i = 50\%$, totally different **spread**. To measure spread without positives and negatives canceling out, we square each deviation from the mean, average them (**variance** $\sigma^2$), and take the square root (**standard deviation** $\sigma$) to return to original units:

$$\sigma^2 = \frac{1}{N}\sum_{i=1}^N (x_i - \mu)^2, \qquad \sigma = \sqrt{\sigma^2}$$

(Bot A has $\sigma = 0\%$; Bot B has deviations `[+50, +50, -50, -50]`, $\sigma^2 = 2500$, $\sigma = 50\%$!)

**Standardization** (z-scoring) shifts every feature column $j$ to mean `0` and standard deviation `1`:

$$\tilde{x}_j = \frac{x_j - \mu_j}{\sigma_j}$$

```text
BEFORE StandardScaler (wildly different centers & scales):
  my_life:        0 ───────────────●───────── 20 ──────── 40   (mean ≈ 15, std ≈ 7)
  planeswalkers:  0 ● 1   2   3                                (mean ≈ 0.05, std ≈ 0.25)

AFTER StandardScaler (every feature speaks the same unit: "standard deviations from average"):
  my_life~:      -2σ ──── -1σ ──── 0 ──── +1σ ──── +2σ
  planeswalkers~: -2σ ──── -1σ ──── 0 ──── +1σ ──── +2σ
```

In `ScholarBot`:
```elixir
scaler = StandardScaler.fit(x_tr, axes: [0])
x_tr_s = StandardScaler.transform(scaler, x_tr)
```

Two critical rules every programmer must burn into muscle memory:
1. **Fit ONLY on training data!** Compute $\mu_j, \sigma_j$ from `x_tr`, then reuse those *exact same* $\mu_j, \sigma_j$ on `x_val` and live inference. Computing them on `train ++ val` leaks validation statistics; recomputing them at live inference time destroys calibration.
2. **Guard against zero variance (`safe_std/1`):** If a feature happens to be constant in training (e.g., no planeswalkers in a tiny test set), $\sigma_j = 0$, and dividing by zero produces `NaN` that poisons every downstream tensor! `ScholarBot` replaces $|\sigma_j| \le 10^{-6}$ with `1.0`.

---

## 3. Value Model: Logs, Odds, Logits & Sigmoid

Before we look at Logistic Regression, pause for 2 minutes on the **two math functions you will see in literally every lesson from here to Lesson 09**: **`exp(x)` ($e^x$)** and **`ln(x)` ($\ln x$, `:math.log/1`)** (exact undo buttons: `log(exp(x)) == x`, where $e \approx 2.71828$).

```text
  y = exp(x)  (ALWAYS strictly positive!)            y = ln(x)  (ONLY defined for x > 0!)
    y                                                   y
   20 ┤                        ● e^3 ≈ 20            +2 ┤               ╭───────  ln(7.4) = +2
      │                      ╱                       +1 ┤        ╭──────╯         ln(2.7) = +1
    7 ┤                  ● e^2 ≈ 7.4                  0 ┼───●────╯──────────────  ln(1.0) =  0
    3 ┤              ● e^1 ≈ 2.7                     -1 ┤  │                      ln(0.37) = -1
    1 ┼──────────●───╯  e^0 = 1                      -2 ┤ │                       ln(0.14) = -2
    0 ───●───●───┴─────────────── x                  -5 ┤│  (cliff -> -∞ as x->0) ln(0.01) = -4.6
        -3  -1   0   1   2   3                          0   1   2   4   6   8
```

Why is ML obsessed with $e^x$ and $\ln(x)$?
1. **Logs turn multiplication into addition:** $\ln(a \cdot b) = \ln(a) + \ln(b)$ and $\ln(a / b) = \ln(a) - \ln(b)$. Multiplying 500 small probabilities like `0.1^500` silently underflows `float64` to `0.0`, while summing `500 * ln(0.1) = -1151.3` stays exact!
2. **$e^x > 0$ ALWAYS:** Turns any arbitrary positive-or-negative neural score into a positive weight (and `exp(-1e9) = 0.0`, letting us erase padded slots cleanly in Lesson 02!).
3. **$\ln(x) \to -\infty$ as $x \to 0^+$:** Explains why `preme-ml` always clamps `max(p, 1.0e-7)` before calling `:math.log/1` and why LogLoss crushes confident wrongness!

### The 3-Step Ladder: Probability $\leftrightarrow$ Odds $\leftrightarrow$ Log-Odds (Logit)

We want to predict $P(\text{win} \mid s) \in (0, 1)$ from the 58-float board vector $x$. A linear dot product computes an unbounded score $z = w \cdot \tilde{x} + b \in (-\infty, +\infty)$ called a **logit** — which is literally just **$\ln(\text{odds})$**:

```text
  Probability p       Odds p/(1-p)       Logit z = ln(odds)      Intuition
  ─────────────       ────────────       ──────────────────      ─────────────────────────
     0.01               1 : 99                -4.60              Virtually lost
     0.12               1 : 7.4               -2.00              Big underdog
     0.27               1 : 2.7               -1.00              Behind
     0.50               1 : 1                  0.00              Dead even (coin flip!)
     0.73             2.7 : 1                 +1.00              Ahead
     0.88             7.4 : 1                 +2.00              Big favorite
     0.99              99 : 1                 +4.60              Virtually won
```

Because `logit(p) = ln(p / (1 - p))`, solving back for `p` gives the **sigmoid** (logistic) function — the exact inverse of `logit` (`sigmoid(logit(p)) == p`)!

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

```text
  P(win) = σ(z)
  1.00 ┤                             ╭──────────  σ(+4) = 0.98
       │                         ╭───╯            σ(+2) = 0.88
  0.75 ┤                      ╭──╯                σ(+1) = 0.73
       │                    ╭─╯
  0.50 ┼────────────────────●───────────────────  σ( 0) = 0.50 (dead even)
       │                  ╭─╯
  0.25 ┤                ╭─╯                       σ(-1) = 0.27
       │            ╭───╯                         σ(-2) = 0.12
  0.00 ┼────────────╯───────────────────────────  σ(-4) = 0.02
      -6    -4    -2        0        +2    +4    +6   logit z = w·x + b
```

Notice why ML models love logit space: neural outputs can be *any* real number (no clamping at 0/1), flipping win $\leftrightarrow$ loss simply flips the sign (`+2.0` vs `-2.0`), and adding `+1.0` to a logit multiplies your win odds by $e \approx 2.718$! That is why `ScholarBot`, `AxonBot`, and `IsmctsBot` do almost all combining in **logit space**.

### How Do We Measure Value Model Quality?

`ScholarBot` logs three metrics on held-out validation games (`binary_metrics/1`):

1. **Accuracy:** Fraction of states where `(p >= 0.5)` matches `y`. Easy to understand (`72.68%` for `Scholar-v2`), but **blind to confidence** — predicting `0.51` and `0.99` on a won board get identical accuracy!
2. **Brier Score:** Mean squared error of probabilities:
   $$\text{Brier} = \frac{1}{N}\sum_{i=1}^N (p_i - y_i)^2$$
   Always predicting `0.50` gives `0.25`. Lower is better (`0.1938` for `Scholar-v2`, down to `0.1330` for `EntityBot-Mega-L`).
3. **LogLoss (Binary Cross-Entropy / BCE):**
   $$\text{LogLoss} = -\frac{1}{N}\sum_{i=1}^N \Big[ y_i \ln(p_i) + (1 - y_i) \ln(1 - p_i) \Big]$$
   Always predicting `0.50` gives $\ln(2) \approx 0.6931$. Confidently wrong predictions (`p = 0.99` when `y = 0`) get **heavily punished** (`-\ln(0.01) = 4.605`), forcing the model to output honest, well-calibrated probabilities!

```text
  Penalty when true outcome is y = 1:
  Loss
  4.6 ┤ ●  p=0.01 -> LogLoss = 4.61 (crushed for confident wrongness!)
      │ │
  3.0 ┤ │
      │ ╲
  1.5 ┤  ╲
      │   ╰─●  p=0.50 -> LogLoss = 0.69 (neutral coin flip)
  0.5 ┤      ╰───●  p=0.80 -> LogLoss = 0.22
  0.0 ┼──────────────────────●───  p=0.99 -> LogLoss = 0.01
      0.0   0.25   0.50   0.75  1.0   predicted P(win)
```

Why does calibration matter so much in `preme-ml`? Because in Rung 4–6, tree search compares `V(state_after_move_A)` vs `V(state_after_move_B)`. An overconfident model that says `0.99` for everything breaks search completely; a well-calibrated model with low LogLoss (`0.4049`) makes search surgical.

### Wait — Why Does `Scholar.Linear.LogisticRegression` Have Two Columns?

Look at lines 155–158 of [`lib/preme_ml/scholar_bot.ex`](../../lib/preme_ml/scholar_bot.ex):

```elixir
model = LogisticRegression.fit(x_tr_s, y_tr, num_classes: 2, max_iterations: max_iter)

# Extract binary logit weights: w_1 - w_0, b_1 - b_0
coeffs = model.coefficients
biases = model.bias
w = Nx.subtract(coeffs[[.., 1]], coeffs[[.., 0]]) |> Nx.to_flat_list()
b = Nx.subtract(biases[1], biases[0]) |> Nx.to_number()
```

Scholar's `LogisticRegression` uses multinomial (2-class softmax) weights `w_0` (loss) and `w_1` (win). For 2 classes, softmax reduces to sigmoid on the **difference**:

$$\frac{e^{z_1}}{e^{z_0} + e^{z_1}} = \frac{1}{1 + e^{-(z_1 - z_0)}} = \sigma\big((w_1 - w_0)\cdot \tilde{x} + (b_1 - b_0)\big)$$

Collapsing it to a single 58-float weight list lets inference run in a tiny tail-recursive Elixir dot product (`dot_loop/5`) in microseconds with zero tensor overhead!

---

## 4. Policy Model: Turning Ranking Into Closed-Form Ridge Regression

Now look at the Policy head. At a decision, the bot faces $K$ legal options (say $K = 4$), and our teacher (`Jev` / `Gemini`) gave us a probability distribution:
```elixir
probs = [0.70, 0.20, 0.08, 0.02]
```

How do you train a *linear* model to score each option $a_i$ (represented by its 122-float vector $x_i$) so that applying **Softmax** reproduces `probs`?

### Softmax: Converting $K$ Logits Into Probabilities

Given raw option scores (logits) $z_1, \dots, z_K$ and a positive **temperature** $T > 0$:

$$\text{softmax}(z)_i = \frac{e^{z_i / T}}{\sum_{j=1}^K e^{z_j / T}}$$

- **Numerical stability trick:** If $z_1 = 500$, `:math.exp(500)` overflows `float64`! Because multiplying numerator and denominator by $e^{-m}$ cancels out, you ALWAYS subtract $m = \max_j z_j$ first:
  $$\text{softmax}(z)_i = \frac{e^{z_i - m}}{\sum_j e^{z_j - m}}$$
- **Temperature $T$:**
  - $T < 1$ **sharpens** the distribution (more greedy/confident).
  - $T > 1$ **softens** it (more uniform/exploratory).
  - $T = 1$ leaves logits unchanged.

```text
Effect of Softmax Temperature on identical logits = [2.0, 1.0, 0.0]:

  T = 0.5 (Sharp / Greedy)       T = 1.0 (Standard)            T = 2.0 (Soft / Exploratory)
  opt 0: ████████████████ 0.84   opt 0: █████████████ 0.67     opt 0: ██████████ 0.51
  opt 1: ██▍              0.11   opt 1: ████▊         0.24     opt 1: ██████▏    0.31
  opt 2: ▎                0.02   opt 2: █▊            0.09     opt 2: ███▋       0.19
```

### Centered Log-Odds Distillation

Notice that Softmax is **shift-invariant**: adding any constant $c$ to every logit in a decision produces the exact same probabilities! Therefore, the natural regression target for option $i$ with teacher probability $p_i$ is its **centered log-probability**:

$$y_i = \ln(p_i + \epsilon) - \frac{1}{K}\sum_{j=1}^K \ln(p_j + \epsilon)$$

where $\epsilon = 0.01$ prevents $\ln(0) = -\infty$.

Look at our example `probs = [0.70, 0.20, 0.08, 0.02]`:
- $\ln(p_i + 0.01) \approx [-0.34, -1.56, -2.41, -3.51]$, mean $\approx -1.95$
- Centered targets $y_i \approx [+1.61, +0.39, -0.45, -1.55]$

Notice they sum to `0`! Good moves get positive targets; bad moves get negative targets.

### Ridge Regression ($L_2$ Regularization) & the Primal Normal Equations

We want weights $w \in \mathbb{R}^{122}$ minimizing weighted squared error PLUS a penalty on large weights:

$$\min_w \sum_{i=1}^N s_i (w \cdot \tilde{x}_i - y_i)^2 + \alpha \|w\|_2^2$$

Why add $\alpha \|w\|_2^2$ (**$L_2$ / Ridge regularization**, with `ridge_alpha = 50.0`)?
1. **Prevents overfitting:** Keeps correlated features (like `creatures` and `power`) from exploding into `+10000` and `-10000` weights that cancel on train data and blow up on validation data.
2. **Guarantees invertibility:** Even if two columns are identical (singular $X^T W X$), adding $\alpha I$ makes $(X^T W X + \alpha I)$ strictly positive-definite and numerically rock-solid to solve!

### Matrix Helpers Used Here: Transpose ($A^T$), Identity ($I$) & Solving $A w = b$

Three tiny matrix concepts make the Ridge code below completely transparent:
- **Transpose ($X^T$, `Nx.transpose(x)`):** Flips rows into columns (`{N, D} -> {D, N}`). By Lesson 00's Shape Rule, `X^T × X` is `{122, 200_000} × {200_000, 122} -> {122, 122}` — summing away all 200,000 rows into a tiny `122 × 122` feature-correlation grid!
- **Identity Matrix ($I$, `Nx.eye(d)`):** `1.0` on the diagonal and `0.0` elsewhere — the matrix equivalent of multiplying by `1` ($I \cdot v = v$).
- **Linear Solve (`Nx.LinAlg.solve(a, b)`):** The matrix equivalent of solving $5 w = 15 \Rightarrow w = 15 / 5$. Adding $\alpha I$ to the diagonal guarantees we never "divide by zero" even if two features are duplicates!

And look at the **big algorithmic trick** in [`lib/preme_ml/scholar_bot.ex`](../../lib/preme_ml/scholar_bot.ex) lines 199–207:

```elixir
# Primal D x D weighted Ridge normal equations: (X^T W X + alpha*I) w = X^T W y
# Exact closed-form Ridge solution in O(N * D^2) instead of O(N^2) dual kernel!
d = elem(Nx.shape(x_tr_s), 1)
y_mean = Nx.divide(Nx.sum(Nx.multiply(sw, y_tr)), Nx.sum(sw))
y_c = Nx.subtract(y_tr, y_mean)
xw = Nx.multiply(x_tr_s, Nx.new_axis(sw, 1))
xtx = Nx.dot(Nx.transpose(x_tr_s), xw)
reg = Nx.multiply(Nx.eye(d, type: :f32), ridge_alpha * 1.0)
xty = Nx.dot(Nx.transpose(xw), y_c)
w_t = Nx.LinAlg.solve(Nx.add(xtx, reg), xty)
```

Think about the complexity as a systems engineer!
- $N \approx 200{,}000$ option rows, $D = 122$ features.
- A naive dual solver builds an $N \times N$ matrix ($200{,}000^2 \times 4\text{ bytes} = 160\text{ GB}$ — instant OOM!).
- Setting the gradient of the Ridge loss to zero gives the **primal normal equations**:
  $$(X^T W X + \alpha I) w = X^T W y$$
- $X^T W X$ is just a tiny **`122 × 122`** matrix (~60 KB)! `Nx.LinAlg.solve/2` solves it **exactly** in milliseconds — no iterative gradient descent needed!

```text
  PRIMAL (used in ScholarBot):                   DUAL (naive kernel):
  ┌─────┐                                        ┌──────────────────────────────┐
  │122 ×│  122 × 122 = 60 KB                     │                              │
  │ 122 │  O(N · D²) -> milliseconds!            │   200,000 × 200,000          │
  └─────┘                                        │   = 160 GB RAM -> BOOM!      │
                                                 │   O(N³) solve                │
                                                 └──────────────────────────────┘
```

### Winner-Weighting (`sw`)

Notice each row carries sample weight `w = if dec.won?, do: 1.25, else: 0.85`. Even strong teachers make mistakes in games they lose. Up-weighting decisions from winning seats subtly biases the linear policy toward winning plays without throwing away half our data.

---

## 5. Information Theory in 3 Minutes: Surprise, Entropy, Cross-Entropy & KL Divergence

After fitting $w$, `ScholarBot` sweeps candidate softmax temperatures `[0.5, 0.75, 1.0, 1.25, 1.5, 2.0]` on the validation set and picks the one minimizing **KL Divergence**. One 4-step chain of definitions makes **every loss function and metric in `preme-ml`** click permanently:

1. **Surprise of an event with probability $p$:** $\text{Surprise}(p) = -\ln(p)$.
   - Certain event (`p = 1.0`): `-ln(1.0) = 0.0` (zero surprise).
   - Fair coin (`p = 0.5`): `-ln(0.5) = 0.693 nats` (= `1 bit` in base 2!).
   - Opponent top-decks their exact 1-of `Wrath of God` (`p = 0.02`): `-ln(0.02) = 3.91 nats`!
2. **Entropy $H(P)$ = average surprise (uncertainty) of distribution $P$:**
   $$H(P) = -\sum_{i=1}^K p_i \ln(p_i)$$
   - Forced move `[1.0, 0.0, 0.0, 0.0]` $\implies H(P) = 0.0$ (zero uncertainty).
   - 4-way toss-up `[0.25, 0.25, 0.25, 0.25]` $\implies H(P) = \ln(4) = 1.386$ (maximum uncertainty!).
3. **Cross-Entropy $H(P, Q)$ = average surprise when reality follows teacher $P$ but your bot predicts $Q$:**
   $$H(P, Q) = -\sum_{i=1}^K p_i \ln(q_i)$$
   *(This is the exact loss minimized by `AxonBot`, `BumblebeeBot`, `EntityBot`, and `PureRl` — and for 2 classes $P=[y, 1-y]$, it IS Binary Cross-Entropy / LogLoss!)*
4. **KL Divergence $D_{\text{KL}}(P \| Q)$ = wasted *extra* surprise above the teacher's unavoidable entropy:**
   $$D_{\text{KL}}(P \,\|\, Q) = H(P, Q) - H(P) = \sum_{i=1}^K p_i \ln\!\left(\frac{p_i}{q_i}\right) \ge 0$$

```text
  Cross-Entropy H(P, Q)  =  [■■■■■■■■■■■ Irreducible Teacher Entropy H(P) ■■■■■■■■■■■][▓▓▓ KL(P||Q) ▓▓▓]
                            └────────────────── Fixed for dataset! ──────────────────┘└── Model Error! ──┘
                                                                                       (0.0 iff Q == P!)
```

Two practical takeaways from that single bar:
- **Training equivalence:** Because $H(P)$ is fixed by the teacher dataset, minimizing Cross-Entropy during training is **mathematically identical** to minimizing KL Divergence — and reporting KL gives a crisp zero-baseline (`0.1989` for `Scholar-v2`, dropping all the way to `0.0836` for `EntityBot-Mega-M`!).
- **Order matters (asymmetry!):** $D_{\text{KL}}(P \| Q) \neq D_{\text{KL}}(Q \| P)$. Putting teacher $P$ first forces our student $Q$ to put non-zero probability on *every* move the teacher plays (if $p_i > 0$ and $q_i \to 0$, KL shoots to $+\infty$).

### Why Linear Models Hit a Ceiling

`Scholar-v2` beat `Heuristic` (`53.5%`), proving the pipeline worked. But look at its validation numbers:
- Value Accuracy: `72.68%` (Brier `0.1938`)
- Policy Top-1 Match: `60.99%` (KL `0.1989`)

Why can't a linear model climb higher? Because Magic is full of **nonlinear interactions**:
- *"Untapped mana = 2"* is worthless on its own — unless *"I have an instant in hand"* AND *"opponent has a spell on the stack."*
- A linear model can only add `w_mana * mana + w_instant * instant + w_stack * stack`. It can **never** compute `mana AND instant AND stack` (the classic XOR / multiplicative interaction problem).

```text
  The Linear Boundary Wall (e.g., "Hold Counterspell?" = Instant XOR/AND Open Mana):

  Instant in Hand?
    1 │   ❌ (tapped out)             ✅ (CAN COUNTER!)
      │                        ╱
      │                      ╱  <-- A single straight line CANNOT separate
      │                    ╱        nonlinear interaction regions like XOR!
    0 │   ❌ (no instant) ╱           ❌ (empty hand, wasted open mana)
      └──────────────────────────────────────────────────────
          0                           1   Untapped Blue Mana?
```

To learn those interactions automatically, we climb to **Rung 2: Deep Neural Networks**.

---

## 6. Concept Check

**Q1.** You fit `StandardScaler` on the combined `train ++ val` dataset before splitting into `train` and `val`. Why is this considered data leakage, and how big an error is it?

<details>
<summary>Answer & Explanation</summary>

Information about the validation distribution (its mean and spread) leaks into the training preprocessing step. While milder than beat-level or temporal leakage, it violates the strict rule that validation data simulates future unseen data you do not possess at training time. Always fit scalers on `train` only, then call `transform` on `val` and live inference.

</details>

**Q2.** Suppose `logits = [1000.0, 1001.0, 999.0]`. What happens if you run a naive `:math.exp(z)` softmax vs. the max-shifted softmax?

<details>
<summary>Answer & Explanation</summary>

In IEEE-754 64-bit floats, `exp(x)` overflows above `~709.78`, raising `ArithmeticError` (in Erlang/Elixir) or producing `Inf / Inf = NaN` (in `Nx` `:f32`, which overflows above `~88.7`!). Subtracting `m = 1001.0` first shifts logits to `[-1.0, 0.0, -2.0]`, giving exact, overflow-free probabilities `[0.2447, 0.6652, 0.0900]`.

</details>

**Q3.** A Value model predicts `0.95` on 100 games, and wins 70 of them. Another Value model predicts `0.70` on the same 100 games, and wins 70 of them. Compare their **Accuracy**, **Brier Score**, and **LogLoss**.

<details>
<summary>Answer & Explanation</summary>

- **Accuracy:** Identical (`70%` for both, since both are `>= 0.5`).
- **Brier Score:** Model 1 gets $0.70(0.05)^2 + 0.30(0.95)^2 = 0.2725$ (worse than always guessing `0.50`!). Model 2 gets $0.70(0.30)^2 + 0.30(0.70)^2 = 0.2100$.
- **LogLoss:** Model 1 gets $-(0.70 \ln 0.95 + 0.30 \ln 0.05) = 0.935$ (terrible!). Model 2 gets $-(0.70 \ln 0.70 + 0.30 \ln 0.30) = 0.611$.
Accuracy hides catastrophic overconfidence; Brier and LogLoss expose it immediately.

</details>

**Q4.** In `ScholarBot.train_policy/3`, what happens if you set `ridge_alpha = 0.0` when two features are perfectly collinear (e.g., feature 2 = `2 * feature 1`)?

<details>
<summary>Answer & Explanation</summary>

The matrix $X^T W X$ becomes singular (determinant `0`, rank-deficient), so `Nx.LinAlg.solve/2` fails or produces wildly unstable `NaN`/`1e7` weights. Adding `alpha * I` adds `alpha` to every eigenvalue, guaranteeing the matrix is invertible and shrinking noisy weights toward zero.

</details>

---

## 7. Hands-On Exercise

Open [`learn/exercises/lesson_01.ex`](../exercises/lesson_01.ex) and implement the exact mathematical engine behind `ScholarBot` (including logs, logits, and information theory):

1. `fit_scaler/1` & `transform_scaler/2` — Fit column-wise mean and zero-variance-safe standard deviation on an `{n, d}` `Nx.Tensor`, then standardize any tensor using those fitted statistics.
2. `prob_to_logit/1`, `sigmoid/1`, `log_product/1` & `binary_metrics/1` — Verify `prob_to_logit` and `sigmoid` are exact inverses, multiply 500 small probabilities safely in log space without `float64` underflow, and compute Accuracy, Brier Score, and LogLoss.
3. `solve_weighted_ridge/4` — Implement the **primal $D \times D$ weighted Ridge normal equations** $(X^T W X + \alpha I) w = X^T W y_c$ directly in `Nx` using `Nx.LinAlg.solve/2` (returning `{weights, intercept}`).
4. `centered_log_odds/2`, `softmax/2`, `info_metrics/2`, and `kl_divergence/2` — Build centered log-odds distillation targets, max-shifted temperature-scaled softmax, and verify the exact identity `CrossEntropy(P, Q) == Entropy(P) + KL(P || Q)`.

Run the automated verifier:

```sh
mix preme_ml.learn --lesson 1
```

When all tests pass, continue to **[Lesson 02 — Rung 2: Neural Networks & Set-Context](02_neural_networks_and_sets.md)**.

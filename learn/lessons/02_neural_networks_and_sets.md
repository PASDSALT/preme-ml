# Lesson 02 — Rung 2: Neural Networks, Residual Blocks & Set-Context (`AxonBot`)

*Climbing from 53.5% to 58.6% vs. Heuristic by replacing closed-form linear models with deep nonlinear networks, automatic differentiation, AdamW, and masked cross-option pooling.*

**Code in `preme-ml`:**
- [`lib/preme_ml/axon_bot.ex`](../../lib/preme_ml/axon_bot.ex) — Residual Value Network, Set-Context Policy Network, Binary (`noul`) MLP, EXLA training loops, and portable serialization

**Exercise:** [`learn/exercises/lesson_02.ex`](../exercises/lesson_02.ex) (`mix preme_ml.learn --lesson 2`)

---

## 1. Why Linear Models Plateau — and How Neural Networks Fix It

A linear model computes $y = W x + b$. What if you stack two linear layers together, $W_2 (W_1 x + b_1) + b_2$? By basic algebra, that collapses right back to a single matrix multiply $(W_2 W_1) x + (W_2 b_1 + b_2)$ — still linear!

To escape linearity, you put a simple **nonlinear activation function** between matrix multiplies:

$$h = \text{act}(W_1 x + b_1), \qquad \hat{y} = W_2 h + b_2$$

Think of each row of $W_1$ as a **learned feature detector** ("am I at low life while opponent has flyers?"), and `act` as a smooth switch that turns that detector on or off. By composing layers, a neural network automatically discovers the higher-order interactions that `ScholarBot` could never represent.

### The Core Building Blocks in `AxonBot`

Open `build_value_model/1` in [`lib/preme_ml/axon_bot.ex`](../../lib/preme_ml/axon_bot.ex):

```mermaid
flowchart TD
    IN["Input x {B, 58}"] --> D0["Dense(192) -> LayerNorm -> SiLU"]
    D0 --> H0["h0 {B, 192}"]
    H0 -->|"Residual Path f(h0)"| D1["Dense(192) -> LayerNorm -> SiLU\nDense(192) -> LayerNorm"]
    H0 -->|"Skip Highway (+1 gradient!)"| ADD(("+ Add"))
    D1 --> ADD
    ADD --> TAIL["SiLU -> Dense(96) -> LayerNorm -> SiLU -> Dense(1)"]
    TAIL --> OUT["Value Logit {B, 1}"]
```

```elixir
def build_value_model(in_dim \\ Features.state_dim()) do
  inp = Axon.input("x", shape: {nil, in_dim})

  h0 =
    inp
    |> Axon.dense(192)
    |> Axon.layer_norm()
    |> Axon.activation(:silu)

  h1 =
    h0
    |> Axon.dense(192)
    |> Axon.layer_norm()
    |> Axon.activation(:silu)
    |> Axon.dense(192)
    |> Axon.layer_norm()

  Axon.add(h0, h1)
  |> Axon.activation(:silu)
  |> Axon.dense(96)
  |> Axon.layer_norm()
  |> Axon.activation(:silu)
  |> Axon.dense(1)
end
```

Notice how an `Axon` model is just a **pure Elixir data structure** (a DAG of nodes) — no hidden mutable weights! Let's unpack every line:

1. **`shape: {nil, in_dim}`:** `nil` means "any batch size `B`." Every layer broadcasts across the batch axis `0`.
2. **`Axon.dense(192)`:** A learned affine transform $x W + b$, projecting each example into a 192-dimensional hidden vector.
3. **`Axon.layer_norm()` (Layer Normalization):** Just like `StandardScaler` standardized input features across the dataset, `LayerNorm` standardizes each example's 192 hidden activations to mean `0`, variance `1` (plus learned scale $\gamma$ and shift $\beta$). It keeps intermediate numbers from drifting or exploding during training and works identically for batch size `1` at inference time!
4. **`Axon.activation(:silu)` (SiLU / Swish):** $\text{SiLU}(x) = x \cdot \sigma(x)$. Unlike classic `ReLU` ($\max(0, x)$), which has a hard dead zone for $x < 0$, `SiLU` is smooth everywhere with a gentle negative dip — modern default for ResNets and Transformers.
5. **`Axon.add(h0, h1)` (Residual / Skip Connection):**
   Instead of forcing two dense layers to learn the whole transformation $H(x)$ from scratch, a **residual block** learns the *delta* $f(x)$ added onto the input:
   $$\text{out} = h_0 + f(h_0)$$
   Why is this one of the most important inventions in deep learning? Because during backpropagation, the derivative of $h_0 + f(h_0)$ with respect to $h_0$ is **$1 + f'(h_0)$**. That "$+1$" is a **gradient highway** — even in deep networks, error signals flow straight back to early layers without shrinking to zero (vanishing gradients).

---

## 2. Calculus & Gradients in 5 Minutes: How Training Actually Works

Unlike Ridge Regression, a deep neural network has **no closed-form matrix inverse**. Instead, we minimize loss iteratively by **mini-batch gradient descent**.

Forget school calculus and integration tables — deep learning needs **one single idea from calculus**:

> **Derivative = Slope = Sensitivity:** *"If I wiggle weight `w` by a tiny `+h`, how much does `loss` change per unit of `w`?"*

$$\text{slope} = \frac{dL}{dw} \approx \frac{L(w + h) - L(w - h)}{2h}$$

```text
  Loss L(w) = (w - 3)^2

  16 ┤ ●                                          ●
     │  ╲                                        ╱
   9 ┤   ●  w=0: slope = -6                     ●  w=6: slope = +6
     │    ╲  (loss DROPS as w grows             ╱   (loss GROWS as w grows
   4 ┤     ●  -> step RIGHT: w - lr*(-6)!)     ●     -> step LEFT: w - lr*(+6)!)
     │      ╲                                 ╱
   1 ┤       ●                               ●
   0 ┼──────────●───────────────────────────●───
    -1   0   1   2   3 (bottom: slope = 0!)  4   5   6   weight w
```

- Negative slope (`-6`) $\implies$ increasing `w` lowers loss, so **subtracting** `lr * slope` moves `w` **right** (`+`).
- Positive slope (`+6`) $\implies$ increasing `w` raises loss, so **subtracting** `lr * slope` moves `w` **left** (`-`).
- For a neural network with a million weights, the **Gradient ($\nabla L$)** is simply a map with the **exact same structure as `params`** holding one slope $\frac{\partial L}{\partial w_i}$ per weight!

### Why Not Finite Differences? Enter the Chain Rule (= Backpropagation!)

Wiggling 1.5 million weights one-by-one would take 3,000,000 forward passes per step! Instead, `Nx.Defn.value_and_grad/2` uses the **Chain Rule** — which is literally **gear ratios** — computing ALL 1.5 million exact slopes in **1 forward pass + 1 backward pass**:

```mermaid
flowchart LR
    W["Knob w"] -->|"gear ratio: da/dw = 2"| A["Intermediate a = 2*w"]
    A -->|"gear ratio: dL/da = 3"| L["Loss L = 3*a"]
    L -.->|"Backward pass multiplies ratios:\ndL/dw = (dL/da) * (da/dw) = 3 * 2 = 6"| W
```

*(Bonus: That's ALSO why the **skip connection** `out = h0 + f(h0)` above is magic — in a 10-layer stack without skip connections, multiplying ten `0.5` gear ratios shrinks gradients to `0.5^10 = 0.00097` (vanishing gradients!). With `out = h0 + f(h0)`, the derivative is `1 + f'(h0)` — that `+1` keeps the gradient alive all the way back to Layer 1!)*

### Learning Rate (`lr`) Intuition

```text
  Too small (lr = 1e-6)        Just right (lr = 1e-3)         Too large (lr = 1.0)
  ●                            ●                              ●───────────────────▶ ● (overshoots!)
   ●                            ╲                              ╲                 ╱
    ●  (crawls forever!)         ●                              ╲               ╱
     ●                            ╲                              ●             ╱  (bounces higher
      ╲      ╱                     ╲      ╱                       ╲           ╱    -> explodes to NaN!)
       ╰────╯                       ╰──●─╯                         ╰─────────╯
```

### Inside `AxonBot`'s Training Step (`EXLA.jit`)

Look at `step_fn` inside `AxonBot.train_value/4`:

```mermaid
flowchart LR
    subgraph JIT["EXLA.jit / Nx.Defn.jit (Single Fused Kernel)"]
        direction LR
        IN["(params, opt_st, xb, yb)"] --> FWD["Forward Pass\nlogits = pred_fn.(p, xb)"]
        FWD --> LOSS["Loss\nbce_with_logits(logits, yb)"]
        LOSS -->|"value_and_grad\n(Reverse-Mode Autodiff)"| GRAD["grads\n(same tree as params)"]
        GRAD --> OPT["Polaris AdamW\nMomentum + Adaptive LR + Decay"]
        OPT --> UPD["apply_updates\n(new_params, new_opt_st, loss)"]
    end
```

```elixir
step_fn =
  EXLA.jit(fn params, opt_st, xb, yb ->
    {loss, grads} =
      Nx.Defn.value_and_grad(params, fn p ->
        logits = pred_fn.(p, xb)
        bce_with_logits(logits, yb)
      end)

    {updates, new_opt_st} = opt_update.(grads, opt_st, params)
    {Polaris.Updates.apply_updates(updates, params), new_opt_st, loss}
  end)
```

Read those 10 lines — **this is the heartbeat of all modern deep learning!**

1. **`{init_fn, pred_fn} = Axon.build(model, compiler: EXLA)`:** Compiles the pure `Axon` DAG into two pure functions:
   - `init_fn.(sample_input, Axon.ModelState.empty())` -> creates randomly initialized `params` (a nested map of tensors matching every dense/layer_norm layer).
   - `pred_fn.(params, x)` -> runs the forward pass.
2. **Forward pass + `bce_with_logits(logits, yb)`:**
   Notice we pass **raw logits** (not sigmoids!) into `bce_with_logits`:
   ```elixir
   defnp bce_with_logits(logits, targets) do
     # Numerically stable BCE with logits: max(z, 0) - z*y + log(1 + exp(-|z|))
     pos = Nx.max(logits, 0.0)
     loss = pos - logits * targets + Nx.log1p(Nx.exp(-Nx.abs(logits)))
     Nx.mean(loss)
   end
   ```
   **Why not compute `p = sigmoid(z)` and then `-y * log(p)`?** Because if `z = -50`, `sigmoid(-50)` underflows to `0.0` in `:f32`, and `log(0.0) = -Inf` -> `NaN` gradient! Using `max(z, 0) - z*y + log1p(exp(-|z|))` is algebraically identical to BCE on `sigmoid(z)`, yet `-|z|` is **always $\le 0$**, so `exp(-|z|) <= 1.0` can *never* overflow or underflow!
3. **Automatic Differentiation (`Nx.Defn.value_and_grad/2`):**
   Computes both the scalar `loss` AND `grads` — a nested map with the **exact same tree structure as `params`**, where every float is $\frac{\partial \text{loss}}{\partial w}$. Under the hood, `Nx` applies the chain rule backwards through the traced `defn` graph (reverse-mode autodiff = **backpropagation**).
   > **`Nx.Defn` gotcha for Elixir programmers:** Notice why `xb` and `yb` are passed as *arguments* to `EXLA.jit` / `Nx.Defn.jit` rather than captured as closures from outside `value_and_grad`! Inside `value_and_grad`, `p` is a symbolic `Nx.Defn.Expr` trace — mixing it with a concrete `EXLA.Backend` tensor captured in a closure raises `Nx.Defn.IncompatibleBackendsError`. Always pass every input tensor as an argument to `Nx.Defn.jit` (or `defn`)!
4. **Optimizer (`Polaris.Optimizers.adamw`):**
   Naive gradient descent updates `w <- w - lr * grad`. **AdamW** improves it in three ways:
   - **Momentum (1st moment $m$):** Exponential moving average of past gradients — smooths out noisy mini-batches like a heavy ball rolling downhill.
   - **Adaptive step sizes (2nd moment $v$):** Scales each parameter's step by $1/\sqrt{v + \epsilon}$, so rare features get larger updates and frequent features don't oscillate.
   - **Decoupled Weight Decay (`decay: 3.0e-3`):** Shrinks weights slightly toward zero every step ($w \leftarrow (1 - \lambda)w$), the neural-network cousin of Ridge's $L_2$ regularization!
5. **Epoch loop + Early Stopping (`best_params`):**
   Each **epoch** shuffles all training examples, slices them into **mini-batches** of size `bs = 256`, and calls the JIT-compiled `step_fn`. After every epoch, we score the untouched validation set and keep whichever `params` achieved the lowest validation LogLoss (or KL). If later epochs begin memorizing training noise and validation loss ticks upward, we automatically keep the earlier checkpoint!

```text
  Loss
  0.65 ┤ ╲
       │  ╲  val loss (unseen games)
  0.55 ┤   ╲        ╭───────╮  <-- Overfitting! Train keeps dropping,
       │    ╲    ╭──●       ╰──    val climbs. Keep best_params at ●!
  0.45 ┤     ╲──╯   ▲ best_params
       │       ╲────┴──────────────  train loss (keeps falling)
  0.35 ┤
       └───────────────────────────────────────────────
         1    3    5    7    9   11   13   15   Epoch
```

---

## 3. Variable-Length Sets, Padding & Masking

Now we hit a genuinely interesting systems/ML design problem in Magic:

On Turn 1, you might have `2` legal options (`Play Mountain`, `Pass`). On Turn 6, you might have `11` legal options (`Cast ...`, `Activate ...`, `Pass`).

Remember from Lesson 00: XLA requires **fixed-shape tensors** to batch 256 decisions together and avoid recompiling! So how do we represent a batch of 256 decisions where each decision has a different number of legal moves $K_i \in [2, 16]$?

**Answer: Static Padding + a Binary Mask (`mask`)!**

```
Decision with K = 3 real options (padded to max_k = 6):

  Slot:    0       1       2       3       4       5
  x:    [opt_0] [opt_1] [opt_2] [0..0]  [0..0]  [0..0]   shape {B, max_k, D}
  mask:   1.0     1.0     1.0     0.0     0.0     0.0    shape {B, max_k}
  probs:  0.70    0.20    0.10    0.00    0.00    0.00   shape {B, max_k}
```

### The `-1.0e9` Masking Pattern (You Will See This Everywhere!)

Suppose our network produces raw logits `[1.2, 0.5, -0.3, 0.0, 0.0, 0.0]` for those 6 slots.

```text
Raw logits:    [  1.2,   0.5,  -0.3,    0.0,    0.0,    0.0 ]   (slots 3-5 are FAKE padding!)
Mask:          [  1.0,   1.0,   1.0,    0.0,    0.0,    0.0 ]

❌ Unmasked softmax (exp(0.0) = 1.0!):
   probs:      [ 0.38,  0.19,  0.09,   0.11,   0.11,   0.11 ]   <-- 34% stolen by fake slots!

✅ Masked with -1.0e9 before softmax (exp(-1e9) = 0.0!):
   masked:     [  1.2,   0.5,  -0.3,  -1e9,   -1e9,   -1e9  ]
   probs:      [ 0.58,  0.29,  0.13,   0.00,   0.00,   0.00 ]   <-- 100% on real legal moves!
```

**Bug alert!** What happens if you run `softmax` on those logits directly?
Slots 3, 4, and 5 have logit `0.0`, and $e^0 = 1.0$! Those fake padding slots would steal ~40% of your probability mass!

**The universal fix:** Before `softmax` or `reduce_max`, replace every masked-out position (`mask <= 0.5`) with **`-1.0e9`** (a huge negative number — safer than `-Inf`, which can create `0 * (-Inf) = NaN` in backward passes!):

```elixir
masked_logits = Nx.select(mask > 0.5, logits, -1.0e9)
```

Because $e^{-10^9} = 0.0$, fake padding slots get **exactly `0.0` probability** and contribute **zero gradient** to the loss!

---

## 4. Set-Context Pooling: Letting Options Compare Against Each Other

In `ScholarBot` (Rung 1), each candidate option was scored in isolation (except for 16 hand-crafted mean-delta floats). What if the neural network could let all $K$ competing options **talk to each other** in learned 128-dim latent space before deciding which one wins?

Look at `set_context_concat/3` in [`lib/preme_ml/axon_bot.ex`](../../lib/preme_ml/axon_bot.ex):

```mermaid
flowchart TD
    H["Encoded Options h {B, K, 128}"] --> SELF["Own Vector: h_i {B, K, 128}"]
    H --> MEAN["Masked Mean across K\ndiff = h_i - mean_h {B, K, 128}"]
    H --> MAX["Masked Max across K (-1e9 pad!)\nb_max = max_h {B, K, 128}"]
    M["Binary Mask {B, K}"] --> MEAN
    M --> MAX
    SELF --> CAT["Concatenate along axis -1 -> {B, K, 384}"]
    MEAN --> CAT
    MAX --> CAT
    CAT --> MLP["Dense(128) -> Dense(64) -> Dense(1) -> Logits {B, K}"]
```

```elixir
defnp set_context_concat(h, mask, _opts) do
  # h: {B, K, D}, mask: {B, K}
  m3 = Nx.new_axis(mask, -1)                                    # {B, K, 1}
  denom = Nx.max(Nx.sum(m3, axes: [1], keep_axes: true), 1.0)   # count of valid options
  mean_h = Nx.sum(h * m3, axes: [1], keep_axes: true) / denom   # masked mean across K

  neg_inf = Nx.broadcast(-1.0e9, Nx.shape(h))
  masked_for_max = Nx.select(Nx.broadcast(m3 > 0.5, Nx.shape(h)), h, neg_inf)
  max_h = Nx.reduce_max(masked_for_max, axes: [1], keep_axes: true)  # masked max across K

  diff_mean = h - Nx.broadcast(mean_h, Nx.shape(h))
  b_max = Nx.broadcast(max_h, Nx.shape(h))
  Nx.concatenate([h, diff_mean, b_max], axis: -1)               # {B, K, 3*D}
end
```

Trace what each candidate option `i` now sees:
1. **`h_i`:** Its own 128-dim learned representation.
2. **`h_i - mean_h`:** How it differs from the *average* legal option available this turn.
3. **`max_h`:** The strongest signal present among *any* legal option this turn (e.g., "is there a lethal attack or hard counterspell among my alternatives?").

Notice two gorgeous mathematical properties:
- **Permutation equivariance:** Shuffling the order of the $K$ legal options shuffles the output scores in the exact same order! The bot cannot accidentally learn "always pick option 0."
- **O(K) linear time:** Much cheaper than all-pairs attention yet captures rich cross-option competition.

### Soft-Target Knowledge Distillation (`masked_soft_ce`)

Instead of throwing away the teacher's runner-up probabilities and training only on a hard one-hot label (`[1, 0, 0, 0]`), `AxonBot` trains on the teacher's **full soft probability vector** (`[0.62, 0.31, 0.05, 0.02]`) using masked soft cross-entropy:

$$\mathcal{L} = -\sum_{i=1}^K m_i \, p_i^{\text{teacher}} \log \hat{p}_i$$

Why is soft distillation so much richer than hard labels? Because knowing that *"Move B (`0.31`) was almost as good as Move A (`0.62`), while Move D (`0.02`) was a blunder"* gives the network **orders of magnitude more training signal** per decision ("dark knowledge", Hinton et al.).

### The Rung 2 Jump

| Model | Size | Value Acc / LL | Policy Top-1 / KL | vs. `Heuristic` | vs. `Scholar-v2` |
|---|---|---|---|---|---|
| `Scholar-v2` (Rung 1) | 3.7 KB | `72.68%` / — | `60.99%` / `0.1989` | `53.5%` | — |
| **`Axon-v2` (Rung 2)** | **766 KB** | **`76.67%` / `0.4646`** | **`72.37%` / `0.1330`** | **`58.6%`** | **`59.1%` (`52–36`)** |

Policy Top-1 jumped **`+11.4 pp`** and KL dropped by a third! Yet `Axon-v2` still has a glaring blind spot: it only sees **numbers**, never the actual text written on Magic cards. When choosing between two 2-mana instants — `"Counter target spell"` vs. `"Draw two cards, then discard two cards"` — they look nearly identical to `Features`!

That takes us to **Rung 3: Pretrained Text Embeddings (`BumblebeeBot`)**.

---

## 5. Concept Check

**Q1.** Why does `set_context_concat/3` mask padding slots with `-1.0e9` before `Nx.reduce_max/2`, instead of leaving them as `0.0`?

<details>
<summary>Answer & Explanation</summary>

Hidden activations after `LayerNorm` and `SiLU` can easily be **negative**! If all 3 real options have activation `-0.8` in feature channel 12, and padding slots hold `0.0`, then `reduce_max` over unmasked values would return `0.0` (the fake padding!) instead of `-0.8`. Setting padded slots to `-1.0e9` guarantees real options always win the max.

</details>

**Q2.** Look at `AxonBot.build_value_model/1`: why is `Axon.add(h0, h1)` safe with respect to shapes, and what would happen if the first layer had 192 units and `h1` ended with 96 units?

<details>
<summary>Answer & Explanation</summary>

`Axon.add(h0, h1)` performs elementwise addition, so `h0` and `h1` must have identical shape `{B, 192}`. If `h1` ended with 96 units, `Axon.add` would fail with a shape mismatch unless you added a linear projection (`Axon.dense(h0, 96)`) on the skip branch.

</details>

**Q3.** In `bce_with_logits(logits, targets)`, prove that for $z > 0$, $\max(z, 0) - z y + \ln(1 + e^{-|z|})$ equals $-(y \ln \sigma(z) + (1 - y) \ln(1 - \sigma(z)))$.

<details>
<summary>Answer & Explanation</summary>

Since $\sigma(z) = \frac{1}{1 + e^{-z}}$, we have $\ln \sigma(z) = -\ln(1 + e^{-z})$ and $\ln(1 - \sigma(z)) = \ln\frac{e^{-z}}{1 + e^{-z}} = -z - \ln(1 + e^{-z})$. Therefore:
$$-\big[y(-\ln(1 + e^{-z})) + (1 - y)(-z - \ln(1 + e^{-z}))\big] = (1 - y)z + \ln(1 + e^{-z}) = z - zy + \ln(1 + e^{-z}).$$
For $z \le 0$, multiplying inside the log by $e^z / e^z$ gives $-zy + \ln(1 + e^z) = 0 - zy + \ln(1 + e^{-|z|})$. Both cases collapse to the single branch-free, overflow-free formula $\max(z, 0) - zy + \ln(1 + e^{-|z|})$!

</details>

**Q4.** Why did `AxonBot` use `LayerNorm` rather than `BatchNorm`?

<details>
<summary>Answer & Explanation</summary>

`BatchNorm` normalizes across the *batch* dimension, requiring running mean/variance state that behaves differently between training and inference (and breaks on small or batch-size-1 inference or padded variable-length sequences). `LayerNorm` normalizes each example independently across its own feature axis — stateless, identical in training and batch-1 live play, and immune to padded sequence slots.

</details>

---

## 6. Hands-On Exercise

Open [`learn/exercises/lesson_02.ex`](../exercises/lesson_02.ex) and implement six core deep-learning & calculus primitives in Elixir, `Nx`, and `Axon`:

1. `numerical_derivative/3` & `gradient_descent_1d/4` — Build the 1-line central finite-difference wiggle test `(f.(x+h) - f.(x-h)) / (2*h)` (verified directly against `Nx.Defn.grad`!), and watch `x <- x - lr * slope` roll straight to the bottom of a loss bowl!
2. `bce_with_logits/2` — Implement the numerically stable Binary Cross-Entropy with logits in `defn` (must handle extreme logits like `+100.0` and `-100.0` without `NaN`!).
3. `masked_soft_ce/4` — Implement weighted masked soft cross-entropy over `{B, K}` logits, `{B, K}` binary masks, `{B, K}` teacher target probabilities, and `{B}` decision weights.
4. `set_context_concat/2` — Implement masked mean-difference + masked max Set-Context pooling turning `{B, K, D}` + `{B, K}` mask into `{B, K, 3 * D}` (handling all-negative real activations cleanly!).
5. `build_tiny_res_value/1` & `train_one_step/5` — Build a small Residual Value MLP in `Axon` (`in_dim -> 32 -> ResBlock(32) -> 1` with `layer_norm` and `:silu`), and write a single gradient-descent step using `Nx.Defn.jit/1` + `Nx.Defn.value_and_grad/2` + `Polaris.Optimizers.adamw/1` that strictly reduces loss on a synthetic batch!

Run the automated verifier:

```sh
mix preme_ml.learn --lesson 2
```

When all tests pass, continue to **[Lesson 03 — Rung 3: Pretrained Embeddings & Hybrid Fusion](03_pretrained_embeddings.md)**.

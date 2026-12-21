# Lesson 07 — Rung 7: Structural Grounding & Zero-Shot OOD (`EntityLinkBot`)

*Solving the entity-binding bottleneck created by card-name anonymization using structural runtime link graphs, learned per-head attention biases, and 85-card zero-shot OOD testing.*

**Code in `preme-ml`:**
- [`lib/preme_ml/entity_features.ex`](../../lib/preme_ml/entity_features.ex) (`extract_entities_v2/2`, `compute_option_entity_links_sparse/4`)
- [`lib/preme_ml/entity_link_bot.ex`](../../lib/preme_ml/entity_link_bot.ex) (`link_multi_head_attn/6`, `gather_linked_entities/3`, `unpack_links_u8/1`)
- [`docs/ELIXIR_ML_RESULTS.md`](../../docs/ELIXIR_ML_RESULTS.md) (Rung 7 OOD & Self-Distillation Drift findings)

**Exercise:** [`learn/exercises/lesson_07.ex`](../exercises/lesson_07.ex) (`mix preme_ml.learn --lesson 7`)

---

## 1. The Zero-Shot Generalization Test (85 Brand-New Cards!)

After `Ultimate-ST-v2` beat cloud `Jev v18` `55.80%` across all 14 benchmark matchups, a sharp skeptic asks the ultimate ML question:

> *"Sure, it beat `Jev v18` on those decks — and even went `57.8%` on the 4 unseen Foundations decks — but did it genuinely learn Magic, or did it just memorize patterns from those 19 training decks?"*

To answer that with zero ambiguity, `preme-ml` constructed a **True Zero-Shot Out-of-Distribution (OOD) Test Suite**:
- **6 brand-new 60-card decks** across **3 never-seen archetypes**:
  1. `Izzet Spellslinger` vs. `Selesnya Tokens`
  2. `Mono-Black Devotion/Control` vs. `Boros Humans`
  3. `Golgari Rock` vs. `Simic Flash Ramp`
- **85 unique non-basic cards**, programmatically verified to have **`0%` overlap** with all 19 training decks (and `0%` overlap across the 6 OOD decks themselves!).

Running the exact unchanged `Ultimate-ST-v2` cold on those 85 never-seen cards (72 mirror-paired games each):

| Evaluation on 85 Brand-New OOD Cards | `Izzet vs Selesnya` | `Mono-B vs Boros` | `Golgari vs Simic` | **Pooled (72g)** |
|---|---:|---:|---:|---:|
| **`Ultimate-ST-v2` (Local `$0`) vs. Cloud `Jev v18`** | **`13–11` (`54.2%`)** | **`12–12` (`50.0%`)** | `11–13` (`45.8%`) | **`36–36` (`50.0%`)** |
| **`Ultimate-ST-v2` (Local `$0`) vs. `Heuristic`** | `10–14` (`41.7%`) | **`17–7` (`70.8%`)** | **`16–8` (`66.7%`)** | **`43–29` (`59.7%`)** |

Playing **dead even (`36–36`, `50.0%`)** against frontier cloud `Jev v18` on 85 cards never seen once during training — and *beating* `Jev v18` `13–11` in rules-text-heavy `Izzet Spellslinger vs. Selesnya Tokens` — proves genuine generalization!

**AND YET**, looking closely at the architecture of Rung 5–6 (`EntityBot`) reveals a subtle, fascinating flaw that gets *worse* on brand-new OOD cards...

---

## 2. The Entity-Binding Bottleneck

Pause and trace what Rung 5's Cross-Attention actually sees on an OOD board!

Suppose your opponent controls two creatures on the battlefield:
- **Entity Slot 3** (`Sheoldred, the Apocalypse`):
  - Stats: `opp_bf, creature, 4/5, mv=4, deathtouch`
  - Text (card name stripped!): `"creature | Phyrexian Praetor | deathtouch | Whenever an opponent draws a card, they lose 2 life..."`
- **Entity Slot 4** (`Vampire Nighthawk`):
  - Stats: `opp_bf, creature, 2/3, mv=3, flying, deathtouch, lifelink`
  - Text (card name stripped!): `"creature | Vampire Shaman | flying deathtouch lifelink"`

Now you hold `Go for the Throat` (Entity Slot 9) and face two candidate options:
- **Option 0:** `"Cast Go for the Throat targeting Sheoldred, the Apocalypse"`
- **Option 1:** `"Cast Go for the Throat targeting Vampire Nighthawk"`

**SPOT THE BUG!**
- Option 0's text says **`"Sheoldred, the Apocalypse"`** — a proper noun MiniLM has *zero idea* is a 4/5 Phyrexian Praetor!
- Entity Slot 3's text deliberately **stripped `"Sheoldred, the Apocalypse"`** so the bot wouldn't memorize card names!

```text
THE ENTITY-BINDING BOTTLENECK (Rung 5-6 on Never-Seen OOD Cards):

  Option 0 Text: "Cast Go for the Throat targeting Sheoldred, the Apocalypse"
                                                          │
                         ??? Which anonymized slot ???    │
                     ┌──────────────┴──────────────┐      ▼
                     ▼                             ▼
       ┌──────────────────────────┐  ┌──────────────────────────┐
       │ Entity Slot 3 (Name="")  │  │ Entity Slot 4 (Name="")  │
       │ 4/5 deathtouch · "When   │  │ 2/3 flying deathtouch    │
       │ opp draws, lose 2 life"  │  │ lifelink (Vampire)       │
       └──────────────────────────┘  └──────────────────────────┘
       Because card names were stripped from Entity text for OOD generalization,
       standard Cross-Attention has NO explicit wire connecting "Sheoldred" -> Slot 3!
```

So when Option 0's Cross-Attention Query $Q_0$ tries to attend to the board entities $K_1 \dots K_{24}$, **how does Option 0 even know that Entity Slot 3 IS `"Sheoldred, the Apocalypse"` and NOT Entity Slot 4?!**

It has to **guess** from indirect cues! On training decks it partially learns the mapping implicitly, but on never-seen OOD cards the binding breaks completely!

---

## 3. Rung 7's Solution: Structural Option-to-Entity Linking (`EntityLinkBot`)

Can we give the Transformer **exact pointer binding** between Option 0 and Entity Slot 3 — while keeping **zero card-name memorization** and **100% hidden-information legality**?

**YES!** Because at runtime, the projection already knows both:
1. The visible card name of every public/own-hand entity (`safe_names`, strictly `""` for opponent face-down morphs, never inspecting opponent hand!).
2. The candidate option string (`"Cast Go for the Throat targeting Sheoldred, the Apocalypse"`).

Matching those two strings at runtime is a **purely structural graph edge** — it never feeds the string `"Sheoldred"` into a weight matrix! It produces a universal **4-bit link vector** for every `(option k, entity e)` pair:

| Bit | Mask | Flag | Meaning on `"Cast Go for the Throat targeting Sheoldred, the Apocalypse"` |
|---:|---:|---|---|
| 0 | `1` | `mentioned?` | Entity's visible name appears anywhere in the option text |
| 1 | `2` | `is_source?` | Entity appears in the **source/action prefix** (`Go for the Throat` -> `1`) |
| 2 | `4` | `is_target?` | Entity appears in the **target/defender suffix** (`Sheoldred` -> `1`) |
| 3 | `8` | `is_hand_cast?` | Entity is in `:my_hand`, is a source, AND option starts with `"cast "` / `"play "` |

Look at how clean that is:
- For **Option 0** (`"Cast Go for the Throat targeting Sheoldred..."`):
  - Link `(k=0, e=Go for the Throat)` = `[1, 1, 0, 1]` (bitmask `1 + 2 + 8 = 11`)
  - Link `(k=0, e=Sheoldred)` = `[1, 0, 1, 0]` (bitmask `1 + 4 = 5`)
  - Link `(k=0, e=Face-down Morph)` = `[0, 0, 0, 0]` (bitmask `0` — hidden morph has `safe_name == ""`, so it can **never** leak!)

And Rung 7 also upgrades the entity board (`extract_entities_v2/2`) from `24 × 24` to **`32` entities × `28` stats**, adding:
- **Opponent's graveyard** (`:opp_gy`, up to 3 top threats — vital against Reanimator / Eternal Witness / Flashback!)
- **`+1/+1` counters** (vital for Humans, Scales, Ravager, Experiment One!)
- **`summoning_sick?`** (knows whether a creature can attack/tap this turn!)
- **`legendary`** supertype flag

### Memory Trick: Storing `{B, 16, 32, 4}` Links in `4×` Less Memory via `:u8` Bitmasks

Storing `{166_000, 16, 32, 4}` floats directly as `:f32` would eat `1.36 GB` of RAM!
Instead, `EntityLinkBot` packs the 4 binary flags into a **single unsigned byte (`:u8`)** (`0..15`) per `(k, e)` pair — cutting memory **16×** (1 byte instead of 16 bytes) — and unpacks it directly on the GPU inside `defn`:

```text
Structural Link Adjacency Grid (packed as 1 byte :u8 per cell -> unpacked to 4 :f32 bits on GPU):

  Bit layout:  [ bit3: hand_cast (8) | bit2: is_target (4) | bit1: is_source (2) | bit0: mentioned (1) ]

                                   Entity 0         Entity 1           Entity 2
                                   Sheoldred        Hidden Morph ""    Go for Throat (Hand)
  Opt 0: "Cast GftT -> Sheoldred"  0101₂ = 5        0000₂ = 0          1011₂ = 11
  Opt 1: "Target: Sheoldred"       0101₂ = 5        0000₂ = 0          0000₂ = 0
  Opt 2: "Pass priority"           0000₂ = 0        0000₂ = 0          0000₂ = 0
                                                    ▲
                                                    └── Hidden morph safe_name="" -> ALWAYS 0!
```

```elixir
defnp unpack_links_u8(u8_masks) do
  # u8_masks: {B, K, 32} (:u8) -> {B, K, 32, 4} (:f32)
  b0 = Nx.as_type(Nx.bitwise_and(u8_masks, 1) > 0, :f32)
  b1 = Nx.as_type(Nx.bitwise_and(u8_masks, 2) > 0, :f32)
  b2 = Nx.as_type(Nx.bitwise_and(u8_masks, 4) > 0, :f32)
  b3 = Nx.as_type(Nx.bitwise_and(u8_masks, 8) > 0, :f32)
  Nx.stack([b0, b1, b2, b3], axis: -1)
end
```

---

## 4. Two Ways `EntityLinkBot` Injects Structural Links Into the Transformer

Once we have `opt_links` of shape `{B, K, E, 4}`, how does the neural network actually use it? `EntityLinkBot` uses **two complementary mechanisms** (borrowed from Graph Transformers like Graphormer and AlphaFold's pair bias!):

```mermaid
flowchart TD
    ENT["Encoded Board Entities\nent_tokens {B, 1+32, D}"] --> XATTN["1. Link-Biased Cross-Attention\nscores = QK^T/sqrt(dh) + [0, Bias(opt_links)]"]
    OPT["Option Embeddings\nopt_h {B, K, D}"] --> XATTN
    LNK["4-Bit Structural Links\nopt_links {B, K, 32, 4}"] -->|"Dense(num_heads)"| XATTN

    ENT --> GATH["2. Explicit Linked-Entity Gather\nsrc_ctx = src_norm · ents\ntgt_ctx = tgt_norm · ents"]
    LNK -->|"chan 1 (src) & chan 2 (tgt)"| GATH

    XATTN -->|"opt_ctx {B, K, D}"| CAT["Concatenate [opt_ctx, src_ctx, tgt_ctx, opt_s_p]"]
    GATH -->|"linked_ctx {B, K, 2D}"| CAT
    CAT --> SET["Set-Context Pooling -> Policy Logits {B, K}"]
```

### Mechanism 1: Learned Per-Head Structural Attention Bias (`link_multi_head_attn/6`)

First, a tiny linear projection `Axon.dense(opt_links, num_heads)` maps each 4-bit link vector into **`H` learned scalar biases** — one per attention head!

Then inside Cross-Attention, right before masking and `softmax`, we **add** that bias straight onto the attention logits (with `0.0` prepended for the `[CLS]` token):

$$\text{Attention}_{\text{linked}}(Q, K, V, L) = \text{softmax}\!\left(\frac{Q K^T}{\sqrt{d_h}} + \text{Bias}(L) + \text{mask}\right) V$$

Why is this so powerful?
- Head 1 can learn a large positive bias on `is_target?`, turning Head 1 into a **guaranteed target-inspection head**!
- Head 2 can learn a large positive bias on `is_source?`, turning Head 2 into a **source-card head**!
- Heads 3–8 can learn small or zero link bias, continuing to attend freely to the *rest* of the board (e.g., noticing an opponent's `Mother of Runes` or `Thalia` that isn't explicitly named in the option text!).

### Mechanism 2: Explicit Linked-Entity Context Gather (`gather_linked_entities/3`)

Why stop at biasing attention when we can **directly copy** the transformed entity embeddings of the exact source card and exact target card right into Option $k$'s feature vector?

```elixir
defnp gather_linked_entities(ent_tokens, opt_links, _opts) do
  # ent_tokens: {B, 33, D} (0 = CLS, 1..32 = entities), opt_links: {B, K, 32, 4}
  ents = Nx.slice_along_axis(ent_tokens, 1, @max_e, axis: 1)

  src_w = Nx.slice_along_axis(opt_links, 1, 1, axis: 3) |> Nx.squeeze(axes: [3])  # {B, K, 32}
  tgt_w = Nx.slice_along_axis(opt_links, 2, 1, axis: 3) |> Nx.squeeze(axes: [3])  # {B, K, 32}

  src_norm = src_w / Nx.max(Nx.sum(src_w, axes: [-1], keep_axes: true), 1.0)
  tgt_norm = tgt_w / Nx.max(Nx.sum(tgt_w, axes: [-1], keep_axes: true), 1.0)

  src_ctx = Nx.dot(src_norm, [2], [0], ents, [1], [0])   # {B, K, D}
  tgt_ctx = Nx.dot(tgt_norm, [2], [0], ents, [1], [0])   # {B, K, D}
  Nx.concatenate([src_ctx, tgt_ctx], axis: -1)           # {B, K, 2*D}
end
```

Trace what `Nx.dot(tgt_norm, [2], [0], ents, [1], [0])` does!
- `tgt_norm` is a normalized weight vector over the 32 entities (`1.0` on Sheoldred, `0.0` everywhere else — or `0.5 / 0.5` if two targets are mentioned, or all `0.0` for `"Pass priority"`).
- Multiplying by `ents` (`{B, 32, D}`) **gathers the exact contextualized Transformer embedding of Sheoldred** — after 3 layers of self-attention have already fused Sheoldred's stats, keywords, counters, and MiniLM rules text with the entire board!
- Now Option 0 literally holds `[opt_ctx, src_ctx(Go for the Throat), tgt_ctx(Sheoldred), opt_s_p]` right before Set-Context comparison — with **zero card-name memorization**!

### Bonus Upgrade in Rung 7's Value Head: Residual Global State Branch

Look at `EntityLinkBot.build_value_model/2`: alongside the 32-entity Transformer (`pooled`), it adds a dedicated **2-layer Residual MLP branch directly on `global_x`** (the 58 scalar tempo/life/mana features) and concatenates `[pooled, g_res]` before the final Value head! Why? Because deep attention stacks occasionally blur exact scalar differences like `life = 3 vs. life = 5`; the parallel residual highway preserves razor-sharp life/tempo calibration while the Transformer handles complex 32-card board synergies.

---

## 5. Rung 7 Measured Results — and the Self-Distillation Drift Law

When `EntityLinkBot` trained on the v2 32-entity streaming chunks (`<3.5 GiB` RAM, `<1.5 GiB` VRAM via `:u8` link bitmasks — just **`61 MB`** for 116k decisions!), structural grounding delivered an immediate breakthrough:

| Metric / Matchup (85 Locked Never-Seen OOD Cards) | Rung 6b (`EntityBot ST-L` / `ST-v3`) | **Rung 7 (`EntityLink-L` / `Link-v4`)** | Delta |
|---|---:|---:|---:|
| Held-out Policy KL | `0.0840` | **`0.0677`** | **`-19.4%` KL!** |
| Held-out Value Accuracy / Noul Accuracy | `80.56%` / `93.57%` | **`81.40%` / `93.75%` (`0.0895` Brier)** | Best on ladder |
| **Head-to-Head Single-Pass (0 search, 72g OOD)** | `30–42` (`41.7%`) | **`42–30` (`58.3%`, `8–2` sweeps)** | **`+16.6 pp`** |
| **Hardest OOD Targeting (`ood-izzet-vs-selesnya` vs `Jev v18`, 48g)** | `18–30` (`37.5%`) | **`25–23` (`52.1%`)** | **`+14.6 pp`** |
| **Pooled 144g OOD vs. Cloud `Jev v18`** | `67–77` (`46.53%`) | **`71–73` (`49.31%`)** | **`+2.8 pp`** |

### Bonus Discovery: The Self-Distillation Drift Law
While building Rung 6b–7, an ablation uncovered a sharp rule for distilling your own championship replays:
- Feeding standalone `:local` replays into the **Value head `V(s)`** *always helps* — because game outcomes $z \in \{0, 1\}$ are objective ground truth!
- Feeding standalone `:local` moves into the **Policy head $\pi(a \mid s)$** causes **echo-chamber drift**: `ST-v3` beat `ST-v2` locally (`53.4%`) yet *slipped* against external cloud `Jev v18` (`55.80% -> 50.45%`)! Always keep Policy distillation anchored on a stronger external/hybrid Super-Teacher!

---

## 6. Concept Check

**Q1.** Why is runtime string matching between `opt_text` and `safe_names` **NOT** card-name memorization?

<details>
<summary>Answer & Explanation</summary>

Because the neural network **never sees the string `"Sheoldred"` or any card-ID embedding**! The runtime matcher acts purely as an **equality join** (`option.target_name == entity.visible_name`) that outputs a boolean adjacency matrix `{0, 1}`. If you rename `"Sheoldred"` to `"Blorgon the Unseen"` in both the battlefield object and the option string on a brand-new OOD set, the `opt_links` tensor is **100% bit-for-bit identical**!

</details>

**Q2.** Suppose an opponent controls a face-down morph whose secret true identity is `"Exalted Angel"`, and the option text says `"Cast Go for the Throat targeting face-down creature"`. What happens in `extract_entities_v2/2` if you accidentally forget to replace hidden morph names with `""` in `safe_names`?

<details>
<summary>Answer & Explanation</summary>

Two failures: (1) It violates hidden-information legality — our automated morph-swap test (`EntityTest`) immediately fails because `names_a != names_b` when swapping `"Exalted Angel"` to `"Zoetic Cavern"`; (2) If an option ever mentioned `"Exalted Angel"` (e.g., another Exalted Angel in the graveyard or hand), it would spuriously link to the face-down morph on the battlefield! Setting `safe_name = ""` for hidden morphs makes leaking structurally impossible.

</details>

**Q3.** In `gather_linked_entities/3`, why do we divide `tgt_w` by `Nx.max(Nx.sum(tgt_w, axes: [-1], keep_axes: true), 1.0)` instead of just `Nx.sum(tgt_w, ...)`?

<details>
<summary>Answer & Explanation</summary>

For `"Pass priority"` or `"Do not attack"`, **zero** entities are linked, so `Nx.sum(tgt_w) == 0.0`! Dividing by `0.0` produces `NaN` across the entire option vector and wrecks training. Clamping the denominator with `Nx.max(..., 1.0)` cleanly returns `0.0 / 1.0 = 0.0` when nothing is linked, and averages cleanly (`1/m`) when `m >= 1` entities are linked!

</details>

**Q4.** Look at `link_multi_head_attn/6`: why do we prepend `zero_cls` (`{B, H, K, 1}`) to `lb_h` (`{B, H, K, 32}`) before adding it to `scores`?

<details>
<summary>Answer & Explanation</summary>

Because `ent_tokens` has `1 + 32 = 33` keys: index `0` is the global `[CLS]` token, and indices `1..32` are the 32 board/hand/stack/graveyard entities! `opt_links` only covers the `32` real entities, so prepending `0.0` for `[CLS]` aligns the bias tensor `{B, H, K, 33}` to match `scores: {B, H, K, 33}` without biasing `[CLS]`.

</details>

---

## 7. Hands-On Exercise

Open [`learn/exercises/lesson_07.ex`](../exercises/lesson_07.ex) and implement the exact structural grounding stack of `EntityLinkBot`:

1. `compute_option_entity_links_sparse/4` — Match option strings against `safe_names` + `zone_tags` (ignoring names `< 3` chars like `""` for hidden morphs!), split action prefix vs. target suffix (on `"targeting"`, `"target"`, `"->"`, `"blocking"`, `"block"`, `"onto"`, `"with"`, `"on"`, or explicit `"target:"`/`"choose "` options), and emit `[{k_idx, e_idx, bitmask}]` using the exact 4-bit encoding (`1=mentioned, 2=source, 4=target, 8=hand_cast`).
2. `pack_links_u8/3` & `unpack_links_u8/1` — Pack sparse `[{k, e, mask}]` tuples into a compact `{1, max_k, max_e}` `:u8` tensor, and unpack `{B, K, E}` `:u8` into `{B, K, E, 4}` `:f32` inside `defn` using `Nx.bitwise_and/2` and `Nx.stack/2`.
3. `link_multi_head_attn/6` — Extend Lesson 05's multi-head cross-attention to add per-head `link_bias_e` (`{B, K, E, H}`, with `0.0` prepended for `[CLS]`) onto `scores` before masking and softmax!
4. `gather_linked_entities/2` — Implement exact source & target entity context gather (`{B, 1+E, D}` + `{B, K, E, 4}` -> `{B, K, 2*D}`) safe against zero-linked options (`"Pass priority"`).

Run the automated verifier:

```sh
mix preme_ml.learn --lesson 7
```

When all tests pass, continue to **[Lesson 08 — Zero-Imitation Pure RL (`PureRl`)](08_zero_imitation_pure_rl.md)**.

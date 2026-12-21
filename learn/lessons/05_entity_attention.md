# Lesson 05 — Rung 5: Attention & Transformers (`EntityFeatures` & `EntityBot`)

*Eliminating the flat-pooling bottleneck by representing Magic as a set of interacting entity tokens with Multi-Head Self-Attention and Cross-Attention.*

**Code in `preme-ml`:**
- [`lib/preme_ml/entity_features.ex`](../../lib/preme_ml/entity_features.ex) — per-object visible entity extraction (`24` entities × `24` stats + card-name-free rules text, morph-safe)
- [`lib/preme_ml/entity_bot.ex`](../../lib/preme_ml/entity_bot.ex) — Self-Attention Value Transformer, Cross-Attention Policy Transformer, index-gathered vocab tables, and data alignment

**Exercise:** [`learn/exercises/lesson_05.ex`](../exercises/lesson_05.ex) (`mix preme_ml.learn --lesson 5`)

---

## 1. The Pooling Bottleneck: Why Flat Totals Miss Card Synergies

At the end of Lesson 04, our 224-game audit against `Jev v18` exposed a razor-sharp diagnosis:
- On 10 standard matchups, `Bumblebee-ISMCTS-v3` scored `48.4%`.
- On **4 multi-card synergy matchups** (`2004 Affinity`, `Unseen Cats`, `Unseen Reanimator vs Tempo`, `Unseen Elves vs Reanimator`), it collapsed to **`31.3%` (`20–44`)**.

Why? Look at what `Features.state_features/2` does to a battlefield: it **sums** everything into flat totals (`artifacts: 5`, `creatures: 3`, `evasive_power: 0`). Once you sum cards together, you destroy **which card has which property**!
- Is `Ornithopter` (0/2 flying) holding `Cranial Plating` ("+1/+0 for each artifact"), or is `Cranial Plating` sitting unequipped while `Disciple of the Vault` is on board? Flat totals can't tell!
- Do you have `Zombify` in hand *at the same time* a `7/7 lifelink trample` creature is in your graveyard? Flat totals barely hint at it!

### The Transformer Paradigm Shift: From One Flat Vector to a Set of Entities

Instead of crushing the whole game into 58 numbers, [`PremeMl.EntityFeatures`](../../lib/preme_ml/entity_features.ex) keeps up to **`E = 24` individual visible game objects** separate:

1. **Stack** (up to 4) — active spells/triggers waiting to resolve
2. **Battlefield** (up to 14 non-basic / interesting permanents, sorted by priority)
3. **Viewer's hand** (up to 6 non-basic spells)
4. **Viewer's graveyard** (up to 3 biggest creatures / key spells for Reanimator & Delve/Terror)

Each entity $e \in \{1, \dots, 24\}$ gets:
- A **24-float live stat vector**: zone one-hot (6), card types (6), power/toughness/mana/tapped/attacking/blocking/damage (7), evasion/combat keywords/counters/attached/activated (5).
- A **universal, card-name-free rules-text signature** embedded via our ETS-cached MiniLM (`384` floats):
  ```
  "artifact | Equipment | equip | Equipped creature gets +1/+0 for each artifact you control."
  ```
  Notice `entity_text/3` **strips the card's own name** (`String.replace(ab_text, card_name, "CARD")`) so unseen cards with similar rules text share embeddings natively, and masks opponent face-down morphs to `"creature face-down 2/2"`!

Then `EntityBot` prepends one special **`[CLS]` token** (projected from the 58-float global board state — life totals, turn, phase, hand sizes), creating a sequence of **`25` tokens of width `d_model`** (`{B, 25, d_model}`):

```text
RUNG 1-4 (Flat Board Soup — Individual Cards Erased!):
  [ life=18, creatures=2, artifacts=5, evasive_pow=0, gy_max_pow=7, ... ]  (58 flat sums)
    └── Cannot tell which card is equipped, or whether Zombify + 7/7 are paired!

RUNG 5 (Entity Token Sequence — Every Visible Card Stays Distinct!):
  ┌──────────────┐ ┌──────────────┐ ┌────────────────┐ ┌──────────────┐ ┌─────────────────┐
  │    [CLS]     │ │   Entity 1   │ │    Entity 2    │ │   Entity 3   │ │    Entity 4     │
  │ Global State │ │  my_bf 0/2   │ │  my_bf Equip   │ │ my_hand 4mv  │ │ my_gy 7/7 Eldr  │
  │ life/turn/ph │ │  flying art  │ │ +1/+0 per art  │ │ Return GY cr │ │ lifelink trampl │
  └──────────────┘ └──────────────┘ └────────────────┘ └──────────────┘ └─────────────────┘
         └────────────────────────── Self-Attention talks pairwise! ──────────────────────┘
```

Now — how do we let `Cranial Plating` *notice* `Ornithopter` and the 5 other artifacts on the battlefield?

**Attention!**

---

## 2. Scaled Dot-Product Attention Explained for Programmers

Programmers already know a data structure that works just like Attention: **a soft, differentiable hash table (key-value lookup)!**

In a normal Elixir `Map`:
- You have a **Query** `q` and a set of **(Key, Value)** pairs `[(k_1, v_1), ..., (k_N, v_N)]`.
- Exact lookup checks `q == k_j` and returns that single `v_j`.

In **Attention**, every token emits three learned projections via `Axon.dense(d_model)`:
- **Query (`Q`):** *"What information am I looking for?"* (e.g., `Zombify` asks: *"are there huge creatures in my graveyard?"*)
- **Key (`K`):** *"What kind of thing am I?"* (e.g., `Sire of Seven Deaths` advertises: *"I am a 7/7 lifelink creature in `my_gy`!"*)
- **Value (`V`):** *"If you attend to me, what payload should I send you?"*

Instead of a binary `==` match, we compute a **similarity score** between every Query $q_i$ and every Key $k_j$ via dot product, scale by $\frac{1}{\sqrt{d_h}}$, mask out empty padding slots with `-1.0e9`, run `softmax` to get attention weights summing to `1.0`, and return the **weighted sum of Values**:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^T}{\sqrt{d_h}} + \text{mask}\right) V$$

```text
Concrete Card-to-Card Attention Matrix (weights = softmax(Q K^T / sqrt(dh))):

                    Keys (Who is advertising what?)
                      [CLS]   Ornithopter   Plating   Sire(GY)   [PAD]
  Queries          ┌────────┬─────────────┬─────────┬──────────┬───────┐
  Ornithopter      │  0.10  │    0.18     │  0.67*  │   0.05   │ 0.00  │  <- attends to Equipment!
  Cranial Plating  │  0.12  │    0.72*    │  0.11   │   0.05   │ 0.00  │  <- attends to Flyer!
  Zombify (Hand)   │  0.08  │    0.05     │  0.06   │   0.81*  │ 0.00  │  <- locks onto 7/7 in GY!
                   └────────┴─────────────┴─────────┴──────────┴───────┘
  Row sums = 1.00; [PAD] masked with -1e9 before softmax -> ALWAYS 0.00!

Tensor Shape Flow per Head (H parallel heads, dh = d_model / H):
  Q_h {B, H, lq, dh}  ×  K_h^T {B, H, dh, lk}  ──▶  weights {B, H, lq, lk}
  weights {B, H, lq, lk}  ×  V_h {B, H, lk, dh}  ──▶  out_h {B, H, lq, dh}  ──▶  {B, lq, D}
```

### Why Divide by $\sqrt{d_h}$?

Suppose $q$ and $k$ are random vectors of dimension $d_h$ with mean `0` and variance `1`. Their dot product $\sum_{r=1}^{d_h} q_r k_r$ has variance $d_h$ (standard deviation $\sqrt{d_h}$). For large $d_h$, raw dot products grow huge, saturating `softmax` into hard `[1.0, 0.0, 0.0]` spikes whose gradients vanish! Dividing by $\sqrt{d_h}$ keeps variance at `1.0` so gradients flow smoothly.

### Why *Multi-Head* Attention?

Instead of one big attention lookup over all `d_model = 128` dims, we split `d_model` into **`H = 8` parallel heads** of size `d_h = 128 / 8 = 16` each!

Look at `multi_head_attn/5` in [`lib/preme_ml/entity_bot.ex`](../../lib/preme_ml/entity_bot.ex) — literally **16 lines of pure `Nx`**!

```elixir
defnp multi_head_attn(q, k, v, key_mask, opts) do
  num_heads = opts[:num_heads]
  {b, lq, d} = Nx.shape(q)
  {_, lk, _} = Nx.shape(k)
  dh = div(d, num_heads)

  # Split {B, L, D} -> {B, H, L, dh}
  q_h = q |> Nx.reshape({b, lq, num_heads, dh}) |> Nx.transpose(axes: [0, 2, 1, 3])
  k_h = k |> Nx.reshape({b, lk, num_heads, dh}) |> Nx.transpose(axes: [0, 2, 1, 3])
  v_h = v |> Nx.reshape({b, lk, num_heads, dh}) |> Nx.transpose(axes: [0, 2, 1, 3])

  scale = Nx.sqrt(Nx.as_type(dh, :f32))
  # Batched dot over last axis [3] with batch axes [0, 1] -> {B, H, lq, lk}
  scores = Nx.dot(q_h, [3], [0, 1], k_h, [3], [0, 1]) / scale

  m = Nx.reshape(key_mask, {b, 1, 1, lk})
  masked_scores = Nx.select(Nx.broadcast(m > 0.5, Nx.shape(scores)), scores, -1.0e9)

  max_s = Nx.reduce_max(masked_scores, axes: [-1], keep_axes: true)
  exps = Nx.exp(masked_scores - max_s)
  weights = exps / Nx.max(Nx.sum(exps, axes: [-1], keep_axes: true), 1.0e-9)

  # Weighted sum of V: {B, H, lq, lk} x {B, H, lk, dh} -> {B, H, lq, dh}
  out_h = Nx.dot(weights, [3], [0, 1], v_h, [2], [0, 1])
  out_h |> Nx.transpose(axes: [0, 2, 1, 3]) |> Nx.reshape({b, lq, d})
end
```

With 8 independent heads, Head 1 can specialize in *"Equipment ↔ evasive creatures"*, Head 2 in *"artifacts ↔ Affinity/Ravager"*, Head 3 in *"removal in hand ↔ opponent's biggest threat"*, and Head 4 in *"reanimation spell ↔ graveyard creature"* — all simultaneously in one fused XLA kernel!

---

## 3. Self-Attention vs. Cross-Attention in `EntityBot`

Notice `EntityBot` uses **both** flavors of Transformer attention using the *exact same* `multi_head_attn/5` kernel:

```mermaid
flowchart TD
    GX["global_x {B, 58}"] --> CLS["[CLS] Token {B, 1, D}"]
    ES["ent_stats {B, 24, 24}"] --> ETOK["Entity Tokens {B, 24, D}"]
    EE["ent_embs {B, 24, 384}"] --> ETOK
    CLS --> SEQ["Sequence [CLS, E_1..E_24] {B, 25, D}"]
    ETOK --> SEQ
    SEQ --> SA["2-3x Pre-LN Multi-Head Self-Attention\n(Cards talk to cards!)"]

    SA -->|"Value Head"| VPOOL["pool_cls_and_entities\n[CLS, mean_e, max_e] {B, 3D}"]
    VPOOL --> VOUT["Value MLP -> V(s) {B, 1}"]

    SA -->|"Keys (K) & Values (V)"| XATTN["1-2x Option-to-Entity Cross-Attention\n(Every option queries all 24 board cards!)"]
    OPTS["opt_struct + opt_embs {B, K, D}"] -->|"Queries (Q)"| XATTN
    XATTN --> SET["Set-Context Pooling across K Options"]
    SET --> POUT["Policy MLP -> Option Logits {B, K}"]
```

### 1. Pre-LN Self-Attention (`Q`, `K`, `V` all come from the same `[CLS, E_1..E_24]` sequence)

Every Transformer layer does:
```
x -> LayerNorm -> MultiHeadAttn(x, x, x) -> Dense -> (+ x) -> h1
h1 -> LayerNorm -> Dense(2*D) -> SiLU -> Dense(D) -> (+ h1) -> out
```
That's a **Pre-LN Transformer block** (LayerNorm *before* attention/FFN, residual `+` around each sub-block). Why Pre-LN instead of the 2017 Post-LN? Because the residual highway stays completely clean and unnormalized, making multi-layer Transformers train stably without fragile learning-rate warmup schedules!

After `num_layers` (2 or 3) of Self-Attention:
- **Value Head (`pool_cls_and_entities/3`):** Concatenates `[CLS, masked_mean(E_1..E_24), masked_max(E_1..E_24)]` -> MLP -> `V(s)`.

### 2. Option-to-Entity Cross-Attention (`Q` = candidate options, `K/V` = encoded entities!)

Now look at `build_policy_model/3`! We have:
- `ent_tokens`: `{B, 25, D}` (the contextualized board/hand/stack/graveyard entities)
- `opt_h`: `{B, K, D}` (the `K <= 16` candidate options we are choosing between)

In `cross_attn_block/6`:
- **Queries (`Q`)** come from the **`K` candidate options** (`lq = 16`).
- **Keys (`K`) and Values (`V`)** come from the **`25` board entities** (`lk = 25`).

Every candidate option (`"Activate Cranial Plating"`, `"Cast Zombify"`, `"Attack with Ornithopter"`) **directly queries all 24 individual cards on the board/hand/stack/graveyard**! Finally, the cross-attended option vectors pass through Rung 2's `set_context_concat/3` so the `K` options still compete head-to-head.

---

## 4. Two Key Scaling & Data Lessons From Rung 5

### Engineering Trick: Index-Gathered Vocabulary Tables (10× Less RAM)

Suppose you have 230,000 Value states × 24 entities × 384 floats × 4 bytes = **`8.5 GB`** of duplicated MiniLM vectors — even though there are only **~600 unique card texts** across all 19 decks!

Look at `build_vocab_table/2` in [`lib/preme_ml/entity_bot.ex`](../../lib/preme_ml/entity_bot.ex):
- Store the unique MiniLM embeddings **once** in a tiny `{V+1, 384}` lookup table (~1 MB; index `0` = zero padding vector).
- Store each training example's entities as integer IDs `{N, 24}` of `:s32` (~22 MB instead of 8.5 GB — a **380× reduction**!).
- Inside the GPU training step, `Nx.take(ent_vocab_tensor, batch_eids, axis: 0)` materializes `{256, 24, 384}` on the fly in microseconds!

```text
❌ Naive Dense Storage:
   [230,000 states × 24 entities × 384 f32]  =  8.5 GB RAM!

✅ Index-Gathered Vocab Table (EntityBot):
   Host IDs:   {230,000, 24} of :s32         =  22 MB RAM   ──┐
   Vocab Table: {601, 384}   of :f32         =   0.9 MB GPU ──┼─▶ Nx.take(table, batch_ids)
   (Row 0 = [0.0, 0.0, ..., 0.0] padding!)                    └─▶ {256, 24, 384} on GPU!
```

### Scientific Lesson: Data Scale vs. Policy Alignment!

When scaling `EntityBot` from `1,692` games (`EntityBot-v1`) to `3,769` games (`Mega-M` / `Mega-L`) by adding older `Jev v8–v15` replays, something fascinating happened:

1. **Value improved dramatically** (`0.4340 -> 0.4049` LogLoss, `80.02%` accuracy!) — because game outcomes (`who won?`) are exact ground truth regardless of whether `Jev v9` or `Jev v18` played the game! More diverse boards = better Value calibration.
2. **Policy & Noul got slightly *diluted* in live play** (`47.1%` vs `EntityBot-v1`, `24.6%` vs `19.7%` over-mulliganing!) — because older `Jev v8–v15` prompts played weaker lines and mulliganed too aggressively!
3. **The Fix — Pretrain Broad, Fine-Tune Peak:** Keep the `3,769`-game pretrained weights (`init_bundle`), then fine-tune Policy on pure peak-ELO `v16–v18` replays and train `noul` from scratch (`reset_noul?: true`, hitting **`93.57%`** accuracy!). That single alignment move flipped live play by **`+4.0 pp` to `+7.5 pp`** on the exact same seeds!

| Model | Arch / Data | Value Acc / LL | Policy Top-1 / KL | vs. Rung 3 / Rung 4 |
|---|---|---|---|---|
| `EntityBot-v1` (0 search) | `d=64, 4h, 2+1L`, 1.7k g | `79.23%` / `0.4340` | `78.88%` / `0.0915` | Beat `BB-v2` **`56.8%`** |
| `EntityBot-Mega-L` | `d=128, 8h, 3+2L`, 3.8k g | `80.02%` / **`0.4049`** | **`80.02%`** / `0.0844` | Synergy matchups **`+18.7 pp`** |

Yet even with 5-layer Transformers and 12-world ISMCTS (`Ultimate-Cross-ISMCTS`), pure behavioral cloning of `Jev v18` still topped out at **`47.09%`** (`105–118–1`) against `Jev v18`. How do you train a student to actually **beat its own teacher**?

That's **Rung 6: Multi-Ply PUCT Search, Ensembling & Super-Teacher Distillation**!

---

## 5. Concept Check

**Q1.** Look closely at the two `Nx.dot` calls inside `EntityBot.multi_head_attn/5`:
- `scores = Nx.dot(q_h, [3], [0, 1], k_h, [3], [0, 1]) / scale`
- `out_h = Nx.dot(weights, [3], [0, 1], v_h, [2], [0, 1])`

Given `q_h: {B, H, lq, dh}`, `k_h: {B, H, lk, dh}`, `v_h: {B, H, lk, dh}`, verify the exact output shape of `scores`, `weights`, and `out_h` and explain why the contraction axes are `[3],[3]` in the first dot and `[3],[2]` in the second.

<details>
<summary>Answer & Explanation</summary>

In `Nx.dot(a, contract_a, batch_a, b, contract_b, batch_b)`:
- First dot: batch axes are `[0, 1]` (`B, H`), contracted axes are `[3]` (`dh`) vs `[3]` (`dh`), leaving uncontracted axes `lq` from `q_h` and `lk` from `k_h` -> **`scores: {B, H, lq, lk}`** (every query attends to every key). `weights` has the exact same shape `{B, H, lq, lk}`.
- Second dot: batch axes are `[0, 1]` (`B, H`), contracted axes are `[3]` (`lk`) of `weights` against `[2]` (`lk`) of `v_h`, leaving `lq` from `weights` and `dh` from `v_h` -> **`out_h: {B, H, lq, dh}`**. Then transposing `[0, 2, 1, 3]` and reshaping gives `{B, lq, H * dh} = {B, lq, d}`!

</details>

**Q2.** In `EntityBot.pool_cls_and_entities/3`, why is there an explicit `has_any = Nx.sum(m3, axes: [1]) > 0.5` guard around `max_e`?

<details>
<summary>Answer & Explanation</summary>

On Turn 1 before either player has played a non-basic permanent or drawn non-land spells, it is possible for all 24 entity slots to have `emask = 0.0`! Without `has_any`, `masked_max` would contain only `-1.0e9`, and `reduce_max` would return `-1.0e9`, immediately blowing up the downstream Value MLP! The `has_any` check cleanly zeroes `max_e` when no entities exist.

</details>

**Q3.** Why did adding `2,000` older `Jev v8–v15` games **improve** `EntityBot`'s Value network while **hurting** its Policy and `noul` heads?

<details>
<summary>Answer & Explanation</summary>

Value targets come from **ground-truth engine win/loss** (`z ∈ {0, 1}`), which is always accurate even when played by slightly weaker models — and broader board variety improves generalization (`0.4340 -> 0.4049` LogLoss). Policy and `noul` targets come from **imitation of the teacher's choices**; mixing older weaker `v8–v15` choices averages down the policy toward stale habits (like `24.6%` over-mulliganing). Solution: pretrain broadly, then align Policy and reset `noul` on peak-ELO data!

</details>

**Q4.** In `EntityFeatures.entity_text/3`, why does it replace a card's own name with `"CARD"` inside its ability text (e.g., `"Sheoldred, the Apocalypse"` -> `"CARD"`)?

<details>
<summary>Answer & Explanation</summary>

So two cards with similar triggered/activated mechanics (or a never-seen OOD card whose rules text self-references its own name, like *"Whenever Young Pyromancer..."* vs. *"Whenever Third Path Iconoclast..."*) produce clean, name-free embeddings that transfer directly across cards instead of memorizing specific proper nouns.

</details>

---

## 6. Hands-On Exercise

Open [`learn/exercises/lesson_05.ex`](../exercises/lesson_05.ex) and implement the core Transformer primitives of `EntityFeatures` and `EntityBot`:

1. `entity_text/3` — Build the universal, card-name-free, morph-safe rules-text signature: mask opponent face-down permanents to `"creature face-down 2/2"`, skip `from_keyword?: true` abilities, strip the card's own name (`>= 3` chars) replacing it with `"CARD"`, join `[types, subtypes, keywords, clean_abilities]` with `" | "`, normalize whitespace, and slice to 220 chars.
2. `multi_head_attn/5` — Implement exact Scaled Dot-Product Multi-Head Attention in `defn` supporting both Self-Attention (`lq == lk`) and Cross-Attention (`lq != lk`) with `key_mask` (`-1.0e9` masking), returning `{B, lq, D}`.
3. `pool_cls_and_entities/2` — Split `[CLS, E_1..E_max]` (`{B, 1 + E, D}`) and `full_mask` (`{B, 1 + E}`), compute `[cls, masked_mean_e, safe_masked_max_e]` -> `{B, 3 * D}`, cleanly handling empty entity boards (`all mask == 0.0`) without returning `-1.0e9`!
4. `build_vocab_lookup/2` — Given a list of unique `{text, embedding}` pairs, construct a `{vocab_map, vocab_tensor}` with index `0` reserved for the all-zeros padding vector, and write `gather_embeddings/2` using `Nx.take/3` to materialize `{B, L, D}` from integer IDs `{B, L}`.

Run the automated verifier:

```sh
mix preme_ml.learn --lesson 5
```

When all tests pass, continue to **[Lesson 06 — Rung 6: Multi-Ply MCTS, Ensembling & Super-Teacher Distillation](06_mcts_and_super_teacher.md)**.

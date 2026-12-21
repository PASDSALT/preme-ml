# Lesson 03 — Rung 3: Pretrained Embeddings & Hybrid Fusion (`BumblebeeBot`)

*Teaching a local Elixir bot to read Magic card text using transfer learning, `all-MiniLM-L6-v2`, cosine similarity, and ETS memoization.*

**Code in `preme-ml`:**
- [`lib/preme_ml/bumblebee_bot.ex`](../../lib/preme_ml/bumblebee_bot.ex) — `Bumblebee` encoder serving, ETS caching, `:role` vs. `:live_state` observation compactors, `:text_only` and `:hybrid` heads

**Exercise:** [`learn/exercises/lesson_03.ex`](../exercises/lesson_03.ex) (`mix preme_ml.learn --lesson 3`)

---

## 1. The Blind Spot of Tabular Features

`Axon-v2` (Rung 2) climbed to `58.6%` vs. `Heuristic` using 122 engineered floats. Yet look at what happens in `1998 Draw-Go vs. White Weenie` or `2004 UW Control`:

You hold `Counterspell`, `Wrath of God`, and `Fact or Fiction`. To `Features`, all three are just `"instant/sorcery, mana_value = 2 or 4"`. The bot literally **cannot read** `"Counter target spell"`, `"Destroy all creatures"`, or `"Reveal the top five cards of your library"`.

Could we train a language model from scratch on 50,000 Magic replays? No — learning English syntax and semantics from scratch takes billions of words!

Instead, ML uses **Transfer Learning**: borrow a pretrained language encoder that already read a billion sentences of English, freeze its weights, and train a tiny task-specific head on top of its vector representations.

---

## 2. How Sentence Embeddings Work (`Bumblebee` + `all-MiniLM-L6-v2`)

In [`lib/preme_ml/bumblebee_bot.ex`](../../lib/preme_ml/bumblebee_bot.ex), `load_encoder/1` loads **`sentence-transformers/all-MiniLM-L6-v2`** — a compact 22M-parameter (90 MB) BERT model — directly into Elixir via `Bumblebee`:

```elixir
{:ok, model_info} = Bumblebee.load_model({:hf, repo, offline: offline?})
{:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, repo, offline: offline?})

serving =
  Bumblebee.Text.text_embedding(model_info, tokenizer,
    output_attribute: :hidden_state,
    output_pool: :mean_pooling,
    embedding_processor: :l2_norm,
    compile: [batch_size: batch_size, sequence_length: seq_len],
    defn_options: [compiler: EXLA]
  )
```

Trace the 4 stages inside that `Nx.Serving` pipeline:

```
"Destroy all creatures."
   │
   ▼  1. Tokenization (WordPiece subwords -> integer IDs, padded to seq_len=96)
[101, 6033, 2035, 7329, 1012, 102, 0, 0, ...]   + attention_mask [1,1,1,1,1,1,0,0,...]
   │
   ▼  2. 6-layer BERT Transformer Encoder (22M pretrained weights, compiled via EXLA)
hidden_state: shape {B, 96, 384}   (one 384-dim contextual vector per token)
   │
   ▼  3. Masked Mean Pooling (average ONLY over non-padding tokens where mask == 1)
pooled: shape {B, 384}
   │
   ▼  4. L2 Normalization (divide by Euclidean length ||v||_2 so ||v||_2 == 1.0)
embedding: shape {B, 384} on the unit hypersphere!
```

### Why Mean Pooling + L2 Normalization?

1. **Masked Mean Pooling:** A 3-word option (`"Pass priority"`) and a 40-word option (`"Cast Wrath of God..."`) produce different numbers of real tokens. Averaging over real tokens (excluding padding zeros!) yields a fixed-size **384-float semantic fingerprint** regardless of text length.
2. **L2 Normalization (`v / ||v||_2`):** Scaling every embedding to length `1.0` puts all texts on the surface of a 384-dimensional unit sphere, where **semantic similarity is simply the angle between vectors**!

### Cosine Similarity = Dot Product!

For any two vectors $a, b \in \mathbb{R}^{384}$, the cosine of the angle between them is:

$$\cos(a, b) = \frac{a \cdot b}{\|a\|_2 \, \|b\|_2}$$

When both vectors are already L2-normalized ($\|a\|_2 = \|b\|_2 = 1$), that simplifies to a **single dot product**:

$$\cos(a, b) = \sum_{d=1}^{384} a_d \, b_d \in [-1, +1]$$

```text
  2D intuition of the 384-dim Unit Hypersphere (||v|| = 1):

                        "Destroy all creatures" (Wrath)
                             ▲  "Exile all creatures" (OOD card!)
                             │ ╱   small angle θ ≈ 20° -> cos(θ) ≈ +0.94!
                             │╱
        ─────────────────────●────────────────────▶ "Draw two cards"
                            ╱│                      angle ≈ 90° -> cos ≈ 0.00
                           ╱ │
             "Pass priority" │
             (distant angle) │
```

Look at `fuse_text_embeddings/5` in [`lib/preme_ml/bumblebee_bot.ex`](../../lib/preme_ml/bumblebee_bot.ex):

```elixir
defnp fuse_text_embeddings(obs_e, opt_e, obs_p, opt_p, _opts) do
  # obs_e: {B, 384}, opt_e: {B, K, 384} -> cosine sim {B, K, 1} (both L2-normed!)
  {b, k, _} = Nx.shape(opt_e)
  obs_e_3 = Nx.broadcast(Nx.new_axis(obs_e, 1), {b, k, Nx.axis_size(obs_e, 1)})
  cos_sim = Nx.sum(obs_e_3 * opt_e, axes: [-1], keep_axes: true)

  obs_p_3 = Nx.broadcast(Nx.new_axis(obs_p, 1), {b, k, Nx.axis_size(obs_p, 1)})
  Nx.concatenate([opt_p, obs_p_3, cos_sim], axis: -1)
end
```

Because `all-MiniLM-L6-v2` was pretrained specifically to put semantically related texts close in cosine space:
- `"Destroy all creatures"` and `"Exile all creatures"` have high cosine similarity — even if one card was **never seen during training**!
- `"Counter target spell unless its controller pays {3}"` sits right next to `"Counter target spell"` in 384-dim space!

---

## 3. `:text_only` vs. `:hybrid` Fusion — What the Ablation Taught Us

`BumblebeeBot` deliberately supports **two modes** sharing the same Set-Context scoring head (`453 KB` of trainable weights on top of the frozen 90 MB MiniLM encoder):

```mermaid
flowchart TD
    subgraph Frozen["FROZEN Pretrained Backbone (22M params, 90 MB, ETS-Cached)"]
        OT["Compact Obs Text"] --> MLM["all-MiniLM-L6-v2"]
        OPT["K Option Texts"] --> MLM
    end

    MLM -->|"obs_emb {B, 384}"| OP["Dense(48) + LN + SiLU"]
    MLM -->|"opt_emb {B, K, 384}"| KP["Dense(64) + LN + SiLU"]
    MLM -->|"L2 dot product"| COS["cos_sim {B, K, 1}"]

    subgraph Trainable["TRAINABLE Scoring Head (453 KB)"]
        OP --> FUSE["text_fusion {B, K, 113}"]
        KP --> FUSE
        COS --> FUSE
        SX["struct_x {B, K, 122}\n(Hybrid mode only)"] --> SP["Dense(96) + LN + SiLU"]
        FUSE --> CAT["Concatenate -> Dense(128)"]
        SP -.->|"Fused in :hybrid"| CAT
        CAT --> SET["Set-Context Pooling\n[h, h - mean, max]"]
        SET --> HEAD["Dense(96) -> Dense(48) -> Dense(1)\nOption Logits {B, K}"]
    end
```

1. **`:text_only`:** Uses *only* `obs_emb`, `opt_emb`, and `cos_sim(obs_emb, opt_emb)` — **zero** hand-crafted numbers from `Features`!
2. **`:hybrid`:** Projects `obs_emb -> 48`, `opt_emb -> 64`, concatenates `cos_sim` (`1`), AND fuses it with `struct_x -> 96` (the 122 engineered floats from `Features`), then feeds the combined vector into `set_context_concat/3`.

Look at the real arena results vs. `Heuristic`:

| Model | Inputs | Policy Top-1 / KL | vs. `Heuristic` |
|---|---|---|---|
| `Bumblebee-Text-v1` (`:text_only`) | Raw text embeddings ONLY | — | `45.5%` (`20–24`) |
| `Axon-v2` (Rung 2) | 122 structured floats ONLY | `72.37%` / `0.1330` | `58.6%` (`51–36`) |
| **`Bumblebee-Hybrid-v1` (`:hybrid`)** | **MiniLM embeddings + 122 floats** | **`77.68%` / `0.1042`** | **`60.9%` (`53–34`, `11–2` sweeps)** |
| **`Bumblebee-Hybrid-v4` (`:hybrid`, 50k pure `v18+ST`)** | **MiniLM embeddings + 122 floats** | **`78.19%` / `0.0992`** | *(Used inside `Ultimate-ST-v2`!)* |

**Why did `:text_only` lose to `Axon-v2` while `:hybrid` beat *both* by a wide margin?**

Because pretrained text embeddings and exact numerical features have **complementary strengths**:
- **MiniLM excels at semantics** ("counterspell vs. draw spell vs. board wipe vs. pump spell"), including brand-new unseen cards.
- **MiniLM is terrible at exact arithmetic** ("is 3+2+4 >= 9 life?", "do I have 2 untapped lands?"). A 384-dim sentence vector blurs exact quantities.
- **Fusing both (`:hybrid`)** gave the bot exact combat/mana math *plus* card-text comprehension — jumping Policy Top-1 by **`+5.3 pp`** over `Axon-v2` (`72.37% -> 77.68%`)!

---

## 4. Two Practical Engineering Tricks That Made Rung 3 Fast

Running a 22M-parameter BERT model on every option of every turn could easily make live games 100× slower. `BumblebeeBot` solves this with two classic systems-engineering ideas:

### Trick 1: Normalize Away Instance IDs + ETS Memoization

In `preme-agents`, options look like:
`"Cast: [#147] Mana Leak {1}{U} (instant) — Counter target spell unless its controller pays {3}."`

In Game #1, Mana Leak is object `[#147]`. In Game #2, it is `[#203]`. Without stripping `[#\d+]`, every game misses the cache!

Look at `normalize_text/2` and `encode_texts/2` in [`lib/preme_ml/bumblebee_bot.ex`](../../lib/preme_ml/bumblebee_bot.ex):
1. Strip `[#\d+]` and collapse whitespace (`normalize_text/2`).
2. Look up each normalized string in a concurrent `:ets` table (`read_concurrency: true`).
3. Batch-run `Nx.Serving.run(serving, missing)` **only on cache misses**, then insert them into ETS.

```mermaid
sequenceDiagram
    participant Bot as Live Bot Decision
    participant Norm as normalize_text/2
    participant ETS as ETS Cache (read_concurrency)
    participant BERT as MiniLM Nx.Serving (EXLA)

    Bot->>Norm: "Cast: [#147] Mana Leak..."
    Norm->>ETS: lookup("Cast: Mana Leak...")
    alt 99%+ Cache Hit
        ETS-->>Bot: 384-float vector (~0.001 ms!)
    else First-Time Cache Miss (New Card)
        ETS-->>Bot: []
        Bot->>BERT: Nx.Serving.run(serving, unique_misses)
        BERT-->>ETS: insert({norm_txt, vec})
        ETS-->>Bot: 384-float vector
    end
```

Result: Across thousands of games, the cache hit rate climbs above **99%**, reducing MiniLM cost to **~0 ms/decision** in live play!

### Trick 2: `:role` vs. `:live_state` Observation Compression

`BumblebeeBot.compact_obs/2` supports two ways to compress a 3,000-character game observation into MiniLM's `sequence_length: 96` token window:
- `:live_state` strips the matchup header and packs live Turn/Stack/Board/Hand into 480 chars.
- `:role` keeps the compact archetype/role header (`320` chars) so `obs_emb` acts as a zero-noise, 100%-ETS-cached **role-conditioning vector** ("I am the control deck facing aggro") while `struct_x` carries exact turn-by-turn numerical state!

In live A/B tests, `:role` beat `:live_state` — AND because each matchup only has ~2 unique role headers, `obs_emb` was a 100% cache hit!

### Why Rung 3 Still Wasn't Enough

`Bumblebee-Hybrid-v1` reached `60.9%` vs. `Heuristic` and `45.5%` vs. `Jev v18` — impressive for a single forward pass!
Yet every single-pass neural network has a fundamental cognitive limit: it computes **in O(1) constant depth ("System 1 intuition")**. Ask it: *"If I attack with these three creatures, how will my opponent block, will lifelink save them, and do I die on the crackback?"* — and intuition guesses instead of calculating.

Time to give our bot **System 2 lookahead** on the real rules engine: **Rung 4 (`IsmctsBot`)**.

---

## 5. Concept Check

**Q1.** Two L2-normalized embeddings $u$ and $v$ have dot product `u · v = -0.2`. What does that say about their cosine similarity, and what is the maximum possible value of `u · v`?

<details>
<summary>Answer & Explanation</summary>

Because both vectors have unit length ($\|u\|_2 = \|v\|_2 = 1$), their dot product **is** their cosine similarity (`-0.2`, meaning the angle between them is slightly obtuse, > 90°). The maximum possible dot product between any two L2-normalized vectors is `+1.0` (identical direction, 0°), and the minimum is `-1.0` (exact opposite direction, 180°).

</details>

**Q2.** Suppose you encode `"Cast: [#101] Lightning Bolt"` and `"Cast: [#459] Lightning Bolt"` without running `normalize_text/2`. Name **two** negative consequences (one for speed, one for model quality).

<details>
<summary>Answer & Explanation</summary>

1. **Speed:** ETS cache misses on every game because every object ID is different, forcing redundant BERT forward passes and exploding memory/cache size.
2. **Model quality:** MiniLM wastes subword tokens encoding meaningless digits `[#459]` and shifts the embedding slightly for different object IDs, injecting noise into downstream option scoring.

</details>

**Q3.** Why does `BumblebeeBot.train/3` project the 384-dim `obs_emb` down to `48` dims (`Axon.dense(48)`) and `opt_emb` down to `64` dims before concatenating with `struct_p` (`96` dims)?

<details>
<summary>Answer & Explanation</summary>

Two reasons: (1) **Preventing overfitting / balancing modalities** — concatenating raw `384 + 384 = 768` text dims directly next to `122` structured dims would flood the downstream MLP with parameters and let noisy text dimensions drown out exact lethal/mana features; (2) **Capacity & speed** — a compact semantic bottleneck (`48` and `64`) extracts only the Magic-relevant directions from general English BERT embeddings and keeps the Set-Context head tiny (`453 KB`).

</details>

**Q4.** Look at `BumblebeeBot.train/3`: notice it freezes the 22M-parameter MiniLM encoder and pre-computes all embeddings once into ETS, rather than backpropagating through MiniLM on every batch. What are the pros and cons of freezing vs. fine-tuning the backbone?

<details>
<summary>Answer & Explanation</summary>

**Pros of freezing:** 100× faster training, fits in `<1.2 GB` VRAM, zero risk of catastrophic forgetting of general English semantics (crucial for unseen OOD cards!), and 99%+ ETS cache hits at live inference time.
**Cons:** MiniLM's internal representations cannot specialize to subtle Magic-only phrasing nuances (like *"until end of turn"* vs. *"exile"* vs. *"sacrifice"*), which a task-specific head must untangle from the frozen 384-dim vector.

</details>

---

## 6. Hands-On Exercise

Open [`learn/exercises/lesson_03.ex`](../exercises/lesson_03.ex) and implement the core embedding, similarity, fusion, and caching mechanics of `BumblebeeBot`:

1. `masked_mean_pool_l2/2` — Given token hidden states `{B, L, D}` and token attention mask `{B, L}` (1.0 for real tokens, 0.0 for padding), compute masked mean pooling across axis `1` and L2-normalize each vector to unit norm (safe against all-zero vectors with `eps = 1.0e-12`).
2. `fuse_text_embeddings/4` — Implement the exact `BumblebeeBot` fusion layer in `defn`: compute exact cosine similarity `{B, K, 1}` between L2-normalized `obs_e` `{B, E}` and `opt_e` `{B, K, E}`, broadcast `obs_p` `{B, D1}` across `K`, and concatenate `[opt_p, obs_p_broadcast, cos_sim]` along the last axis.
3. `normalize_text/2` — Strip object IDs (`[#123]`), collapse repeated whitespace, trim, and slice to `max_chars`.
4. `memoized_encode/3` — Given an ETS table, a batch encoder callback `encode_batch_fn.(missing_texts) -> [vec]`, and an input list of raw texts, normalize texts, call `encode_batch_fn` **only once** with deduplicated cache-miss texts, cache results in ETS, and return embeddings in the original order (verifying exact batch-call count!).

Run the automated verifier:

```sh
mix preme_ml.learn --lesson 3
```

When all tests pass, continue to **[Lesson 04 — Rung 4: Tactical Search Meets Learning](04_tactical_search.md)**.

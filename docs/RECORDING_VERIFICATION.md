# Local teacher recordings

Use clean PREME and preme-agents checkouts at the revisions in
`PremeMl.RecordingGate.production_revisions/0` and its approved card store.
Set PREME_PATH and PREME_AGENTS_PATH to those checkouts. Use a clean
preme-ml checkout and the locked packages from the local Hex cache.

```elixir
PremeMl.Bench.run_series(matches, setup, local_teacher, opponent,
  record_dir: dir, seed_base: fresh_seed, pairs_per_matchup: 1)
games = PremeMl.RowCheck.check_batch!(dir, {matches, setup})
%{train_rows: train, val_rows: val} = PremeMl.RowCheck.load!(dir, setup[:card_store])
```

Give each series its own directory. Use local teachers with a local or
heuristic opponent. Identical profiles play once per deal. Two different
profiles also exchange seats. The deal (matchup ID and seed) determines
the split. ExpertIteration accepts a directory for each of `:anchor_rows`
and `:val_rows` and loads the respective split. Treat private attempt
bundles, rows and receipts as trusted local files. Never decode external ETF.

## What the checks cover

* Recording checks the clean revisions and running module identities at
  both boundaries. It builds the two Git archives offline once per revision
  pair and compares PREME, preme-agents, yamerl and yaml_elixir against
  loaded code. Extra modules outside that reference go unnoticed.
* Certification binds the compressed replay to its v4 attempt bundle,
  checks provenance and store, rejects scripts and findings, verifies
  a decisive outcome, and replays attempts including cancellation.
  Test recordings have a separate fixture route and cannot qualify.
* Each game must have a known matchup and complete replay. Unknown seat
  options, mismatched questions, actions or observations stop extraction.
  Substitutions, rollbacks, heuristic actions and unsupported decisions
  supply no labels. Duplicate matchup, seed and action histories fail.
* For supported local decisions RowCheck independently replays engine
  attempts. It compares player life, counters, mana pool, hand and library
  sizes, turn and priority, visible object IDs and characteristics, attachments,
  attacks and blocks, question source, earlier assignments, step count,
  actions, selection, conditional odds and result. It trusts recorded raw
  answers. Fixed games also ask their deterministic scorer directly.
* A successful check saves the exact splits in checked-rows.etf. The
  row-check.json receipt binds the file hash, writer revision and cleanliness,
  store digest, replay list, replay hashes and certification receipts. A
  failed recheck invalidates the prior output. Loading verifies these bindings,
  rejects a dirty writer and rechecks each recording's eligibility.

## Limits

The checker does not rederive projection prompt metadata, printed rules,
derived mana supply, stack source and target edges or every derived ability
flag. Unsupported visibility patterns can cause refusal. Hashes assume a
trusted writer and local filesystem. They cannot authenticate a rewritten
receipt. The ML checkout stamp records Git status and does not compare
loaded ML modules with a clean build. Trainer.train accepts in-memory rows
for self-play and cannot establish their origin.

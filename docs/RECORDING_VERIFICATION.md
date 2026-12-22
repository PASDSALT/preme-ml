# Training from recorded games

Use `PremeMl.Bench.run_series/5` with `record_dir:` to save the replay, private
PREME v4 attempts and an adjacent `.json.gz.verification.json` receipt. Each
mirrored game has its own bundle directory. Keep the attempt files private.
A completed benchmark game can be ineligible for training.

`PremeMl.Dataset.extract/2` returns skipped paths and reasons in `:rejected`,
and per-reason decision drop counts in `:skipped` and `:stats` (including
multi-step `sub_decisions` counted separately under `:multi_step`).
`PremeMl.NativeNN.TeacherBridge.extract_replays/3` checks the suite's card store
digest and reports failures in `:status_counts`. Any divergence or fallback
discards the whole teacher game. Both extractors split strictly by deal
`(matchup_id, seed)` via `PremeMl.Dataset.split_for_deal/3`. Defaults exclude
recovered decisions. Rolled-back decisions are always excluded. Previously
exported datasets need rebuilding to get these checks.

For an existing trusted pair, run the verifier before extraction.

```elixir
:ok = PremeMl.RecordingGate.certify(replay_path, bundle_path, setup[:card_store])
ds = PremeMl.Dataset.extract([run_dir])
IO.inspect(ds.rejected)
```

The verifier checks identity, recorded outcome and length, joins decision IDs
and actions to attempts, checks rollback annotations and uses PREME to replay
the v4 bundle. A receipt caches that result for the exact replay bytes. Keep
it together with the replay and re-certify after changing engine or verifier.
The cache assumes trusted local files. Do not load third-party ETF bundles.
An older replay without matching v4 attempts remains usable for viewing.
It cannot qualify for this training path by itself.

Native recording replays finished games before emitting rows. The checks apply
when generating examples. They do not independently verify arbitrary arrays
passed directly to a trainer.

Version 2 receipts invalidate cached approvals from before the scripted-game
and mana rollback checks. Re-certify trusted pairs before extraction. An
override callback marks the entire recording as scripted even if all choices
happen to agree with the policy. For changed choices the replay also retains
the original proposal. Certification rejects either marker. Older files may
lack both markers. Only re-certify legacy games with known policy provenance.

A nested payment can replay cleanly while assigning a cancellation to the
wrong decision. For histories with explicit mana activation and cancellation,
file certification and native verification replay through the last cancellation.
They compare each raw mana cancellation's object and ability to the action at
the reported root. A mismatch rejects the game as `:mana_rollback_mismatch`.
This check cannot establish the complete set of reversed children or tell
apart repeated activations with the same object and ability.

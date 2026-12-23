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

Version 3 receipts require clean, approved `preme` and `preme-agents` provenance
stamps in both the v4 bundle (`meta.provenance`) and the `.verification.json`
receipt, invalidating older v1/v2 receipts and unstamped or dirty-checkout
recordings. Approved revisions are listed in one place in `PremeMl.RecordingGate`.
An override callback marks the entire recording as scripted even if all choices
happen to agree with the policy. For changed choices the replay also retains
the original proposal. Certification rejects either marker.

`Preme.Playtest.Session` assigns each manual mana activation a private
`activation_id` and unwinds cancellations directly from PREME's
`ActionCancelled.reversed_mana_abilities`. `Preme.Playtest.Reproducer.verify_bundle/2`
replays every attempt through `Session` and checks exact `:outcome` equality
(including both `root_attempt` and `rolled_back_attempts`), so file certification
and native verification use PREME's answer directly without a separate
object/ability comparison pass.

# Training from recorded games

Use `PremeMl.Bench.run_series/5` with `record_dir:` to save the replay, private
PREME v4 attempts and an adjacent `.json.gz.verification.json` receipt. Each
mirrored game has its own bundle directory. Keep the attempt files private.
A completed benchmark game can be ineligible for training.

Record from clean checkouts with the locked Hex packages in the local cache.
The first recording in a VM builds Git archives of both commits offline,
then compares executable module identities for PREME, PREME Agents, yamerl
and yaml_elixir. Later games reuse that reference for the same revisions.
Both recording boundaries check the running code and Git status. The stamp
includes `build_check: :verified`. The test fixture marker cannot qualify
a production recording.

Run the independent check on a complete local teacher batch before extraction.
Use the same matchups and setup as the recorder.

```elixir
games = PremeMl.RowCheck.check_batch!(run_dir, {matches, setup})
IO.inspect(Enum.sum_by(games, & &1.rows))
ds = PremeMl.Dataset.extract([run_dir])
PremeMl.Dataset.save!(ds, dataset_path)
digest = Preme.CardStore.snapshot_digest(setup[:card_store])
PremeMl.Dataset.load!(dataset_path, digest)
```

Each game must pass certification and complete bridge replay. Unsupported seat
overrides identify the seat and option. A changed observation or question
invalidates even a skipped prompt. For local decisions the checker replays
engine attempts and compares the viewer, turn, step, result, available actions,
selected answer and probabilities with the recorded raw offers and answers.
Combat checks use the conditional odds after each preceding assignment.
A successful check writes `row-check.json` with counts by kind and hashes of
every replay and verification receipt. A failed check invalidates that result.
Keep refused games out of the batch presented for admission.

Dataset extraction rejects an absent or stale check and any dropped source.
Loading a saved dataset requires its checked replay hashes, an approved
revision pair for every source and the current card-store digest. Pass
`card_store: setup[:card_store]` to both chunk training APIs.

Both extractors split by deal `(matchup_id, seed)`. Recovered decisions are
excluded by default. Rolled-back decisions are always excluded. The bridge
reports failures in `:status_counts` and both extractors report skip counts.

The verifier checks identity, recorded outcome and length, joins decision IDs
and actions to attempts, checks rollback annotations and uses PREME to replay
the v4 bundle. The bundle must contain the SHA-256 digest of the compressed replay in `meta.replay_sha256`. A receipt caches that result for the exact replay bytes. Keep
it together with the replay and re-certify after changing engine or verifier.
The cache assumes trusted local files. Do not load third-party ETF bundles.
An older replay without matching v4 attempts remains usable for viewing.
It cannot qualify for this training path by itself.

Native recording replays finished games before emitting rows. The checks apply
when generating examples. They do not independently verify arbitrary arrays
passed directly to a trainer.

Version 4 receipts require clean, approved `preme` and `preme-agents` provenance
stamps in the replay, the v4 bundle (`meta.provenance`) and the `.verification.json`
receipt, invalidating older receipts and unstamped or dirty-checkout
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

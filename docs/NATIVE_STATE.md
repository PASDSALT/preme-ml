# Engine-native decisions

The local scoring callback receives a player projection, a set of indexed
choices and the legal context. Use the typed action value to resolve a
source or target. Object IDs are temporary join keys and must never be
fed to the model as scalar inputs.

```elixir
graph = PremeMl.NativeState.graph(req)
# Each entry uses the same option key as the corresponding prompt.
actions = graph.actions
previews = PremeMl.NativeTransition.previews(req)
rows = PremeMl.NativeState.rows(req, previews)
```

Use this path for supported single choices and mulligans. Keep an existing
policy for other prompts. The graph includes typed attack and block plans,
target and attachment edges, controller and owner, hand and public cards,
known opponent cards and public deck counts. A face-down card uses a
generic representation. Estimates of cards remaining can be inaccurate
after copying cards, moving them between zones or changing control.

The experimental fixed-size rows pool source and target features and
include color supply, hand composition, open deck counts, public history
and optional transition features. Pooling discards some structure such
as the exact pairing of multi-block assignments. Card names are hashed
into small count vectors and can collide. This experiment is intended
for known decks. It makes no claim of generalization to new cards.

For a priority choice the optional preview applies each legal action to
the same sample from the local harness determinizer, including automatic
mana payment. The first number indicates a successful step. The rest
measure changes to life, hand size, stack, board size, tapped count and
power. The engine stops at the next decision. Pending targets or responses
may change the eventual effect. A missing preview is ten zeros.

## Recording and training

Newer recorder builds attach the full `choice_probabilities` map,
`chosen_key` and `summoning_sick_ids` to single-choice decisions.
A model's top probability and the final selected action may differ.
The extractor uses the probabilities keyed to prompt criteria and
restores publicly inferred summoning sickness. Binary features use the
original instructions when available. Indexed source links resolve
same-name copies by ID. Keywords are sorted to make embeddings stable
across processes.

Old recordings lack these fields. The compatibility path for unkeyed
choices is approximate and can mislabel similar attack plans. For new
training, check for keyed distributions in the actual recording.
When reconstructing old games, first verify matching observations and
questions. Use `NativeState.labels/2` only with the corresponding indexed
engine items. Discard ambiguous, incomplete or diverged decisions.

These fixes change model inputs. Regenerate training examples and
evaluate old checkpoints before comparing them to prior benchmarks.
The optional native ranker is separate from standard EntityLink inference.

The default dependency pin predates indexed recording. To record new
examples with a local checkout containing that change, set
`PREME_AGENTS_PATH` to its absolute directory before compiling and
running the harness. Leave it unset to use the published pin. For example,
with sibling checkouts, run these commands.

```sh
export PREME_AGENTS_PATH="$(cd ../preme-agents && pwd)"
mix deps.get
mix test
```

# Engine-native players

This is the entry point for new structured policies. The standalone Mix
project depends directly on PREME. Training and inference work with
PREME Agents, Nx, Bumblebee, HTTP clients for hosted models and model
weights absent from the application path.

## Run a complete example

Requires a local PREME checkout at commit `62ccc6f` or later via `PREME_PATH` (the GitHub `ref:` pin in `native/mix.exs` stays unchanged until `62ccc6f` is published; `preme_native` fails at application startup if given an older PREME).

From the repository root, run the following commands.

```sh
cd native
PREME_PATH=../../preme mix test
PREME_PATH=../../preme mix run examples/play.exs
```

[The example](examples/play.exs) builds a synthetic card store, records
a game, fits a small CPU policy and plays it on a different deal. No
provider configuration, oracle download, pretrained weights or GPU are
needed. The parent preme-ml project also includes this package as a path
dependency. Run the tests inside native/ separately.

## Write a policy

The only model contract is a function from a request to a list of logits
in the same order as the choices. All choices are scored, including
when there are more than 16. The adapter uses the first maximum and
submits the corresponding original engine term. No generated option
keys, text parsing, tokenizer, top-k display list or probability-to-label
join intervene.

```elixir
alias PremeMl.Native

scorer = fn request ->
  Enum.map(request.actions, fn
    {:play_land, _} -> 3.0
    {:play_land, _, _} -> 3.0
    {:cast_spell, id, _} -> 1.0 + (request.state.nodes[id][:mana_value] || 0) / 10
    :pass_priority -> 0.0
    _ -> -1.0
  end)
end

# decks maps two atom player IDs to expanded lists of CardDefinition
# structs. The store and decks belong to the runner.
policies = %{a: Native.seat(scorer), b: Native.seat(:teacher)}
game = Native.play(store, decks, policies, seed: 88)
```

The example scorer illustrates priority choices. A real policy should
also handle each request kind. Any other PREME playtest policy can
occupy the other seat. Native.play/4 uses PREME's playtest runner, so
its results are a separate series from historical recorder benchmarks.

### What crosses the boundary

- The engine projects a seat's view and filtered recent events. The
  [state builder](lib/preme_ml/native/state.ex) keeps the player's hand,
  public zones, legally visible library tops, prompt reveals, mana pools,
  costs, counters, turn and timing, stack order and combat, attachment,
  source and target edges. No fixed card budget applies. Opponent hands
  contribute counts. Search prompts include only eligible revealed
  cards. A scorer receives neither the store nor the full engine state.
- The graph uses object IDs as join keys. Ability IDs distinguish
  activations on a single object. Use these keys for gathering features,
  never as magnitudes or permanent card identities. The version 1 graph
  exposes live characteristics separately from printed mechanics.
- The pinned engine projects ability descriptions. The adapter discards
  prose and uses exact public card names as store keys to recover typed
  printed operations and costs. This lookup is skipped for tokens and
  face-down cards. Unmatched faces, copies and granted abilities may lack
  a corresponding printed operation. Printed effects do not establish
  what will resolve. The graph omits string operands in compiled effects.
  The runner retains the last 12 filtered events. Summoning sickness
  is available only if supplied by the view. No hidden-world sampler,
  search or persistent opponent belief model is built into this policy.
- Each request contains state, kind, source, assigned and actions.
  Priority actions retain their exact engine tuples. Mana payment
  belongs to PREME's payment planner. Mana-only activations and
  concessions are omitted. Combat decisions are per participant, with
  earlier assignments available, and at most one attacker per blocker.
  Object selection and ordering use sequential choices without
  replacement. A nil option means hold or finish. PREME validates the
  joint answer and may reject it.
- [Choices](lib/preme_ml/native/choices.ex) defines coverage. Other
  prompts such as trigger ordering, multiple targets, some modes and
  multi-card scry use the engine heuristic. Pass an on_delegate callback
  to seat/2 to count them. The teacher is PREME's local heuristic.
  The runner also handles forced moves. None of those routines sends
  prompts to an external model.

### Training

```elixir
{:ok, capture} = Native.record(store, decks, %{a: :teacher, b: :teacher}, seed: 44)
model = Native.Ranker.fit(capture.rows)
seat = Native.seat(model)
```

[Record](lib/preme_ml/native/record.ex) checks submissions against the
committed engine action log. A completed game with a prompt retry, a
cancelled payment or a mismatched submission returns an error with
diagnostics and no training rows. This conservative filter can introduce
selection bias. Direct on_decision callbacks are provisional. Each
accepted row contains the original structured request, full probability
vector, zero-based selected index and answer. Split games by deal
before training. The returned game log and combined rows contain
both perspectives. Never feed them to a live player.

[Ranker](lib/preme_ml/native/ranker.ex) is a small sparse softmax
regression baseline. It consumes only a subset of the graph. It is
intended to validate the data flow. The older models still require
their original encoders and checkpoints.

## Graph neural policy

Run `mix run examples/play.exs graph` to fit the graph policy and play
one fresh deal. The linear ranker remains the default example. The two
models use the same typed actions, trace format and native seat interface.

```elixir
alias PremeMl.Native.GraphPolicy

model = GraphPolicy.fit(capture.rows, width: 16, epochs: 6, rate: 0.025, seed: 111)
seat = Native.seat(GraphPolicy.scorer(model))
```

[Graph.encode/1](lib/preme_ml/native/graph.ex) creates a sparse feature
list per player and card. It sends features across each visible link in
both directions, marking each message by direction and relation. For
example, a blocker receives the power of the attacker it blocks. Partial
assignments from the current prompt add temporary links. The encoder
uses the same action roles as the linear model.

[GraphPolicy](lib/preme_ml/native/graph_policy.ex) applies a shared tanh
layer to these inputs, pools node activations with inverse square root
scaling, and adds phase, turn, event and decision context. Each candidate
combines this context with its own features and the source and target
activations. Learned gates depend on the action verb. A second tanh
layer and shared linear readout produce one logit per candidate. The
trainer minimizes cross-entropy using the saved probability vectors.
It shuffles examples with a private seed and uses a learning rate
proportional to the inverse square root of the epoch number.

This is a one-hop CPU baseline. It encodes selected numeric attributes,
costs, colors, keywords and top-level effect tags. It does not execute
the effect tree. New feature keys have zero weight at inference. Some
distinct actions can still score identically. Evaluation should check
sensitivity to the first-maximum tie rule and separate imitation from
performance on fresh deals.

## Training on simulated outcomes

Run `mix run examples/play.exs rollout` for a small example. Given a
fresh successful `Native.record/4` result, reuse the same store, expanded
decks and turn order. Supply a separate seed for hidden cards.

```elixir
{rows, stats} = Native.Rollout.label(store, decks, recording, seed: 907)
model = Native.GraphPolicy.fit(rows)
```

The recorder maps each row to a step in the engine log. Replay checks
the player's view and the original result. By default the labeler samples
up to six decisions from turn three onward, spreading them across priority,
targeting, attacking and blocking. It varies one combatant per joint
decision, keeping the other assignments fixed. Use `positions: :all`
to cover all eligible steps or combine it with `indices: [i, j]` to
revisit specific zero-based rows.

Each alternative gets the same three sampled worlds. The sampler shuffles
the player's library and pools the opponent's hand and library, preserving
hand size and visible library tops. This assumes known deck composition
and approximates hidden information using the current view. It ignores
earlier reveals, scry decisions and evidence from opponent play. Other
hidden zones stay fixed. Only the simulator has access to hidden cards.

The heuristic plays both sides to completion. Average points (win 1,
draw 0.5, loss 0) become softmax targets at temperature 0.25. Equal
averages across all actions or any failed branch, including exceeding
800 steps, preserve the original row. Configure these defaults with
`worlds`, `temperature` and `max_steps`. Inspect `stats[i].status` for
`:changed`, `:tie` or `:incomplete`. A changed distribution can still
favor the original action. The returned training rows mark the first
maximum as selected. Keep `recording.rows` for the actual game history.

# Engine-native players

This is the entry point for new structured policies. The standalone Mix
project depends directly on PREME. Training and inference work with
PREME Agents, Nx, Bumblebee, HTTP clients for hosted models and model
weights absent from the application path.

## Run a complete example

From the repository root, run the following commands.

```sh
cd native
mix deps.get
mix test
mix run examples/play.exs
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

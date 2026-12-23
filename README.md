# PREME ML

The native model scores decisions and predicts game outcomes with Nx, EXLA and Axon.
The standalone `native/` project encodes visible state, card abilities and legal actions.
`PremeMl.NativeNN` contains the trainer, runtime, search and expert iteration.

Run `mix deps.get` and `mix test` here and separately in `native/`.
For local development set PREME_PATH and PREME_AGENTS_PATH to the matching clean
checkouts. Run `mix preme_ml.playtest --demo --pairs 4` for heuristic deck testing.
See [recording verification](docs/RECORDING_VERIFICATION.md) before using recordings.

The former dataset, five bots, lessons and exercises last shipped together at
`ea179ca`. See [historical results](docs/ELIXIR_ML_RESULTS.md).

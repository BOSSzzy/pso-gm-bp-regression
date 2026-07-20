# Repository Guidelines

## Project Structure & Module Organization

The MATLAB package lives in `+psogmbp/`. Its supported entry points are
`psogmbp.fit` and `psogmbp.predict`; shared implementation details belong in
`+psogmbp/private/`. Keep the runnable engineering workflow in
`examples/run_excavation_example.m`, the anonymous fixture in
`data/excavation_monitoring.csv`, and automated checks in `tests/`. Do not
commit generated figures except the two README examples in `results/`; never
commit trained networks, MATLAB caches, or other experiment output.

## Development and Test Commands

Run commands from the repository root with MATLAB R2020b or newer and Deep
Learning Toolbox installed:

```matlab
run("examples/run_excavation_example.m")  % train and plot the held-out example
results = runtests("tests");              % run all automated checks
assert(all([results.Passed]));             % fail a batch job on test failure
```

Use small `SwarmSize`, `MaxIterations`, and `Epochs` overrides in tests. Keep
the documented defaults for real experiments.

## Coding Style & Naming Conventions

Use four-space indentation, one primary function per `.m` file, and local
functions for logic used by only one caller. Name functions and variables in
`lowerCamelCase`; package APIs remain `fit` and `predict`. Prefer matrix
operations and MATLAB built-ins, including `A \ b` instead of explicit matrix
inversion. End statements that should not print with semicolons. Public
functions require a concise help comment.

## Testing Guidelines

Use MATLAB `functiontests` in files named `test_*.m`. Seed stochastic training
explicitly and verify behavior rather than exact learned weights. Cover input
validation, finite output, dimensions, deterministic reruns, and the identity
`Prediction = Trend + Residual`. Never use the final seven example rows during
training, validation, or PSO fitness evaluation.

## Data and Reproducibility

Treat row order as time order. Fit normalization only from data passed to
`fit`; future feature rows must remain unseen until `predict`. Keep research
data flat, numeric, UTF-8, and documented by column. Do not add identifiable
project information or legacy spreadsheets.

## Commits & Pull Requests

Use short imperative subjects such as `Add deterministic hybrid model test`.
Keep commits focused. Pull requests should describe algorithmic changes, list
the MATLAB verification command, and include metric or plot comparisons when
prediction behavior changes.

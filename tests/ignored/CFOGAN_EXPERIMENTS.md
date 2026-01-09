# CF-OGAN Experiment Script Overview

This document describes what `cfogan_experiment_runs.py` does and how the
experiment flow works.

## Purpose

The script runs CF-OGAN (transfer-learning) or baseline (non-transfer) falsify
experiments over multiple benchmarks, formulas, and model revisions. It
collects results, writes CSV summaries, and optionally stores model checkpoints
for transfer learning between revisions.

## High-level flow

1. Parse CLI arguments (benchmarks, seed, replicas, verbose, algorithm type).
2. For each benchmark:
   - Build the list of model files (original + mutated revisions).
   - Load the STL formulas for that benchmark.
   - Run experiments across replicas, formulas, and model revisions.
3. For each replica, formula, and model revision:
   - Set a deterministic seed for reproducibility.
   - Build parameter sets (base or transfer, depending on model index).
   - Instantiate a `ContinousFalsificationAlgorithm` test suite generator.
   - Run `falsify` with a fixed execution budget.
   - Persist weights if transfer learning is enabled.
   - Persist the critical-result dataframe to a pickle.
   - Append a row to the cumulative results CSV.

## Key components

### Parameter selection

- `parameters.get_parameters(...)` creates a base CF-OGAN parameter set for the
  current budget, network type, and random search schedule.
- `modify_parameters(...)` wraps transfer logic:
  - For model index 0, it uses base parameters.
  - For model index > 0, it calls `build_transfer_parameters(...)` to expand the
    network and attach pretrained weights for transfer learning.

### Transfer learning helpers

The script now delegates transfer logic to the framework helpers in
`stgem.testsuitegenerator.cfogan.helpers`:

- `build_transfer_parameters(...)`: expands generator/discriminator architecture
  by appending adaptation layers, sets warm-up to 0, and inserts pretrained
  weight paths.
- `pretrained_weight_paths(...)`: constructs the checkpoint paths for the
  current replica/formula/model.
- `save_cfogan_weights(...)`: saves generator and discriminator weights after
  each model run so the next revision can load them.

### Test execution

For each configuration, the script does:

- `falsify(...)` with `ExecutionCount(iteration_budget)` and the configured
  test suite generator. It uses a sampling period that depends on the
  benchmark (shorter for NN/PM).
- After the run, it computes whether the formula was falsified based on the
  minimum robustness in the critical results dataframe.

### Output files

- CSV summary: written under `tests/ignored/results/csv/`.
- Pickle files: written under `tests/ignored/results/pickles/` by replica,
  benchmark, and formula.
- Transfer checkpoints: written under `tests/ignored/pretrained_models/`.

## Notes

- The `--type` flag controls whether transfer learning is enabled (`cfogan`) or
  the baseline non-transfer flow is used (`baseline`).
- The random search proportion and theta constant can be adjusted per model
  index to bias the search differently for transfer runs.

## Minimal CLI usage

```
python tests/ignored/cfogan_experiment_runs.py --benchmarks AT --replicas 1
```

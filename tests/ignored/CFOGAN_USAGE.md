# CF-OGAN Usage Guide

This document explains how to configure and run CF-OGAN, including all available
parameters exposed by the test suite generator and the parameter presets.

## 1) Core entrypoint

Use the CF-OGAN test suite generator directly with `falsify`:

```python
from stgem.limit import ExecutionCount
from stgem.task import falsify
from stgem.testsuitegenerator import parameters
from stgem.testsuitegenerator.cfogan import ContinousFalsificationAlgorithm

params = parameters.get_parameters(
    identifier="cf",
    execution_budget=1000,
    network_type="dense",
    random_search_proportion=0.08,
    theta_constant=0.15,
)

cfogan = ContinousFalsificationAlgorithm(
    parameters=params,
    adaptation_mode="both",
    freeze_except_last=True,
    shrink_factor=0.9,
    verbose=False,
)

falsify(
    sut=my_sut,
    formula="y1 > 10",
    limit=ExecutionCount(1000),
    test_suite_generator=cfogan,
)
```

CLI usage (scripted experiment runner):

```bash
python tests/ignored/cfogan_experiment_runs.py --benchmarks AT --replicas 1
```

Baseline (non-transfer) CLI run:

```bash
python tests/ignored/cfogan_experiment_runs.py --type baseline --benchmarks AT --replicas 1
```

Pickle output selection (counterexamples vs. full results):

```bash
python tests/ignored/cfogan_experiment_runs.py --pickle-mode counterexamples
python tests/ignored/cfogan_experiment_runs.py --pickle-mode full
```

`counterexamples` saves only the counterexample dataframe (`cr`), while `full`
saves the entire `(cr, ar, tsg)` tuple using `dill`.

## 2) Test suite generator parameters (CF-OGAN)

`ContinousFalsificationAlgorithm(...)` accepts the following keyword parameters:

- `sut`: Optional `SystemUnderTest` instance to bind immediately (equivalent to
  passing it via `setup`).
- `goal`: Optional `Monitor` instance to bind immediately (equivalent to
  passing it via `setup`).
- `limit`: Optional `Limit` instance to bind immediately (equivalent to passing
  it via `setup`).
- `parameters`: Full parameter dictionary (from `parameters.get_parameters`).
- `generator_parameters`: Optional override for generator parameters (merged into
  `parameters["generator_parameters"]`).
- `model_parameters`: Optional override for model parameters (merged into
  `parameters["model_parameters"]`).
- `freeze_except_last`: Whether to freeze all but the newest adaptation layers
  during transfer learning. Default: `True`.
- `generator_pretrained`: Path to generator checkpoint for transfer learning.
- `discriminator_pretrained`: Path to discriminator checkpoint.
- `adaptation_mode`: One of `"both"`, `"generator"`, `"discriminator"`.
- `random_search_proportion`: Optional override for initial random search
  proportion. NOTE: currently read from `parameters`.
- `shrink_factor`: Controls how new adaptation layer sizes shrink vs. base.
- `pretrained_root`: Root directory for auto transfer/save weights.
- `replica_idx`: Replica index used for auto weight paths.
- `formula_idx`: Formula index used for auto weight paths.
- `model_idx`: Model revision index used for auto weight paths.
- `auto_transfer`: Enable automatic loading of previous revision weights.
- `auto_save_weights`: Enable automatic saving of current weights.
- `verbose`: Enable verbose logging.

## 3) Parameter preset builder

Use `parameters.get_parameters(...)` to construct the CF-OGAN presets:

```python
from stgem.testsuitegenerator import parameters

params = parameters.get_parameters(
    identifier="cf",
    execution_budget=1000,
    network_type="dense",          # "dense" or "convolution"
    random_search_proportion=0.08,
    theta_constant=0.15,
)
```

Important keys in the returned dict (from the CF preset):

- `execution_budget`: Total budget.
- `random_search_proportion`: Portion of budget used for initial random search.
- `random_search`: Random search strategy (usually `"lhs"`).
- `lhs_samples`: Number of LHS samples used in initial exploration.
- `random_exploration_probability`: Probability of switching to random explore.
- `exploration_warm_up`: Number of steps before exploration can start.
- `reset_each_training`: Whether to reset models each training round.
- `train_delay`: How often to train the model.
- `generator_parameters`: Generator sampling and training settings.
- `model_parameters`: Network architecture and training settings.

## 4) Transfer-learning helpers

The CF-OGAN helpers in `stgem.testsuitegenerator.cfogan.helpers` support
transfer learning across model revisions:

### Build transfer parameters

```python
from stgem.testsuitegenerator.cfogan import build_transfer_parameters

transfer_params = build_transfer_parameters(
    base_parameters=params,
    model_idx=1,
    replica_idx=0,
    formula_idx=0,
    shrink_factor=0.9,
    adaptation_mode="both",
    pretrained_root="pretrained_models",
)
```

What it does:

- Expands generator/discriminator architectures by appending adaptation layers.
- Sets `exploration_warm_up = 0` for transfer models.
- Injects `generator_pretrained` and `discriminator_pretrained` paths.

### Pretrained weight paths

```python
from stgem.testsuitegenerator.cfogan import pretrained_weight_paths

gen_path, disc_path = pretrained_weight_paths(
    pretrained_root="pretrained_models",
    replica_idx=0,
    formula_idx=0,
    model_idx=0,
)
```

### Save weights after a run

```python
from stgem.testsuitegenerator.cfogan import save_cfogan_weights

save_cfogan_weights(
    tsg=cfogan,
    generator_path=gen_path,
    discriminator_path=disc_path,
)
```

## 5) Transfer-learning workflow example

```python
from stgem.testsuitegenerator import parameters
from stgem.testsuitegenerator.cfogan import (
    ContinousFalsificationAlgorithm,
    build_transfer_parameters,
    pretrained_weight_paths,
    save_cfogan_weights,
)

base = parameters.get_parameters(
    identifier="cf",
    execution_budget=1000,
    network_type="dense",
)

# Rev 1: baseline training
cfogan = ContinousFalsificationAlgorithm(parameters=base)
run_revision(cfogan, sut_rev1)
paths = pretrained_weight_paths(pretrained_root="pretrained_models", replica_idx=0, formula_idx=0, model_idx=0)
save_cfogan_weights(tsg=cfogan, generator_path=paths[0], discriminator_path=paths[1])

# Rev 2: transfer learning
rev2 = build_transfer_parameters(base_parameters=base, model_idx=1, replica_idx=0, formula_idx=0)
cfogan = ContinousFalsificationAlgorithm(parameters=rev2, adaptation_mode="both", freeze_except_last=True)
run_revision(cfogan, sut_rev2)
```

## 6) Notes

- If `parameters` is provided, it controls the generator/model config; direct
  arguments like `generator_parameters`, `model_parameters`, and
  `random_search_proportion` are merged into it.
- For convolutional discriminators, adaptation is applied to feature maps and
  kernel sizes; for dense discriminators, adaptation appends hidden layers.
- `shrink_factor` reduces the size of each added adaptation layer.

## 7) Defaults

- If `parameters` is omitted, `ContinousFalsificationAlgorithm` will build
  default CF parameters internally.
- Transfer learning defaults to on: if `model_idx > 0` and a previous checkpoint
  exists under `pretrained_root`, the weights are loaded automatically.
- Weight saving defaults to on: weights are saved to the auto-generated paths
  under `pretrained_root` after each run.

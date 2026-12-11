# Definition

The `BayesianOptimization` (BO) generator selects tests with Bayesian optimization. A Gaussian process (GP) surrogate
is fitted to the executed tests and their objectives (robustness), and the next test is the one that maximizes an
acquisition function. Objectives are minimized, so the generator searches for tests with low robustness; a test with
objective 0 falsifies the requirement.

BO needs no training data before the search and is sample-efficient: it suits expensive systems under test with
low-dimensional inputs and budgets of up to a few hundred tests. Fitting the GP costs O(N^3) in the number N of
executed tests, so each test is slower to generate than the previous one.

## Main Components

### 1. BayesianOptimization (TestGenerator)

- **Description**: Implements the Bayesian optimization loop. It inherits from `TestGenerator` and uses one `GP_Model`.
- **Key Points**:
    - `train` fits the GP to all the known inputs and objectives and records the best (lowest) objective so far.
    - `generate_next_normalized` evaluates the acquisition function on `n_candidates` random valid tests, refines the
      `n_local_restarts` best ones with L-BFGS-B inside `[-1, 1]^d` and returns the best test found. Refined tests that
      violate the search space constraint are discarded.
    - Before the first training, it returns a uniformly random valid test. In practice it is the exploit generator of
      a test suite generator whose explore generator (for example `RandomGenerator`) provides the initial tests.
    - Acquisition functions: expected improvement (`"EI"`, the default), probability of improvement (`"PI"`) and
      lower confidence bound (`"LCB"`, `mu - kappa * sigma`).

### 2. GP_Model (Model)

- **Description**: Wraps scikit-learn's `GaussianProcessRegressor`. It maps normalized inputs in `[-1, 1]^d` to the
  objective and predicts both its mean and its standard deviation.
- **Key Points**:
    - Matern (default, `nu = 2.5`) or RBF kernel scaled by a constant kernel, plus a white noise kernel.
    - One length scale per input dimension (ARD) by default, so that irrelevant inputs get long length scales.
    - The kernel hyperparameters are fitted again from scratch at each training, with `n_restarts_optimizer`
      restarts seeded from the search space RNG, so runs are reproducible.
    - `generate_test` samples uniformly from the input space; these samples are the candidates of the acquisition
      function.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `acquisition` | `"EI"` | Acquisition function: `"EI"`, `"PI"` or `"LCB"`. |
| `xi` | `0.01` | Exploration margin of EI and PI, in objective units. |
| `kappa` | `2.0` | Exploration weight of LCB. |
| `n_candidates` | `1000` | Random candidates on which the acquisition function is evaluated. |
| `n_local_restarts` | `5` | Best candidates refined with L-BFGS-B; 0 disables the refinement. |
| `invalid_threshold` | `10000` | Invalid candidates tolerated while sampling candidates. |

`GP_Model` parameters (pass them as `model_parameters`): `kernel` (`"matern"`), `nu` (`2.5`), `length_scale_bounds`
(`(1e-2, 1e2)`), `noise_level` (`1e-4`, 0 for a noise-free GP), `noise_level_bounds` (`(1e-8, 1e-1)`), `alpha`
(`1e-8`), `n_restarts_optimizer` (`2`) and `ard` (`True`).

## Usage

With `falsify`, BO is the exploit generator after 20% random tests:

```python
from stgem.task import falsify

falsify(sut, "y1 > 10", 100, exploit_generator="BO")
```

With an explicit test suite generator, for example 5% random tests and the LCB acquisition function:

```python
from stgem.testgenerator.bo import BayesianOptimization
from stgem.testgenerator.random import RandomGenerator
from stgem.testsuitegenerator import ExploreExploitOneGoal

tsg = ExploreExploitOneGoal(
    explore_generator=RandomGenerator(),
    exploit_generator=BayesianOptimization(parameters={"acquisition": "LCB"}),
    resources_for_exploration=0.05,
    resources_for_training=1.0,
)
```

## Class Hierarchy and Relationships

    BayesianOptimization (TestGenerator)
    │
    └── GP_Model (Model)
        └── sklearn.gaussian_process.GaussianProcessRegressor

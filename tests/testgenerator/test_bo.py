import numpy as np
import pytest

from stgem import RandomNumberGenerator, SearchSpace
from stgem.limit import ExecutionCount
from stgem.system.mo3d import MO3D
from stgem.task import as_Generator, falsify
from stgem.testgenerator.bo import BayesianOptimization, GP_Model
from stgem.testgenerator.random import RandomGenerator


def _objective(x):
    # Smooth function on [-1, 1]^3 with its minimum 0 at (0.5, -0.3, 0.2).
    return float(min(1.0, np.sum((x - np.array([0.5, -0.3, 0.2])) ** 2)))


def _run(generator, seed, n_init=10, n_total=30):
    ss = SearchSpace(input_dimension=3, rng=RandomNumberGenerator(seed=seed))
    random = RandomGenerator()
    random.setup(ss)
    generator.setup(ss)
    for n in range(n_total):
        if n < n_init:
            x, _, _ = random.generate_next_normalized()
        else:
            generator.train_on_search_space()
            x, _, _ = generator.generate_next_normalized()
        assert x.shape == (3,)
        assert np.all(x >= -1) and np.all(x <= 1)
        ss.record_normalized(x, _objective(x))
    return ss.known_outputs().min()


def test_bo_beats_random():
    bo_best = [_run(BayesianOptimization(), seed) for seed in range(3)]
    random_best = [_run(RandomGenerator(), seed) for seed in range(3)]
    assert np.mean(bo_best) < np.mean(random_best)
    assert max(bo_best) < 0.05


@pytest.mark.parametrize("acquisition", ["EI", "PI", "LCB"])
def test_bo_acquisitions(acquisition):
    best = _run(BayesianOptimization(parameters={"acquisition": acquisition, "n_candidates": 200}), seed=1)
    assert best < 0.2


def test_bo_unknown_acquisition():
    with pytest.raises(ValueError):
        BayesianOptimization(parameters={"acquisition": "foo"})


def test_bo_untrained_generates_valid_test():
    bo = BayesianOptimization()
    bo.setup(input_dimension=2)
    x, estimate, performance = bo.generate_next_normalized()
    assert x.shape == (2,)
    assert performance["N_invalid_tests_generated"] == 0


def test_bo_respects_constraint():
    # Only tests with x0 + x1 >= 0.5 are valid, but the objective pulls
    # towards (-1, -1).
    ss = SearchSpace(input_dimension=2, constraint=lambda x: x[0] + x[1] >= 0.5,
                     rng=RandomNumberGenerator(seed=0))
    bo = BayesianOptimization(parameters={"n_candidates": 200})
    bo.setup(ss)
    for _ in range(15):
        bo.train_on_search_space()
        x, _, _ = bo.generate_next_normalized()
        assert x[0] + x[1] >= 0.5
        ss.record_normalized(x, float(np.clip((x[0] + x[1] + 2) / 4, 0, 1)))


def test_bo_deterministic():
    assert _run(BayesianOptimization(), seed=5, n_total=15) == _run(BayesianOptimization(), seed=5, n_total=15)


def test_gp_model_untrained_prediction():
    model = GP_Model()
    model.setup(SearchSpace(input_dimension=2))
    mu, sigma = model.predict(np.zeros((4, 2)))
    assert mu.shape == (4,) and sigma.shape == (4,)


def test_falsify_bo():
    assert isinstance(as_Generator("BO"), BayesianOptimization)
    falsify(MO3D(), "y1 > 10", ExecutionCount(15), exploit_generator="BO", seed=0)

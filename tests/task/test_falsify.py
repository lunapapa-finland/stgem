import math

import pytest

from stgem.features import *
from stgem.limit import WallTime, ExecutionCount
from stgem.task import falsify
from stgem.testsuitegenerator.ogan import OGAN_TestSuiteGenerator


@pytest.mark.slow
def test_falsify(f1):
    # Falsify with a time budget for a maximum of 10 seconds.
    falsify(f1, "result>0", limit=WallTime(10) & ExecutionCount(1000))


def test_falsifyUsingRandom(f1):
    # Falsify using a uniform random generator.
    falsify(f1, "result>0", 100, exploit_generator="Random")


def test_s5():
    def f2(x: PiecewiseConstantSignal(piece_durations=[6] * 5, min_value=0, max_value=10)) \
            -> Signal(name="y", min_value=0, max_value=20):
        return [np.array(x) * 2]

    falsify(f2, "always[0,4] y<19", limit=50)


def test_s6():
    def f1(x: PiecewiseConstantSignal(piece_durations=[6] * 5, min_value=0, max_value=10)) \
            -> FeatureVector(features=[
                Signal(name="y", min_value=0, max_value=20),
                Signal(name="z", min_value=0, max_value=30)
            ]):
        return [np.array(x) * 2, np.array(x * 3)]

    falsify(f1, "always[0,4] y<19 and z < 25", limit=50)


def test_falsify_requires_limit(f1):
    # Regression: limit=None used to fail with a TypeError deep inside
    # falsify ("None & CriticalTestCount(1)").
    with pytest.raises(ValueError, match="needs a limit"):
        falsify(f1, "result>0")


def _sine_sut(x1: Real(min_value=0, max_value=2 * math.pi),
              x2: Real(min_value=0, max_value=2 * math.pi)) \
        -> Real('result', min_value=-10, max_value=610):
    return 300 - 101 * (math.sin(x1) + math.sin(2 * x2))


def test_falsify_robustness_threshold_name():
    # Regression: the argument was spelled 'robustness_thresshold', so the
    # documented name raised TypeError.
    critical, _, _ = falsify(_sine_sut, "result > 100", 60, robustness_threshold=0.2, seed=1)
    assert (critical["robustness"] <= 0.2).all()
    with pytest.raises(TypeError):
        falsify(_sine_sut, "result > 100", 60, robustness_thresshold=0.2, seed=1)


def test_falsify_threshold_reaches_test_suite_generator():
    # Regression: with a test suite generator the threshold only filtered the
    # returned tests; the generator kept its own (OGAN: 0.0) for stopping, so
    # falsify ran past the first critical test and returned many.
    critical, all_tests, tsg = falsify(_sine_sut, "result > 100", 60, robustness_threshold=0.2,
                                       test_suite_generator=OGAN_TestSuiteGenerator(), seed=1)
    assert tsg.robustness_threshold == 0.2
    assert len(critical) == 1
    # The run stopped at the first test with robustness <= 0.2.
    assert all_tests["robustness"].iloc[-1] <= 0.2
    assert (all_tests["robustness"].iloc[:-1] > 0.2).all()

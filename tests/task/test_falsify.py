import pytest

from stgem.features import *
from stgem.limit import WallTime, ExecutionCount
from stgem.task import falsify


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

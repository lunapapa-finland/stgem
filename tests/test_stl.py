import math
from stgem.features import FeatureVector, Real, Signal
from stgem.monitor.stl import robustness

def test_1():
    d= {
        "x1": 0,
        "x2": 10,
        "x3": 20
    }

    assert robustness(d,"x1>-10 and x2 < 15") == 5.0

def test_2():
    f=  FeatureVector(features=[
        Real("x1", min_value=0, max_value=10),
        Real("x2", min_value=0, max_value=20),
        Real("x3",  min_value=0, max_value=30)
        ])._set([5,3,10])

    assert robustness(f, "x1>-10 and x2 < 15") == 0.8
    assert robustness(f, "not (x1>-10 and x2 < 15)") == 0


def test_2():
    f=  FeatureVector(features=[
        Real("x1", min_value=0, max_value=10),
        Real("x2", min_value=0, max_value=20),
        Real("x3",  min_value=0, max_value=30)
        ])._set([5,3,10])

    assert robustness(f, "x1>-10 and x2 < 15") == 0.8
    assert robustness(f, "not (x1>-10 and x2 < 15)") == 0


# TODO Add tests with signals
# TODO Add a robustness signal method
import math

import numpy as np

from stgem.features import Real, RealVector, FeatureVector
from stgem.task import falsify


def f1(
        x1: Real(min_value=0, max_value=2 * math.pi),
        x2: Real(min_value=0, max_value=2 * math.pi),
        x3: Real(min_value=0, max_value=2 * math.pi)) \
        -> Real(min_value=0, max_value=300
                ):
    return 300 - 101 * (np.sin(x1) + np.sin(x2 * 2) + np.sin(x3 * 3))


def test_python_sut_1():
    falsify(f1, requirement="return>0", n=200)


def f2(x: RealVector(3, 0, 2 * math.pi)) -> Real(min_value=0, max_value=300):
    result = 300 - 101 * (np.sin(x[0]) + np.sin(x[1] * 2) + np.sin(x[2] * 3))
    return result


def test_python_sut_2():
    falsify(f2, "return>0", 50)



def test_python_sut_3():
    def f3(x: RealVector(3, 0, 2 * math.pi)) -> Real(name="result", min_value=0, max_value=300):
        # named return value
        result = 300 - 10
        return result

    falsify(f3, "result>0", 50)



def test_python_sut4():
    def f4(x: RealVector(3, 0, 2 * math.pi)) \
            -> FeatureVector(features=[
                Real(name="r1", min_value=0, max_value=300),
                Real(name="r2", min_value=0, max_value=300)
            ]):
        result = 300 - 110 * (np.sin(x[0]) + np.sin(x[1] * 2) + np.sin(x[2] * 3))
        return [result, x[2]]

    falsify(f4, " (r1 > 0) and (r2 > 0.5) ", 50)

def test_python_sut5():
    def f5(x: RealVector(3, 0, 2 * math.pi)) \
            -> FeatureVector(features=[
                Real(name="r1", min_value=0, max_value=300),
                Real(name="r2", min_value=0, max_value=300),
                FeatureVector("r3", features=[
                    Real(name="x0", min_value=0, max_value=300),
                    Real(name="x1", min_value=0, max_value=300)
                ])
            ]):
        result = 300 - 110 * (np.sin(x[0]) + np.sin(x[1] * 2) + np.sin(x[2] * 3))
        return [result, x[2], [x[0], x[1]]]

    falsify(f5, " (r1 > 0.3) and (r2 < 100) and (r3.x0 < 250) ", 50)
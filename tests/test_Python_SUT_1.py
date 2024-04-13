import numpy as np
import math
from stgem.featurevector import Real, RealVector
from stgem.teststrategy.task import falsify


def f1(
        x1: Real(min_value=0, max_value=2 * math.pi),
        x2: Real(min_value=0, max_value=2 * math.pi),
        x3: Real(min_value=0, max_value=2 * math.pi)) -> Real(min_value=0, max_value=300):

    result = 300 - 100 * (np.sin(x1) + np.sin(x2 * 2) + np.sin(x3 * 3))

    return result


def test_Python_SUT_1():
    falsify(f1, "return>0", 50)


def f2(x: RealVector(3, 0, 2 * math.pi)) -> Real(min_value=0, max_value=300):
    result = 300 - 100 * (np.sin(x[0]) + np.sin(x[1] * 2) + np.sin(x[2] * 3))
    return result


def test_Python_SUT_2():
    falsify(f2, "return>0", 50)


def f3(x: RealVector(3, 0, 2 * math.pi)) -> Real(min_value=0, max_value=300):
    result = 300 - 100 * (np.sin(x[0]) + np.sin(x[1] * 2) + np.sin(x[2] * 3))
    return result


def test_Python_SUT_3():
    falsify(f3, "return>0", 50)

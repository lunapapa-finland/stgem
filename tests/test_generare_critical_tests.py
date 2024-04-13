import numpy as np
import math

from stgem.budget import WallTime
from stgem.featurevector import Real
from stgem.teststrategy.task import generare_critical_tests


def f1(
        x1: Real(min_value=0, max_value=10*2 * math.pi),
        x2: Real(min_value=0, max_value=10*2 * math.pi),
        x3: Real(min_value=0, max_value=10*2 * math.pi)) -> Real("result", min_value=-10, max_value=300):

    result = 300 - 101 * (np.sin(x1) + np.sin(x2 * 2) + np.sin(x3 * 3))
    return result

import matplotlib.pyplot as plt
def test_generare_critical_tests():

    critical_tests, all_tests=generare_critical_tests(f1, "result>0", generator="WOGAN", budget= WallTime(15), robustness_threshold=0.02)

    ax = plt.figure().add_subplot(projection='3d')
    ax.scatter( critical_tests["x1"], critical_tests["x2"], critical_tests["x3"])
    plt.show()
    plt.scatter(critical_tests["x1"], critical_tests["x2"])
    plt.show()
    plt.scatter(critical_tests["x1"], critical_tests["x3"])
    plt.show()
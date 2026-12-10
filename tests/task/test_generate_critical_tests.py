import numpy as np

from stgem.features import Real
from stgem.limit import *
from stgem.task import generate_critical_tests


def f1(
        x1: Real(min_value=0, max_value=10 * 2 * math.pi),
        x2: Real(min_value=0, max_value=10 * 2 * math.pi),
        x3: Real(min_value=0, max_value=10 * 2 * math.pi)) -> Real("result", min_value=-10, max_value=610):
    result = 300 - 101 * (np.sin(x1) + np.sin(x2 * 2) + np.sin(x3 * 3))
    return result


def test_generare_critical_tests():
    generate_critical_tests(f1,
                            "result>0",
                            generator="WOGAN",
                            limit=TestCount(10),
                            robustness_threshold=0.2
    )


def test_default_generator_is_ogan():
    # The docstring promises OGAN; the default used to be pure random search.
    from stgem.testgenerator.ogan import OGAN

    _, _, tester = generate_critical_tests(f1, "result>0", limit=TestCount(5))

    assert isinstance(tester.exploit_generator, OGAN)

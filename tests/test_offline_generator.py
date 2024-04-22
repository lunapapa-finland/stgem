import math
import numpy as np

from stgem.budget import WallTime, Executions
from stgem.features import Real
from stgem.sut import as_SystemUnderTest
from stgem.teststrategy import OfflineTestGeneration


def f1(
        x1: Real(min_value=0, max_value=2 * math.pi),
        x2: Real(min_value=0, max_value=2 * math.pi),
        x3: Real(min_value=0, max_value=2 * math.pi)) \
        -> Real("result", min_value=-10, max_value=300):
    result = 300 - 101 * (np.sin(x1) + np.sin(x2 * 2) + np.sin(x3 * 3))
    return result


from stgem.generator.random import RandomGenerator


def test_offline_test_generation():
    tester = OfflineTestGeneration(sut=as_SystemUnderTest(f1),
                                   generator=RandomGenerator(),
                                   budget=Executions(20))
    results = tester.run()
    print(results[-10:])


from stgem.generator.random.model import LHS


def test_offline_test_generation2():
    tester = OfflineTestGeneration(sut=as_SystemUnderTest(f1),
                                   generator=RandomGenerator(model=LHS({"samples": 20})),
                                   budget=Executions(20))
    results = tester.run()
    print(results[-10:])


from stgem.task import offline_test_generator, generate_critical_tests


def test_offline_test_generation3():
    offline_test_generator(f1, n=20, generator="Uniform")
    offline_test_generator(f1, n=20, generator="LHS")
    offline_test_generator(f1, budget=WallTime(2), generator="Halton")


def test_offline_test_generation4():
    # first train a wogan generator online
    critical_tests, all_tests, tester = generate_critical_tests(f1, "result>0", budget=WallTime(3), generator="WOGAN")
    # then use trained wogan offline
    trained_wogan = tester.exploit_generator
    offline_test_generator(f1, n=20, generator=trained_wogan)

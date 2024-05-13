import time
from typing import Union

import pandas as pd

from stgem.budget import CriticalTestCount, TestCount, Budget
from stgem.generator import ZeroLevelGenerator
from stgem.generator.ogan import OGAN
from stgem.generator.random import RandomGenerator
from stgem.generator.random.model import Uniform, LHS, Halton
from stgem.generator.wogan import WOGAN
from stgem.monitor.stl import STLRobustness, as_robustness_monitor
from stgem.sut import as_SystemUnderTest
from stgem.testheuristic import ExploreExploitOneGoal
from stgem.testheuristic import OfflineTestGeneration


def as_ZeroLevelGenerator(generator) -> ZeroLevelGenerator:
    if not isinstance(generator, ZeroLevelGenerator):
        match generator:
            case None | "None":
                generator = None
            case "Random":
                generator = RandomGenerator()
            case "OGAN":
                generator = OGAN()
            case "WOGAN":
                generator = WOGAN()
            case _:
                raise Exception("Unknown generator")
    return generator


def falsify(sut,
            formula: Union[str, STLRobustness],
            n: int = 0,
            budget: Budget = None,
            exploit_generator: Union[str, ZeroLevelGenerator] = "OGAN",
            robustness_threshold: float = 0.0):
    """Attempts to falsify an STL formula for the system under test sut."""

    assert (n > 0) ^ (budget is not None), "Specify either number of executions n or a budget object"

    # TODO: The parameter budget is ignored.
    if n > 0:
        budget = TestCount(n)

    budget = budget & CriticalTestCount(1)  # Stop at first goal

    return generate_critical_tests(sut, formula, budget=budget, generator=exploit_generator,
                                   robustness_threshold=robustness_threshold)


def generate_critical_tests(sut,
                            formula: Union[str, STLRobustness],
                            n: int = 0,
                            budget: Budget = None,
                            generator: Union[str, ZeroLevelGenerator] = "WOGAN",
                            robustness_threshold: float = 0):
    assert (n > 0) ^ (budget is not None), "Specify either number of tests to generate n or a budget object"

    if n > 0:
        budget = CriticalTestCount(n)

    exploit_generator = as_ZeroLevelGenerator(generator)
    budget_for_exploration = 0.2 if exploit_generator else 1

    start = time.time()
    tester = ExploreExploitOneGoal(
        sut=as_SystemUnderTest(sut),
        goal=as_robustness_monitor(formula),
        explore_generator=RandomGenerator(),
        exploit_generator=exploit_generator,
        budget=budget,
        budget_for_exploration=budget_for_exploration,
        budget_for_training=1.0,
        fitness_threshold=robustness_threshold
    )
    print("\nGenerating tests for not({}) using {} ".format(formula, tester))
    results = tester.run()
    end = time.time()

    print("{} tests executed in {:.2f} seconds, {:.2f} tests/s.".format(len(results), end - start,
                                                                        len(results) / (end - start)))

    critical_results = results[results["fitness"] <= robustness_threshold]
    if robustness_threshold == 0:
        what = "counterexample"
    else:
        what = "critical test"
    if len(critical_results) == 1:
        print("Found 1 {} for formula {}.".format(what, formula))
    else:
        what = what + "s"
        print("Found {} {} for formula {}, {:.2f}% of all executed tests".format(len(critical_results), what,
                                                                                 formula,
                                                                                 100 * len(critical_results) / len(
                                                                                     results)))
    pd.option_context('display.max_cols', None)
    pd.option_context('display.max_rows', None)
    pd.set_option('display.width', None)

    if len(critical_results) > 0:
        if robustness_threshold > 0:
            print(critical_results.sort_values(by='fitness', ascending=True))
        else:
            print(critical_results)
    return critical_results, results, tester


def generate_tests_offline(sut, n: int = 0, generator: str = "Uniform", budget: Budget = None):
    assert (n > 0) ^ (budget is not None), "Specify either number of executions n or a budget object"

    if n > 0:
        budget = TestCount(n)

    if not isinstance(generator, ZeroLevelGenerator):
        match generator:
            case "Uniform":
                mo = Uniform()
            case "LHS":
                assert n > 0, "LHS sampling plan requires to know the number of tests in advance"
                mo = LHS({"samples": n})
            case "Halton":
                mo = Halton()
            case _:
                raise "Unknown generator"
        generator = RandomGenerator(model=mo)

    print("\nGenerating tests using {}".format(generator.__class__.__name__))
    start = time.time()
    tester = OfflineTestGeneration(
        sut=as_SystemUnderTest(sut),
        generator=generator,
        budget=budget
    )
    results = tester.run()
    end = time.time()

    print("{} tests generated in {:.2f} seconds, {:.2f} tests/s.".format(len(results), end - start,
                                                                         len(results) / (end - start)))

    pd.option_context('display.max_cols', None)
    pd.option_context('display.max_rows', None)
    pd.set_option('display.width', None)

    print("All tests:")
    print(results)
    return results

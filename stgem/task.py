import time
from typing import Union

import pandas as pd

from stgem.budget import Goal, Executions, Budget
from stgem.generator import ZeroLevelGenerator
from stgem.generator.ogan import OGAN
from stgem.generator.random import RandomGenerator
from stgem.generator.random.model import Uniform, LHS, Halton
from stgem.generator.wogan import WOGAN
from stgem.monitor.stl import robustness_monitor
from stgem.sut import as_SystemUnderTest
from stgem.teststrategy import ExploreExploitOneGoal
from stgem.teststrategy import OfflineTestGeneration


def falsify(sut, requirement: str, n: int = 0, budget: Budget = None,
            exploit_generator: Union[str, ZeroLevelGenerator] = "OGAN", robustness_threshold: float = 0.0):
    """Attempts to falsify requirement for the system under test sut."""

    assert (n > 0) ^ (budget is not None), "Specify either number of executions n or a budget object"

    if n > 0:
        budget = Executions(n)

    budget = budget & Goal(1) # Stop at first goal
    exploit_generator = as_ZeroLevelGenerator(exploit_generator)
    budget_for_exploration = 0.2 if exploit_generator else 1

    print("\nAttempting to falsify {} using {} ".format(requirement, exploit_generator))
    start = time.time()
    tester = ExploreExploitOneGoal(
        sut= as_SystemUnderTest(sut),
        goal=robustness_monitor(requirement),
        explore_generator=RandomGenerator(),
        exploit_generator=exploit_generator,
        budget=budget,
        budget_for_exploration=budget_for_exploration,
        budget_for_training=1.0,
        fitness_threshold=robustness_threshold
    )
    results = tester.run()
    end = time.time()

    print("{} tests executed in {:.2f} seconds, {:.2f} tests/s.".format(len(results), end - start,
                                                                        len(results) / (end - start)))

    pd.option_context('display.max_cols', None)
    pd.set_option('display.width', None)

    if tester.min_fitness <= robustness_threshold:
        print("Success! Counter example and most critical tests:")
    else:
        print("Most critical tests:")

    print(results.sort_values(by='fitness', ascending=True)[0:10])
    return results


def as_ZeroLevelGenerator(generator) -> ZeroLevelGenerator:
    if not isinstance(generator, ZeroLevelGenerator):
        match generator:
            case None:
                generator = None
            case "None":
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


def generate_critical_tests(sut, requirement: str, n: int = 0, budget: Budget = None,
                            generator: str = "WOGAN", robustness_threshold: float = 0):
    assert (n > 0) ^ (budget is not None), "Specify either number of tests to generate n or a budget object"

    if n > 0:
        budget = Goal(n)

    exploit_generator = as_ZeroLevelGenerator(generator)
    budget_for_exploration = 0.2 if exploit_generator else 1

    print("\nGenerating critical tests {} using {} ".format(requirement, generator))
    start = time.time()
    tester = ExploreExploitOneGoal(
        sut= as_SystemUnderTest(sut),
        goal=robustness_monitor(requirement),
        explore_generator=RandomGenerator(),
        exploit_generator=exploit_generator,
        budget=budget,
        budget_for_exploration=budget_for_exploration,
        budget_for_training=1.0,
        fitness_threshold=robustness_threshold
    )
    results = tester.run()
    end = time.time()

    print("{} tests executed in {:.2f} seconds, {:.2f} tests/s.".format(len(results), end - start,
                                                                        len(results) / (end - start)))

    critical_results = results[results["fitness"] <= robustness_threshold]
    print("Found {} critical tests, {:.2f}% of all executed tests".format(len(critical_results),
                                                                          100 * len(critical_results) / len(results)))
    pd.option_context('display.max_cols', None)
    pd.option_context('display.max_rows', None)
    pd.set_option('display.width', None)

    print("All critical tests:")
    if robustness_threshold > 0:
        print(critical_results.sort_values(by='fitness', ascending=True))
    else:
        print(critical_results)
    return critical_results, results, tester


def offline_test_generator(sut, n: int = 0, generator: str = "Uniform", budget: Budget = None):
    assert (n > 0) ^ (budget is not None), "Specify either number of executions n or a budget object"

    if n > 0:
        budget = Executions(n)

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

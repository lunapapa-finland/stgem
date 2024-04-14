from stgem.teststrategy import ExploreExploitOneGoal, FixedBudgetExploreExploitOneGoal
from stgem.budget import Executions
from stgem.generator import ZeroLevelGenerator
from stgem.generator.ogan import OGAN
from stgem.generator.wogan import WOGAN
from stgem.generator.random import RandomGenerator
from stgem.monitor import robustness
from stgem.sut import as_SystemUnderTest
from stgem import logging
import pandas as pd
import time

def falsify(sut, requirement, n = 0 , budget = None, generator="OGAN", robustness_threshold = 0.0):
    assert (n > 0) ^ (budget is not None), "Specify either number of executions n or a budget object"

    if n > 0:
        budget = Executions(n)

    exploit_generator = asZeroLevelGenerator(generator)
    budget_for_exploration = 0.2 if exploit_generator else 1

    print("\nAttempting to falsify {} using {} ".format(requirement, generator) )
    start = time.time()
    tester = ExploreExploitOneGoal(
        sut= as_SystemUnderTest(sut),
        goal=robustness(requirement),
        explore_generator=RandomGenerator(),
        exploit_generator= exploit_generator,
        budget=budget,
        budget_for_exploration= budget_for_exploration,
        budget_for_training= 1.0,
        fitness_thressold =robustness_threshold
    )
    results = tester.run()
    end= time.time()

    print("{} tests executed in {:.2f} seconds, {:.2f} tests/s.".format(len(results),end-start, len(results)/(end-start)))

    pd.option_context('display.max_cols', None)
    pd.set_option('display.width', None)

    if tester.min_fitness <= robustness_threshold:
        print("Success! Counter example and most critical tests:")
    else:
        print("Most critical tests:")

    print(results.sort_values(by='fitness', ascending=True)[0:10])
    return results


def asZeroLevelGenerator(generator) -> ZeroLevelGenerator:
    if not isinstance(generator, ZeroLevelGenerator):
        match generator:
            case "Random":
                generator = None
            case "OGAN":
                generator = OGAN()
            case "WOGAN":
                generator = WOGAN()
            case _:
                raise Exception("Unknown generator")
    return generator


def generare_critical_tests(sut, requirement, n = 0 , budget = None, generator="WOGAN", robustness_threshold = 0):
    assert (n > 0) ^ (budget is not None), "Specify either number of executions n or a budget object"

    if n > 0:
        budget = Executions(n)

    exploit_generator = asZeroLevelGenerator(generator)
    budget_for_exploration = 0.2 if exploit_generator else 1


    print("\nGenerating critical tests {} using {} ".format(requirement, generator) )
    start = time.time()
    tester = FixedBudgetExploreExploitOneGoal(
        sut= as_SystemUnderTest(sut),
        goal=robustness(requirement),
        explore_generator=RandomGenerator(),
        exploit_generator= exploit_generator,
        budget=budget,
        budget_for_exploration= budget_for_exploration,
        budget_for_training= 1.0,
        fitness_thressold =robustness_threshold
    )
    results = tester.run()
    end= time.time()

    print("{} tests executed in {:.2f} seconds, {:.2f} tests/s.".format(len(results),end-start, len(results)/(end-start)))

    critical_results = results[results["fitness"] <= robustness_threshold]
    print("Found {} critical tests, {:.2f}% of all executed tests".format(len(critical_results), 100*len(critical_results)/len(results)))
    pd.option_context('display.max_cols', None)
    pd.option_context('display.max_rows', None)
    pd.set_option('display.width', None)

    print("All critical tests:")
    print(critical_results.sort_values(by='fitness', ascending=True))
    return critical_results, results
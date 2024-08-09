import time

import pandas as pd

from stgem.features import PiecewiseConstantSignal
from stgem.generator import ZeroLevelGenerator
from stgem.generator.ogan import OGAN, OGAN_Model, ogan_parameters, ogan_model_parameters
from stgem.generator.random import RandomGenerator
from stgem.generator.random.model import Uniform, LHS, Halton
from stgem.generator.wogan import WOGAN, WOGAN_Model, wogan_parameters, wogan_model_parameters
from stgem.limit import CriticalTestCount, ExecutionCount, TestCount, Limit
from stgem.monitor.stl import STLRobustness, as_robustness_monitor
from stgem.sut import SystemUnderTest, as_SystemUnderTest
from stgem.testheuristic import ExploreExploitOneGoal
from stgem.testheuristic import OfflineTestGeneration


# TODO: Why different generator defaults in falsify and generate_critical_tests?
# TODO: Parameter naming exploit_generator vs. generator in falsify and generate_critical_tests.
# TODO: generate_critical_tests is weirldy named if Limit is specified as then it might not look for critical tests at all...
# TODO: Check also when n < 0 for safety.

def as_ZeroLevelGenerator(generator, sut) -> ZeroLevelGenerator:
    """
    Converts a string or None into a corresponding ZeroLevelGenerator object.

    Parameters:
        generator (str or None): The type of generator to be used. Can be "None", "Random", "OGAN", "WOGAN" or an actual ZeroLevelGenerator instance.

    Returns:
        ZeroLevelGenerator: The corresponding generator object or None if specified.

    Raises:
        Exception: If an unknown generator string is provided.
    """
    if not isinstance(generator, ZeroLevelGenerator):

        is_input_signal = False  # Start with the assumption that all features in fv are nonsignal

        for feature in sut.new_ifv().flatten_to_list():
            if isinstance(feature, PiecewiseConstantSignal):
                is_input_signal = True
                break  # Exit the loop as soon as we find an signal feature

        if is_input_signal:
            generator_params = 'signal'
            model_params = 'convolution'
        else:
            generator_params = 'nonsignal'
            model_params = 'dense'

        match generator:
            case None | "None":
                generator = None
            case "Random":
                generator = RandomGenerator()
            case "OGAN":
                generator = OGAN(model=OGAN_Model(parameters=ogan_model_parameters[generator_params][model_params]),
                                 parameters=ogan_parameters[generator_params])
            case "WOGAN":
                generator = WOGAN(model=WOGAN_Model(parameters=wogan_model_parameters[generator_params]),
                                  parameters=wogan_parameters[generator_params])
            case _:
                raise Exception("Unknown generator")
    return generator


def falsify(sut,
            formula: str | STLRobustness,
            limit: int | Limit = None,
            exploit_generator: str | ZeroLevelGenerator = "OGAN",
            robustness_threshold: float = 0.0):
    """
    Attempts to falsify an STL formula for a given system under test. The
    limit can be specified by either a Limit object or by the number of
    executions n.

    Parameters:
        sut(SystemUnderTest): The system under test.
        formula (str | STLRobustness): The STL formula to be falsified.
        n (int): Number of test executions (optional if limit is provided).
        limit (Limit): A Limit object defining the constraints for the test (optional if n is provided).
        exploit_generator (str | ZeroLevelGenerator): The generator to be used for exploitation phase. Default is "OGAN".
        robustness_threshold (float): Threshold for determining robustness. Default is 0.0.

    Returns:
        Results of generate_critical_tests() with limit = 1, i.e. one critical test result.

    Raises:
        ValueError: If both n and limit are specified.
    """

    if limit == 0 or limit is None:
        raise ValueError("Specify either the number of executions or a Limit object.")

    if type(limit) == int:
        limit = ExecutionCount(limit)

    # We stop when the first critical test has been found.
    limit = limit & CriticalTestCount(1)

    return generate_critical_tests(sut, formula, limit=limit, generator=exploit_generator,
                                   robustness_threshold=robustness_threshold)


def generate_critical_tests(sut: SystemUnderTest,
                            formula: str | STLRobustness,
                            limit: int | Limit = None,
                            generator: str | ZeroLevelGenerator = "WOGAN",
                            robustness_threshold: float = 0):
    """
    Generates critical tests for a given system under test (SUT) and STL formula.

    Parameters:
        sut(SystemUnderTest): The system under test.
        formula (str | STLRobustness): The STL formula to be tested.
        n (int): Number of critical tests to generate (optional if limit is provided).
        limit (Limit): A Limit object defining the constraints for the test (optional if n is provided).
        generator (str | ZeroLevelGenerator): The generator to be used for test generation. Default is "WOGAN".
        robustness_threshold (float): Threshold for determining robustness. Default is 0.0.

    Returns:
        Tuple containing critical results, all results, and the tester object.

    Raises:
        ValueError: If both n and limit are specified.
    """
    if limit == 0 or limit is None:
        raise ValueError("Specify either the number of critical tests or a Limit object.")

    if type(limit) == int:
        limit = ExecutionCount(limit)

    sut = as_SystemUnderTest(sut)
    exploit_generator = as_ZeroLevelGenerator(generator, sut)
    resources_for_exploration = 0.2 if exploit_generator else 1

    start = time.time()
    tester = ExploreExploitOneGoal(
        sut=sut,
        goal=as_robustness_monitor(formula),
        explore_generator=RandomGenerator(),
        exploit_generator=exploit_generator,
        limit=limit,
        resources_for_exploration=resources_for_exploration,
        resources_for_training=1.0,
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


def generate_tests_offline(sut, limit: int | Limit = None, generator: str = "Uniform", ):
    """
    Generates tests offline for a given system under test (SUT).

    Parameters:
        sut: The system under test.
        n (int): Number of tests to generate (optional if limit is provided).
        generator (str): The generator to be used for test generation. Default is "Uniform".
        limit (Limit): A Limit object defining the constraints for the test (optional if n is provided).

    Returns:
        pd.DataFrame: DataFrame containing the results of the test generation process.

    Raises:
        ValueError: If both n and limit are specified.
        AssertionError: If LHS sampling plan is used without specifying the number of tests.
        Exception: If an unknown generator string is provided.
    """
    if limit == 0 or limit is None:
        raise ValueError("Specify either the number of critical tests or a Limit object.")

    if type(limit) == int:
        limit = TestCount(limit)

    if not isinstance(generator, ZeroLevelGenerator):
        match generator:
            case "Uniform":
                mo = Uniform()
            case "LHS":
                n = limit.get_limit("generated_tests")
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
        limit=limit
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

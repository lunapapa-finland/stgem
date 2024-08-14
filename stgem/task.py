import time

import pandas as pd

from stgem.generator import ZeroLevelGenerator
from stgem.generator.diffusion import Diffusion
from stgem.generator.ogan import OGAN
from stgem.generator.random import RandomGenerator, Uniform, LHS, Halton
from stgem.generator.wogan import WOGAN
from stgem.limit import CriticalTestCount, ExecutionCount, TestCount, Limit
from stgem.monitor.stl import STLRobustness, as_robustness_monitor
from stgem.rng import RandomNumberGenerator
from stgem.sut import as_SystemUnderTest
from stgem.testheuristic import TestHeuristic
from stgem.testheuristic import ExploreExploitOneGoal
from stgem.testheuristic import OfflineTestGeneration

# TODO: Why different generator defaults in falsify and generate_critical_tests?
# TODO: Parameter naming exploit_generator vs. generator in falsify and generate_critical_tests.
# TODO: generate_critical_tests is weirldy named if Limit is specified as then it might not look for critical tests at all...
# TODO: Check also when n < 0 for safety.

def as_ZeroLevelGenerator(generator) -> ZeroLevelGenerator:
    """
    Converts a string or None into a corresponding ZeroLevelGenerator object.
    
    Parameters:
        generator (str or None): The type of generator to be used. Can be "None", "Random", "OGAN", "WOGAN", "Diffusion, or an actual ZeroLevelGenerator instance.
    
    Returns:
        ZeroLevelGenerator: The corresponding generator object or None if specified.

    Raises:
        Exception: If an unknown generator string is provided.
    """

    if not isinstance(generator, ZeroLevelGenerator):
        match generator.upper() if generator is not None else None:
            case None | "None":
                generator = None
            case "RANDOM":
                generator = RandomGenerator()
            case "DIFFUSION":
                generator = Diffusion()
            case "OGAN":
                generator = OGAN()
            case "WOGAN":
                generator = WOGAN()
            case _:
                raise Exception("Unknown generator")
    return generator

def falsify(sut,
            formula: str | STLRobustness,
            n: int = 0,
            limit: Limit = None,
            exploit_generator: str | ZeroLevelGenerator = None,
            test_heuristic: TestHeuristic = None,
            test_heuristic_parameters: dict = None,
            objective_threshold: float = 0.0,
            seed: int = None,
            rng: RandomGenerator = None):
    """Attempts to falsify an STL formula for a given system under test. The
    limit can be specified by either a Limit object or by the number of
    executions n.
    
    Parameters:
        sut (SystemUnderTest): The system under test.
        formula (str | STLRobustness): The STL formula to be falsified.
        n (int): Number of test executions (optional if limit is provided).
        limit (Limit): A Limit object defining the constraints for the test (optional if n is provided).
        exploit_generator (str | ZeroLevelGenerator): The generator to be used for exploitation phase. Default is "OGAN".
        objective_threshold (float): Threshold for determining objective. Default is 0.0.
        seed (int): Random seed for reproducible results. Default is None which means that the seed is chosen randomly.
        rng (RandomNumberGenerator): The random number generator used in the falsification.
    
    Returns:
        Results of generate_critical_tests() with limit = 1, i.e. one critical test result.

    Raises:
        ValueError: If both n and limit are specified.
    """

    if n > 0 and limit is not None:
        raise ValueError("Specify either the number of executions or a Limit object.")
    
    if n > 0:
        limit = ExecutionCount(n)

    # We stop when the first critical test has been found.
    limit = limit & CriticalTestCount(1)

    return generate_critical_tests(
        sut=sut,
        formula=formula,
        limit=limit,
        generator=exploit_generator,
        test_heuristic=test_heuristic,
        test_heuristic_parameters=test_heuristic_parameters,
        objective_threshold=objective_threshold,
        seed=seed,
        rng=rng
    )

def generate_critical_tests(sut,
                            formula: str | STLRobustness,
                            n: int = 0,
                            limit: Limit = None,
                            generator: str | ZeroLevelGenerator = None,
                            test_heuristic: TestHeuristic = None,
                            test_heuristic_parameters: dict = None,
                            objective_threshold: float = 0,
                            seed: int = None,
                            rng: RandomGenerator = None):
    """Generates critical tests for a given system under test and STL formula.
    
    Parameters:
        sut (SystemUnderTest): The system under test.
        formula (str | STLRobustness): The STL formula to be tested.
        n (int): Number of critical tests to generate (optional if limit is provided).
        limit (Limit): A Limit object defining the constraints for the test (optional if n is provided).
        generator (str | ZeroLevelGenerator): The generator to be used for test generation. Default is "WOGAN".
        objective_threshold (float): Threshold for determining objective. Default is 0.0.
        rng (RandomNumberGenerator): The random number generator used in the falsification.
    
    Returns:
        Tuple containing critical results, all results, and the tester object. 
    
    Raises:
        ValueError: If both n and limit are specified.
    """

    if n > 0 and limit is not None:
        raise ValueError("Specify either the number of critical tests or a Limit object.")

    if n > 0:
        limit = CriticalTestCount(n)

    if generator is not None and test_heuristic is not None:
        raise ValueError("Specify either a generator or a test heuristic.")
    
    if test_heuristic is None:
        exploit_generator = as_ZeroLevelGenerator(generator)
        resources_for_exploration = 0.2 if exploit_generator else 1
        tester = ExploreExploitOneGoal(
            sut=as_SystemUnderTest(sut),
            goal=as_robustness_monitor(formula),
            explore_generator=RandomGenerator(),
            exploit_generator=exploit_generator,
            limit=limit,
            resources_for_exploration=resources_for_exploration,
            resources_for_training=1.0,
            objective_threshold=objective_threshold
        )
    else:
        tester = test_heuristic(
            sut=as_SystemUnderTest(sut),
            goal=as_robustness_monitor(formula),
            limit=limit,
            parameters=test_heuristic_parameters if test_heuristic_parameters is not None else {},
        )

    tester.setup(seed=seed, rng=rng)

    start = time.time()
    print("\nGenerating to falsify {} using {} ".format(formula, tester))
    results = tester.run()
    end = time.time()

    print("{} tests executed in {:.2f} seconds, {:.2f} tests/s.".format(len(results), end - start, len(results) / (end - start)))

    critical_results = results[results["objective"] <= objective_threshold]
    if objective_threshold == 0:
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
        if objective_threshold > 0:
            print()
            print(critical_results.sort_values(by="objective", ascending=True))
        else:
            print()
            print(critical_results)

    return critical_results, results, tester

def generate_tests_offline(sut, n: int = 0, generator: str = "Uniform", limit: Limit = None):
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
    if n > 0 and limit is not None:
        raise ValueError("Specify either the number of critical tests or a Limit object.")

    if n > 0:
        limit = TestCount(n)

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
        generator = RandomGenerator(models=mo)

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

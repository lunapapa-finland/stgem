import os
import math
import numpy as np

from stgem.task import generate_critical_tests
from stgem.limit import ExecutionCount
from stgem.testsuitegenerator.parameters import get_LLM_parameters
from stgem.features import Real, FeatureVector, PiecewiseConstantSignal, Signal
from stgem.testsuitegenerator.llm import LLM_TestSuiteGenerator
from stgem.sut import as_SystemUnderTest as sut_converter


# SUT definitions
def f1(
    x1: Real(min_value=0, max_value=2 * math.pi),
    x2: Real(min_value=0, max_value=2 * math.pi),
    x3: Real(min_value=0, max_value=2 * math.pi),
) -> Real("result", min_value=-10, max_value=610):
    result = 300 - 101 * (math.sin(x1) + math.sin(x2 * 2) + math.sin(x3 * 3))
    return result


def f2(x: PiecewiseConstantSignal(piece_durations=[6] * 5, min_value=0, max_value=10)) \
        -> Signal(name="y", min_value=0, max_value=20):
    return [np.array(x) * 2]


def f3(x: PiecewiseConstantSignal(piece_durations=[2] * 8, min_value=0, max_value=10)) \
        -> Signal(name="y", min_value=0, max_value=20):
    # Same logic, but 8 time segments instead of 5
    return [np.array(x) * 2]


def f4(
    throttle: PiecewiseConstantSignal(piece_durations=[1.5] * 4, min_value=0, max_value=10),
    brake: PiecewiseConstantSignal(piece_durations=[1] * 6, min_value=0, max_value=5),
) -> Signal(name="speed", min_value=0, max_value=25):
    throttle_vals = np.array(throttle)
    brake_vals = np.array(brake)

    time_points = 100  # Sample at 100 points over 6 seconds
    speed_series = []

    for i in range(time_points):
        t = i * 6.0 / time_points  # Time from 0 to 6 seconds

        # Get throttle value at time t (4 segments of 1.5s each)
        throttle_idx = min(int(t / 1.5), 3)
        throttle_val = throttle_vals[throttle_idx]

        # Get brake value at time t (6 segments of 1s each)
        brake_idx = min(int(t / 1.0), 5)
        brake_val = brake_vals[brake_idx]

        # Compute speed at this time point
        speed = max(0, throttle_val * 2 - brake_val)
        speed_series.append(speed)

    return [np.array(speed_series)]


def f5(x: PiecewiseConstantSignal(piece_durations=[6] * 5, min_value=0, max_value=10)) \
        -> FeatureVector(features=[
            Signal(name="y", min_value=0, max_value=20),
            Signal(name="z", min_value=0, max_value=30),
        ]):
    return [np.array(x) * 2, np.array(x * 3)]


def _make_problem(name: str):
    execution_budget = 400
    f1_formula = "result>0"
    f2_formula = "always[0,4] y<20"
    f3_formula = "always[0,7] y<20"
    f4_formula = "always[0,6] speed<20"
    f5_formula = "always[0,4] y<20 or z < 300"

    if name == 'f1':
        return sut_converter(f1), f1_formula, ExecutionCount(execution_budget), execution_budget
    if name == 'f2':
        return sut_converter(f2), f2_formula, ExecutionCount(execution_budget), execution_budget
    if name == 'f3':
        return sut_converter(f3), f3_formula, ExecutionCount(execution_budget), execution_budget
    if name == 'f4':
        return sut_converter(f4), f4_formula, ExecutionCount(execution_budget), execution_budget
    if name == 'f5':
        return sut_converter(f5), f5_formula, ExecutionCount(execution_budget), execution_budget
    raise ValueError(f"Unknown benchmark {name}")


def _make_params(mode: str, execution_budget: int):
    # Choose OpenAI client if API key is present; else default mock
    identifier = "openai" if os.getenv("OPENAI_API_KEY") else "default"
    llm_params = get_LLM_parameters(identifier=identifier, execution_budget=execution_budget)
    llm_params['generator_type'] = mode  # 'LLM_as_Generator' or 'LLM_as_Policy_Updater'

    # Enable time-series constraints: monotonic decreasing with a smoothness cap
    llm_params["prompt_parameters"]["policy_rules"].update({
        "monotonic": True,
        "monotonic_trend": "decreasing",
        "monotonic_hard": True,
        "max_step_change": 0.3,
    })

    # Configure per-run UUID logging paths under ./runs
    llm_params["client_parameters"].update({
        "log_base_dir": "./runs",
        "log_filename": "interactions.jsonl",
        "strategy_version_filename": "strategy.jsonl",
        "policy_version_filename": "policy.jsonl",
    })

    return llm_params


def test_llm_generator_all_benchmarks():
    seed = 999
    tsg_class = LLM_TestSuiteGenerator
    benchmarks = ['f1', 'f2', 'f3', 'f4', 'f5']
    modes = ['LLM_as_Generator', 'LLM_as_Policy_Updater']

    for benchmark in benchmarks:
        sut, formula, limit, budget = _make_problem(benchmark)
        for mode in modes:
            params = _make_params(mode, budget)
            tsg = tsg_class(parameters=params, robustness_threshold=0.00005)

            # Run falsification; test passes if no exceptions occur
            critical_results, results, tsg = generate_critical_tests(
                sut=sut,
                formula=formula,
                # IMPORTANT: use a fresh Limit per run; reusing the same object causes the second
                # mode to see an already-consumed ExecutionCount and terminate immediately.
                limit=ExecutionCount(budget),
                test_suite_generator=tsg,
                seed=seed,
            )

            # Print a short run summary for developer visibility
            print({
                "benchmark": benchmark,
                "mode": mode,
                "executions": budget,
                "counterexamples": len(critical_results.tests) if hasattr(critical_results, 'tests') else 'n/a',
            })


from stgem.task import generate_critical_tests, falsify
from stgem.limit import *
import os
from pathlib import Path
from stgem.testsuitegenerator.parameters import get_OGAN_parameters as get_ogan_parameters
from stgem.testsuitegenerator.parameters import get_LLM_parameters as get_llm_parameters
from stgem.testsuitegenerator.ogan import OGAN_TestSuiteGenerator
from stgem.testsuitegenerator.llm import LLM_TestSuiteGenerator
from stgem.features import Real, FeatureVector, PiecewiseConstantSignal, Signal
import pandas as pd
from stgem.sut import as_SystemUnderTest as sut_converter
import math
import numpy as np
import subprocess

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
    return [np.array(x) * 2, np.array(x) * 3]


def _make_problem():
    requirements = {
        "f1": ["result > 0"],
        "f2": ["always[0,4] y < 20"],
        "f3": ["always[0,7] y < 20"],
        "f4": ["always[0,6] speed < 19.9"],
        "f5": ["always[0,4] y < 20 or z < 300"],
    }

    benchmarks = [k for k in requirements]
    return benchmarks, requirements



def test_pythonassut_LLMGvsOGAN():
    # initialize the generator type
    generator_type = "LLM_as_Generator"  # 'OGAN_as_Generator'  or 'LLM_as_Generator'

    #config for both LLMG and OGAN
    benchmarks, requirements = _make_problem()

    target_sut_names = ['f1']
    target_requirements = _make_problem()[1]['f1']  

    execution_budget = 400
    seeds = range(1, 2) 



    for seed in seeds:
        for benchmark in benchmarks:
            if benchmark in target_sut_names:   
                for requirement in requirements[benchmark]:
                    if requirement in target_requirements:
                        results_dir = f"./Experiments/{generator_type}_Results/{benchmark}_{requirement}_results" 
                        if generator_type == "OGAN_as_Generator":
                            tsg_parameters = get_ogan_parameters(identifier="default", execution_budget=execution_budget) # use the default parameters for pythonassut
                            tsg_parameters['random_search_proportion'] = 0.1 # change default random search proportion to 10% to be consistent with LLMG
                            tsg_class = OGAN_TestSuiteGenerator
                        elif generator_type == "LLM_as_Generator":
                             # change to openai_lhs for real LLM
                             # use mock(_lhs) for testing with mock LLM
                            tsg_parameters = get_llm_parameters(identifier="default", execution_budget=execution_budget)
                            tsg_parameters['client_parameters']['log_base_dir'] = results_dir
                            tsg_class = LLM_TestSuiteGenerator
                        else:
                            raise ValueError(f"Unsupported generator_type: {generator_type}")
                        
                        tsg = tsg_class(parameters=tsg_parameters)
                        formula = requirement
                        sut = sut_converter(globals()[benchmark])
                        limit = ExecutionCount(execution_budget)

                        critical_tests, all_tests, tester = falsify(
                            sut=sut,
                            seed=seed,
                            formula=formula,
                            limit=limit,
                            test_suite_generator=tsg,
                        )
                        if generator_type == "LLM_as_Generator":
                            results_dir = os.path.join(results_dir, tsg.llm_generator.client.parameters.get('run_id'))
                        os.makedirs(results_dir, exist_ok=True)
                        pd.DataFrame(all_tests).to_csv(os.path.join(results_dir, f"{benchmark}_{requirement}_seed{seed}_{tsg_parameters['generator_selection_strategy']}.csv"))
                        pd.DataFrame(tester.internal_results).to_csv(os.path.join(results_dir, f"{benchmark}_{requirement}_seed{seed}_{tsg_parameters['generator_selection_strategy']}_internal.csv"))
                        if generator_type == "LLM_as_Generator":
                        # Run parse_llm_json.py if it exists
                            parse_script_path = "./tools/parse_llm_json.py"
                            if os.path.isfile(parse_script_path):
                                try:
                                    result = subprocess.run(
                                        ["python3", parse_script_path, results_dir],
                                        check=True,
                                        capture_output=True,
                                        text=True
                                    )
                                    print(f"parse_llm_json.py output: {result.stdout}")
                                    if result.stderr:
                                        print(f"parse_llm_json.py errors: {result.stderr}")
                                except subprocess.CalledProcessError as e:
                                    print(f"Error running parse_llm_json.py: {e.stderr}")
                                except Exception as e:
                                    print(f"Unexpected error running parse_llm_json.py: {str(e)}")
                            else:
                                print(f"Script {parse_script_path} not found, continuing...")









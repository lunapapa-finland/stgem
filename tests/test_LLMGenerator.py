import stgem
from stgem.task import falsify, generate_critical_tests
from stgem.limit import *
from stgem.testsuitegenerator.parameters import get_LLM_parameters
from stgem.testgenerator.llm import LLM_as_Generator, LLM_as_Policy_Updater, LLM_Client
from stgem.features import Real, FeatureVector
import math
from stgem.features import PiecewiseConstantSignal, Signal
import numpy as np
import pandas as pd
from stgem.testsuitegenerator.llm import LLM_TestSuiteGenerator
from stgem.sut import as_SystemUnderTest as sut_converter





# SUT definition
def f1(
        x1: Real(min_value=0, max_value=2 * math.pi),
        x2: Real(min_value=0, max_value=2 * math.pi),
        x3: Real(min_value=0, max_value=2 * math.pi)) \
        -> Real("result", min_value=-10, max_value=610):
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
    brake: PiecewiseConstantSignal(piece_durations=[1] * 6, min_value=0, max_value=5)
) -> Signal(name="speed", min_value=0, max_value=25):
    # Simulate a CPS with throttle (4 segments) and brake (6 segments)
    # Create a time series that represents speed over time
    throttle_vals = np.array(throttle) 
    brake_vals = np.array(brake)
    
    # Create a speed time series by resampling and combining throttle/brake over time
    # Total duration: max(1.5*4, 1*6) = 6 seconds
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
    
    return [np.array(speed_series)]  # Return as time series array


def f5(x: PiecewiseConstantSignal(piece_durations=[6] * 5, min_value=0, max_value=10)) \
        -> FeatureVector(features=[
            Signal(name="y", min_value=0, max_value=20),
            Signal(name="z", min_value=0, max_value=30)
        ]):
    return [np.array(x) * 2, np.array(x * 3)]


# Experiment setup
execution_budget = 400
f1_formula = "result>0"
f2_formula = "always[0,4] y<20"
f3_formula = "always[0,7] y<20"  
f4_formula = "always[0,6] speed<20"  
f5_formula = "always[0,4] y<20 or z < 300" 

test_benchmark = 'f5'  # 'f1', 'f2', 'f3', 'f4', or 'f5'
if test_benchmark == 'f1':
    sut = sut_converter(f1)
    formula = f1_formula
    limit = ExecutionCount(execution_budget)
elif test_benchmark == 'f2':
    sut = sut_converter(f2)
    formula = f2_formula
    limit = ExecutionCount(execution_budget)
elif test_benchmark == 'f3':
    sut = sut_converter(f3)
    formula = f3_formula
    limit = ExecutionCount(execution_budget)
elif test_benchmark == 'f4':
    sut = sut_converter(f4)
    formula = f4_formula
    limit = ExecutionCount(execution_budget)
elif test_benchmark == 'f5':
    sut = sut_converter(f5)
    formula = f5_formula
    limit = ExecutionCount(execution_budget)


# Extract parameters and create TSG
llm_params = get_LLM_parameters(identifier="default", execution_budget=execution_budget)
llm_params["generator_type"] = "LLM_as_Generator"

tsg_class = LLM_TestSuiteGenerator
tsg = tsg_class(parameters=llm_params, robustness_threshold=0.00005)  
seed = 999




# Use in falsification
critical_results, results, tsg = falsify(
    sut=sut,
    formula=formula,
    limit=limit,
    test_suite_generator=tsg,
    seed=seed,
)
print(results)


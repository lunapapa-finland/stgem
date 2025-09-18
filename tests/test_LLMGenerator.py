import stgem
from stgem.task import falsify
from stgem.limit import *
from stgem.testsuitegenerator.parameters import get_LLM_parameters
from stgem.testgenerator.llm import LLM, LLM_Model
from stgem.features import Real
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



# Experiment setup
execution_budget = 1000
f1_formula = "result>0"
f2_formula = "always[0,4] y<20"

test_benchmark = 'f2'  # 'f1' or 'f2'
if test_benchmark == 'f1':
    sut = sut_converter(f1)
    formula = f1_formula
    limit = ExecutionCount(execution_budget)
elif test_benchmark == 'f2':
    sut = sut_converter(f2)
    formula = f2_formula
    limit = ExecutionCount(execution_budget)


# Extract parameters and create TSG
llm_params = get_LLM_parameters(identifier="mock_lhs", execution_budget=execution_budget)
tsg_class = LLM_TestSuiteGenerator
tsg = tsg_class(parameters=llm_params)  





# Use in falsification
critical_results, results, tsg = falsify(
    sut=sut,
    formula=formula,
    limit=limit,
    test_suite_generator=tsg,
)
print(results)

# results.to_csv("results.csv")
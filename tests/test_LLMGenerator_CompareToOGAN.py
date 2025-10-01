import os
import math
import numpy as np

from stgem.task import generate_critical_tests, falsify
from stgem.limit import ExecutionCount
from stgem.testsuitegenerator.parameters import get_OGAN_parameters
from stgem.features import Real, FeatureVector, PiecewiseConstantSignal, Signal
from stgem.testsuitegenerator.ogan import OGAN_TestSuiteGenerator
from stgem.sut import as_SystemUnderTest as sut_converter
import pandas as pd

# SUT definitions
def f1(
    x1: Real(min_value=0, max_value=2 * math.pi),
    x2: Real(min_value=0, max_value=2 * math.pi),
    x3: Real(min_value=0, max_value=2 * math.pi),
) -> Real("result", min_value=-10, max_value=610):
    result = 300 - 101 * (math.sin(x1) + math.sin(x2 * 2) + math.sin(x3 * 3))
    return result



def _make_problem(name: str):
    execution_budget = 400
    f1_formula = "result>0"


    if name == 'f1':
        return sut_converter(f1), f1_formula, ExecutionCount(execution_budget), execution_budget

    raise ValueError(f"Unknown benchmark {name}")


def _make_params(mode: str, execution_budget: int):
    identifier = "default"
    llm_params = get_OGAN_parameters(identifier=identifier, execution_budget=execution_budget)
    llm_params['random_search_proportion'] = 0.1  # to be consistent with LLM tests

    return llm_params


def test_llm_generator_all_benchmarks():
    seed = 999
    tsg_class = OGAN_TestSuiteGenerator
    # benchmarks = ['f1', 'f2', 'f3', 'f4', 'f5']
    benchmarks = ['f1']
    # modes = ['LLM_as_Generator', 'LLM_as_Policy_Updater']
    modes = ['OGAN_as_Generator']


    for seed in range(1002, 1009):
        for benchmark in benchmarks:
            sut, formula, limit, budget = _make_problem(benchmark)
            for mode in modes:
                params = _make_params(mode, budget)
                tsg = tsg_class(parameters=params)
                # Print a short run summary for developer visibility
                print(
                    f"\n'benchmark': {benchmark}, 'mode': {mode}, 'sut': {sut.__class__.__name__}, 'formula': {formula}, 'budget': {budget}"
                )
                # Run falsification; test passes if no exceptions occur
                critical_results, results, tsg = falsify(
                    sut=sut,
                    formula=formula,
                    limit=ExecutionCount(budget),
                    test_suite_generator=tsg,
                    seed=seed,
                )
                pd.DataFrame(results).to_csv(f"results_{benchmark}_{mode}_{seed}.csv")



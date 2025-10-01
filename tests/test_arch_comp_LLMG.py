from stgem.task import generate_critical_tests, falsify
from stgem.limit import *

import os
import sys
import subprocess
import importlib.util
import shutil
from pathlib import Path
from stgem.testgenerator.ogan import OGAN, OGANGenerator
from stgem.testsuitegenerator.parameters import get_LLM_parameters as get_parameters
from stgem.testsuitegenerator.llm import LLM_TestSuiteGenerator
import pandas as pd


def dynamic_import_models():
    package_name = "models"
    repo_root = Path(__file__).resolve().parents[1]
    package_dir = repo_root / package_name

    if not package_dir.exists():
        raise RuntimeError(
            "Please clone the arch-comp repository in the root folder from git@gitlab.abo.fi:aidoart/problems/archcomp24models.git, rename the folder to models"
        )

    config_path = package_dir / "config.py"
    if not config_path.exists():
        raise RuntimeError("models/config.py was not found; verify the repository checkout")

    module_name = f"{package_name}.config"

    if module_name in sys.modules:
        config_module = sys.modules[module_name]
    else:
        spec = importlib.util.spec_from_file_location(module_name, config_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load module specification for {module_name} at {config_path}")
        config_module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = config_module
        spec.loader.exec_module(config_module)

    get_requirement = getattr(config_module, "get_requirement")
    get_sut = getattr(config_module, "get_sut")
    benchmarks = getattr(config_module, "benchmarks")
    requirements = getattr(config_module, "requirements")

    return get_requirement, get_sut, benchmarks, requirements




def _test_arch(get_requirement, 
              get_sut, benchmarks, 
              requirements,
              results_dir: str = None,
              sut_name: str = None):
    
    assert results_dir is not None, "Please provide a directory for storing the results"
    assert sut_name is not None, "Please provide a SUT for the experiment"

    for seed in range(1, 11):
        for benchmark in benchmarks:
            if benchmark in [sut_name]:   
                for requirement in requirements[benchmark]:
                    if requirement in [ f'{sut_name}27', sut_name, f'{sut_name}6A']:      
                        print(f'Running benchmart {benchmark}, with requirement: {requirement}')
                        # add specific parameters for the arch_comp23
                        formulas, strict_horizon_check, sampling_period, mode = get_requirement(benchmark, requirement)
                        execution_budget = 1500
                        llm_params = get_parameters(identifier="default", execution_budget=execution_budget)
                        llm_params['generator_type'] = "OGAN_as_Generator"  # 'LLM_as_Generator' or 'LLM_as_Policy_Updater'

                        tsg_class = LLM_TestSuiteGenerator
                        tsg = tsg_class(parameters=llm_params)
                        sut = get_sut(benchmark, mode)
                        limit = ExecutionCount(execution_budget)

                        critical_tests, all_tests, tester = falsify(
                            sut=sut,
                            seed=seed,
                            formula=formulas[0],
                            limit=limit,
                            test_suite_generator=tsg,
                            strict_horizon_check=strict_horizon_check,
                            sampling_period=sampling_period,
                        )

                        pd.DataFrame(all_tests).to_csv(os.path.join(results_dir, f"results_{benchmark}_{requirement}_{seed}.csv"))



def test_arch_comp_OGAN():

    # Import models.config dynamically
    get_requirement, get_sut, benchmarks, requirements = dynamic_import_models()

    # SUTs
    sut_names = ["AFC", "AT", "PM", "NN"]

    for sut_name in sut_names:

        # Create a directory for storing the results, you then need to move the results to the data folder based on your experiment expectations
        results_dir = f"./OGAN_Results/{sut_name}_results"
        os.makedirs(results_dir, exist_ok=True)

        _test_arch(get_requirement, get_sut, benchmarks, requirements,
                results_dir = results_dir,
                sut_name = sut_name)






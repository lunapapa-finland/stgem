from stgem.task import generate_critical_tests, falsify
from stgem.limit import *
import os
import sys
import importlib.util
from pathlib import Path
from stgem.testsuitegenerator.parameters import get_OGAN_parameters as get_ogan_parameters
from stgem.testsuitegenerator.parameters import get_LLM_parameters as get_llm_parameters
from stgem.testsuitegenerator.ogan import OGAN_TestSuiteGenerator
from stgem.testsuitegenerator.llm import LLM_TestSuiteGenerator
import pandas as pd
import subprocess
from stgem.monitor.stl import as_robustness_monitor
import time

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



def test_arch_comp_LLMGvsOGAN():
    # initialize the generator type
    generator_type = "LLM_as_Generator"  # 'OGAN_as_Generator'  or 'LLM_as_Generator'

    #config for both LLMG and OGAN
    get_requirement, get_sut, benchmarks, requirements = dynamic_import_models()
    target_sut_names = ["AT", ]
    target_requirements = ["AT51", "AT52", "AT53", "AT54"] 
    # target_sut_names = ["PM"]
    # target_requirements = ["PM"]

    # target_sut_names = ["SC"]
    # target_requirements = ["SC"]

    # target_sut_names = ["CC"]
    # target_requirements = ["CC4"]

    execution_budget = 1500
    seeds = range(2,11)
    # identifiler = "default_rs_uniform" 
    identifiler = "openai_gpt-5_low_rs_uniform" 
    # default_rsl_uniform, openai_gpt-5_low_rsl_uniform
    #  default_<token>_<RandomSearchMethod> → mock LLM with arm token combination, RandomSearchMethod must be uniform.
    #  openai_<model>_<effort>_<token>_<RandomSearchMethod> → Real(openai) LLM with arm token combination, RandomSearchMethod must be uniform.
                                           




    for seed in seeds:
        for benchmark in benchmarks:
            if benchmark in target_sut_names:   
                for requirement in requirements[benchmark]:
                    if requirement in target_requirements:      
                        results_dir = f"./Experiments/{generator_type}_Results/{benchmark}_{requirement}_{identifiler}_results"
                        if generator_type == "OGAN_as_Generator":
                            network_type = "dense" if benchmark == "F16" else "convolution"
                            tsg_parameters = get_ogan_parameters(identifier=identifiler, execution_budget=execution_budget, network_type=network_type) # by defaults the arch23 use 5% random search proportion
                            tsg_class = OGAN_TestSuiteGenerator
                        elif generator_type == "LLM_as_Generator":
                             # same initial random search proportion as OGAN
                             # change to openai_lhs for real LLM
                             # use mock_lhs for testing with mock LLM
                            tsg_parameters = get_llm_parameters(identifier=identifiler, execution_budget=execution_budget)
                            tsg_parameters['client_parameters']['log_base_dir'] = results_dir
                            tsg_parameters['generator_type'] = "LLM_as_Generator" # ensure generator type is set
                            tsg_parameters['prompt_parameters']['history_hidden_threshold'] = None
                            # tsg_parameters['check_point_id'] = 'ec816d62-cb6c-49a4-b48a-e94c3dec3931'  # to continue from a previous run, set to None to start fresh    
                            tsg_class = LLM_TestSuiteGenerator
                        else:
                            raise ValueError(f"Unsupported generator_type: {generator_type}")
                        

                        tsg = tsg_class(parameters=tsg_parameters)
                        formulas, strict_horizon_check, sampling_period, mode = get_requirement(benchmark, requirement)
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
                        time.sleep(5)








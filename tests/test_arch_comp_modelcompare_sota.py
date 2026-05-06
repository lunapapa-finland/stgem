import os
import sys
import importlib.util
import shutil
from pathlib import Path

import pandas as pd

from stgem.limit import ExecutionCount
from stgem.monitor.stl import as_robustness_monitor
from stgem.task import falsify
from stgem.testsuitegenerator.llm import LLM_TestSuiteGeneratorInLoop
from stgem.testsuitegenerator.parameters_inloop import get_LLM_inloop_parameters
from stgem.testsuitegenerator.parameters import get_OGAN_parameters
from stgem.testsuitegenerator.ogan.ogan import OGAN_TestSuiteGenerator
from stgem.testsuitegenerator.inloop import (
    build_parent_map,
    compute_depths,
    critical_path,
    load_history,
    plot_lineage,
)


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


def _build_tsg_parameters(identifier, results_dir, execution_budget, seed, alpha_renaming):
    """
    Initializes and configures a Test Suite Generator (TSG) based on a specific model or algorithm identifier.

    This factory function handles the boilerplate for setting up LLM-in-the-loop generators 
    (supporting local Ollama, OpenAI, and Anthropic providers), stochastic baselines, 
    and OGAN-based generators. It maps high-level identifiers to specific model hyper-parameters 
    and API configurations.

    Args:
        identifier (str): The unique key representing the model or method to use 
            (e.g., "DEEPSEEK-R1-8B", "OPENAI-GPT-5.4-2026-03-05", "OGAN-ORIGINAL").
        results_dir (str): The filesystem path where logs and generation artifacts will be stored.
        execution_budget (int/float): The total resource limit (e.g., time or iterations) 
            allocated for the generation process.
        seed (int): The random seed for reproducibility across the LLM client and scheduler.
        alpha_renaming (bool): If True, enables interface aliasing to obfuscate or 
            standardize function/variable names during generation.

    Returns:
        tuple: A pair containing:
            - tsg_parameters (dict): The resolved configuration dictionary used to initialize the TSG.
            - tsg (TestSuiteGenerator): The instantiated generator object (either an 
              LLM_TestSuiteGeneratorInLoop or OGAN_TestSuiteGenerator).

    Raises:
        ValueError: If the provided identifier does not match any supported configuration.
    """
    
    tsg_parameters = get_LLM_inloop_parameters("default")
    tsg_parameters["client_parameters"]["log_base_dir"] = results_dir
    tsg_parameters["execution_budget"] = execution_budget
    tsg_parameters["seed"] = seed
    tsg_parameters["interface_aliasing"]["enabled"] = alpha_renaming

    if identifier == "MOCK-LLM":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["client_parameters"]["model_type"] = "mock"
        tsg = LLM_TestSuiteGeneratorInLoop(parameters=tsg_parameters)

    elif identifier == "DEEPSEEK-R1-8B":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["client_parameters"].update(
            {
                "model_type": "ollama_env",
                "model": "deepseek-r1:8b",
                "base_url": "http://localhost:11434/v1",
                "temperature": 0.6,
                "top_p": 0.8,
                "top_k": 40,
                "repeat_penalty": 1.05,
                "presence_penalty": 0.1,
                "max_tokens": 4096,
                "request_timeout": 300,
                "ollama_response_format": "json_schema",
                "ollama_think": False,
                "ollama_debug_dump_raw_response": True,
            }
        )
        tsg = LLM_TestSuiteGeneratorInLoop(parameters=tsg_parameters)
    elif identifier == "OPENAI-GPT-5-2025-08-07":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["client_parameters"].update({
            "model_type": "openai_env",   # 
            "model": "gpt-5-2025-08-07",
            "max_tokens": 25000,
        })
        tsg = LLM_TestSuiteGeneratorInLoop(parameters=tsg_parameters)
    elif identifier == "OPENAI-GPT-5.4-2026-03-05":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["client_parameters"].update({
            "model_type": "openai_env",   # 
            "model": "gpt-5.4-2026-03-05",
            "max_tokens": 25000,
        })
        tsg = LLM_TestSuiteGeneratorInLoop(parameters=tsg_parameters)
    elif identifier == "ANTHROPIC-SONNET-4.6":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["client_parameters"].update({
            "model_type": "anthropic_env",
            "model": "sonnet-4.6",
            "max_tokens": 25000,
        })
        tsg = LLM_TestSuiteGeneratorInLoop(parameters=tsg_parameters)
    elif identifier == "GEMMA4-E4B":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["client_parameters"].update(
            {
                "model_type": "ollama_env",
                "model": "gemma4:e4b",
                "base_url": "http://100.88.28.11:11434/v1",
                "temperature": 0.6,
                "top_p": 0.8,
                "top_k": 20,
                "repeat_penalty": 1.1,
                "presence_penalty": 0.2,
                "max_tokens": 1024,
                "request_timeout": 600,
                "ollama_response_format": "json_schema",
                "ollama_think": False,
                "ollama_debug_dump_raw_response": True,
            }
        )
        tsg = LLM_TestSuiteGeneratorInLoop(parameters=tsg_parameters)

    elif identifier == "STOCHASTIC-UNIFORM":
        tsg_parameters["scheduler"]["q_min"] = 0.0
        tsg_parameters["initial_weights"] = {"LLM": 0.0, "Stochastic": 1.0}
        tsg_parameters["client_parameters"]["model_type"] = "mock"
        tsg = LLM_TestSuiteGeneratorInLoop(parameters=tsg_parameters)

    elif identifier == "OGAN-ORIGINAL":
        network_type = "convolution"
        tsg_parameters = get_OGAN_parameters(identifier="default", execution_budget=execution_budget, network_type=network_type)
        tsg_parameters["random_search_proportion"] = 0.05
        tsg_parameters["log_base_dir"] = results_dir
        tsg = OGAN_TestSuiteGenerator(parameters=tsg_parameters)
        
    else:
        raise ValueError(f"Unsupported identifier: {identifier}")

    return tsg_parameters, tsg


def _relocate_run_artifacts(source_run_dir, target_run_dir):
    if source_run_dir == target_run_dir or not source_run_dir.exists():
        return

    target_run_dir.mkdir(parents=True, exist_ok=True)
    for item in source_run_dir.iterdir():
        target_item = target_run_dir / item.name
        if target_item.exists():
            if target_item.is_dir():
                shutil.rmtree(target_item)
            else:
                target_item.unlink()
        shutil.move(str(item), str(target_item))

    try:
        source_run_dir.rmdir()
    except OSError:
        pass


def _resolve_history_path(tester, run_dir, source_run_dir):
    llm_loop = getattr(tester, "llm_loop", None)
    if llm_loop is not None:
        ledger = getattr(llm_loop, "ledger", None)
        projection_path = getattr(ledger, "projection_path", None) if ledger is not None else None
        if projection_path is not None:
            history_path = Path(projection_path)
            if history_path.exists():
                return history_path

    for candidate in (run_dir / "history.csv", source_run_dir / "history.csv"):
        if candidate.exists():
            return candidate

    return None


def _plot_lineage_if_history_exists(tester, run_dir, source_run_dir):
    history_path = _resolve_history_path(tester, run_dir, source_run_dir)
    if history_path is None:
        return

    df = load_history(history_path)
    parents = build_parent_map(df)
    depths = compute_depths(parents)
    crit = critical_path(df, parents)
    plot_lineage(
        df,
        parents,
        depths,
        crit,
        out_path=run_dir / "lineage.png",
        show=False,
    )


def test_arch_comp_sota():
    get_requirement, get_sut, benchmarks, requirements = dynamic_import_models()

    target_sut_names = ["AFC", "CC", "NN", "PM", "AT", ]
    target_requirements = ["AT1", "AT2", "AT51", "AT52", "AT53", "AT54", "AT6A", "AT6B", "AT6C", "AT6ABC", "AFC27", "AFC29", "NN", "NNB", "CC1", "CC2", "CC3", "CC5","PM"]  


    execution_budget = 1500
    seeds = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    # OPENAI-GPT-5-2025-08-07, MOCK-LLM, GEMMA4-E4B, OGAN-ORIGINAL, STOCHASTIC-UNIFORM, ANTHROPIC-SONNET-4.6, OPENAI-GPT-5.4-2026-03-05, DEEPSEEK-R1-8B
    identifiers = ["GEMMA4-E4B"] 
    alpha_renaming = False # Whether to enable interface aliasing for LLM-facing prompts/schemas

    for identifier in identifiers:
        for benchmark in benchmarks:
            if benchmark not in target_sut_names:
                continue
            for requirement in requirements[benchmark]:
                for seed in seeds:
                    if requirement not in target_requirements:
                        continue
                    if alpha_renaming and identifier in {"GEMMA4-E4B", "OPENAI-GPT-5-2025-08-07", "OPENAI-GPT-5.4-2026-03-05", "ANTHROPIC-SONNET-4.6", "GEMMA4-E4B"}:
                        results_dir = f"./Experiments_sota/modelcompare/{benchmark}_{requirement}_results/{identifier}_renamed/"
                    elif not alpha_renaming and identifier in {"GEMMA4-E4B", "OPENAI-GPT-5-2025-08-07", "OPENAI-GPT-5.4-2026-03-05", "ANTHROPIC-SONNET-4.6", "GEMMA4-E4B"}:
                        results_dir = f"./Experiments_sota/modelcompare/{benchmark}_{requirement}_results/{identifier}_unrenamed/"
                    else:
                        results_dir = f"./Experiments_sota/modelcompare/{benchmark}_{requirement}_results/{identifier}_na/"

                    tsg_parameters, tsg = _build_tsg_parameters(identifier, results_dir, execution_budget, seed, alpha_renaming)
                    formulas, strict_horizon_check, sampling_period, mode = get_requirement(benchmark, requirement)
                    sut = get_sut(benchmark, mode)
                    limit = ExecutionCount(execution_budget)
                    tsg_parameters.setdefault("prompt_parameters", {})["goal_text"] = str(formulas[0])

                    critical_tests, all_tests, tester = falsify(
                        sut=sut,
                        seed=seed,
                        formula=formulas[0],
                        limit=limit,
                        test_suite_generator=tsg,
                        strict_horizon_check=strict_horizon_check,
                        sampling_period=sampling_period,
                    )

                    run_uuid = str(tsg.parameters.get("run_uuid", tsg.parameters.get("run_id", "run")))
                    source_run_dir = Path(results_dir) / run_uuid
                    run_dir = Path(results_dir) / f"seed_{seed}"
                    _relocate_run_artifacts(source_run_dir, run_dir)

                    try:
                        _plot_lineage_if_history_exists(tester, run_dir, source_run_dir)
                    except Exception:
                        # Keep CI from failing if plotting fails or history is empty.
                        pass
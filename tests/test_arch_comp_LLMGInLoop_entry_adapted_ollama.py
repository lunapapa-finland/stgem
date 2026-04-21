import os
import sys
import importlib.util
from pathlib import Path

import pandas as pd

from stgem.limit import ExecutionCount
from stgem.monitor.stl import as_robustness_monitor
from stgem.task import falsify
from stgem.testsuitegenerator.llm import LLM_TestSuiteGeneratorInLoop
from stgem.testsuitegenerator.parameters_inloop import get_LLM_inloop_parameters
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


def _build_tsg_parameters(identifier, results_dir, execution_budget, seed):
    tsg_parameters = get_LLM_inloop_parameters("default")
    tsg_parameters["execution_budget"] = execution_budget
    tsg_parameters["stop_on_falsification"] = True
    tsg_parameters["client_parameters"]["log_base_dir"] = results_dir
    tsg_parameters["seed"] = seed

    if identifier == "MOCK-LLM-ONLY":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["interface_aliasing"]["enabled"] = True
        tsg_parameters["client_parameters"]["model_type"] = "mock"
    elif identifier == "LLM-ONLY-DEEPSEEK-R1-8B":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["retry_limit"] = 5
        tsg_parameters["max_candidates"] = 8
        tsg_parameters["interface_aliasing"]["enabled"] = True
        tsg_parameters["client_parameters"].update(
            {
                "model_type": "ollama_env",
                "model": "deepseek-r1:8b",
                "base_url": "http://localhost:11434/v1",
                "temperature": 0.6,
                "top_p": 0.8,
                "max_tokens": 4096,
                "request_timeout": 300,
                "ollama_response_format": "json_schema",
                "ollama_think": False,
                "ollama_debug_dump_raw_response": True,
            }
        )
    elif identifier == "REPLAY-LLM-ONLY":
        tsg_parameters["interface_aliasing"]["enabled"] = True
        source_run_uuid = "c99a578c-8ee7-424d-984a-c1febf0e0665"
        ledger_path = (
            Path(__file__).resolve().parents[1]
            / "Experiments/LLM_InLoop_Results/NN_NNB_default_inloop_mock_results"
            / source_run_uuid
            / "llm_inloop_ledger.jsonl"
        )
        tsg_parameters["client_parameters"].update(
            {
                "model_type": "replay",
                "ledger_path": str(ledger_path),
                "source_run_uuid": source_run_uuid,
            }
        )
    else:
        raise ValueError(f"Unsupported identifier: {identifier}")

    tsg = LLM_TestSuiteGeneratorInLoop(parameters=tsg_parameters)
    return tsg_parameters, tsg


def test_arch_comp_LLMGInLoop_entry():
    # Mirror of LLMGvsOGAN entry but targeting the new in-loop stack.
    get_requirement, get_sut, benchmarks, requirements = dynamic_import_models()

    target_sut_names = ["AFC", "CC", "NN", "PM", "AT"]
    target_requirements = [  "AT51", "AT52", "AT53", "AT54", "AT6A", "AT6B", "AT6C", "AT6ABC"]  

    execution_budget = 1500
    seeds = [1, 2, 3 ,4, 5, 6, 7, 8, 9, 10]
    identifiers = ["LLM-ONLY-DEEPSEEK-R1-8B"]


    for identifier in identifiers:
        for benchmark in benchmarks:
            if benchmark not in target_sut_names:
                continue
            for requirement in requirements[benchmark]:
                for seed in seeds:
                    if requirement not in target_requirements:
                        continue

                    results_dir = f"./Experiments_sota/{identifier}/{benchmark}_{requirement}_results"
                    tsg_parameters, tsg = _build_tsg_parameters(identifier, results_dir, execution_budget, seed)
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

                    run_dir = Path(results_dir) / tsg.parameters.get("run_uuid", tsg.parameters.get("run_id", "run"))
                    run_dir.mkdir(parents=True, exist_ok=True)

                    export_inloop_csv = bool(
                        tsg_parameters.get("export_inloop_csv")
                        or os.environ.get("EXPORT_INLOOP_CSV")
                    )
                    if export_inloop_csv:
                        pd.DataFrame(all_tests).to_csv(
                            run_dir / f"{benchmark}_{requirement}_seed{seed}_inloop.csv"
                        )
                        pd.DataFrame(tester.internal_results).to_csv(
                            run_dir / f"{benchmark}_{requirement}_seed{seed}_inloop_internal.csv"
                        )

                    # Emit lineage plot directly from history.csv; skip DOT/Graphviz artifacts.
                    try:
                        history_path = tester.llm_loop.ledger.projection_path
                        if history_path.exists():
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
                    except Exception:
                        # Keep CI from failing if plotting fails or history is empty.
                        pass
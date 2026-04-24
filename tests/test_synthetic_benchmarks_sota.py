from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal
from stgem.limit import ExecutionCount
from stgem.sut import as_SystemUnderTest
from stgem.task import falsify
from stgem.testsuitegenerator.llm import LLM_TestSuiteGeneratorInLoop
from stgem.testsuitegenerator.parameters import get_OGAN_parameters
from stgem.testsuitegenerator.parameters_inloop import get_LLM_inloop_parameters
from stgem.testsuitegenerator.ogan.ogan import OGAN_TestSuiteGenerator
from stgem.testsuitegenerator.inloop import (
    build_parent_map,
    compute_depths,
    critical_path,
    load_history,
    plot_lineage,
)


def _piecewise_input(name, min_value, max_value, piece_durations, sampling_period):
    return PiecewiseConstantSignal(
        name=name,
        min_value=min_value,
        max_value=max_value,
        piece_durations=piece_durations,
        sampling_period=sampling_period,
    )


def _continuous_output(name, min_value, max_value, sampling_period):
    return Signal(
        name=name,
        min_value=min_value,
        max_value=max_value,
        sampling_period=sampling_period,
    )


def _build_io_features(spec):
    input_features = tuple(
        _piecewise_input(
            "Brake_Pressure", # Replaced IN_1
            value_range[0],
            value_range[1],
            spec["piece_durations"],
            spec["signal_sampling_period"],
        )
        for index, value_range in enumerate(spec["input_ranges"], start=1)
    )
    output_feature = _continuous_output(
        "Vehicle_Velocity", # Replaced OUT_1
        spec["output_range"][0],
        spec["output_range"][1],
        spec["signal_sampling_period"],
    )
    return input_features, output_feature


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


SUT2 = {
    "name": "s2r1",
    "piece_durations": [10] * 7,
    "signal_sampling_period": 0.01,
    "monitor_sampling_period": 0.01,
    "input_ranges": ((1, 3),),
    "output_range": (0, 4),
    "target_falsification_probability": 0.05,
    "probability_safety_margin": 0.002,
    "calibration_samples": 3000,
    "horizon": 5,
    "calibration_seed": 42,
    "default_stl_threshold": 2.70,
    "recovery_threshold": 1.60,
    "formula_template": (
        "always[0,{horizon}]( eventually[0,5]( always[0,59]( Brake_Pressure >= {threshold:.6f} ) )"
        " -> eventually[0,6]( always[0,2]( Vehicle_Velocity <= {recovery_threshold:.6f} ) ) )"
    ),
}


def _expand_control_points(control_points, piece_durations, sampling_period):
    piece_samples = np.maximum(
        1,
        np.rint(np.asarray(piece_durations, dtype=float) / sampling_period).astype(int),
    )
    values = np.repeat(np.asarray(control_points, dtype=float), piece_samples)
    values = np.append(values, float(control_points[-1]))
    timestamps = sampling_period * np.arange(values.size, dtype=float)
    return timestamps, values


def _simulate_sut2_output(Brake_Pressure):
    Brake_Pressure = np.asarray(Brake_Pressure, dtype=float)
    n = Brake_Pressure.size
    Vehicle_Velocity = np.empty(n, dtype=float)

    x1 = 0.0
    x2 = 0.0
    x3 = 0.0
    hold = 0.0
    for t in range(n):
        current = Brake_Pressure[t]
        delayed_1 = Brake_Pressure[t - 4] if t >= 4 else Brake_Pressure[0]
        delayed_2 = Brake_Pressure[t - 12] if t >= 12 else Brake_Pressure[0]
        phase = t * SUT2["signal_sampling_period"]

        tracking_error = current - 2.0
        curvature = tracking_error * tracking_error
        burst = max(0.0, current - 2.30)
        delayed_burst = max(0.0, delayed_1 - 2.25) + 0.6 * max(0.0, delayed_2 - 2.20)

        hold = 0.88 * hold + 0.58 * burst + 0.28 * delayed_burst
        hold = np.clip(hold, 0.0, 2.8)

        x1 = 0.91 * x1 + 0.40 * np.tanh(2.0 * tracking_error) + 0.20 * (delayed_1 - delayed_2)
        x1 = np.clip(x1, -3.5, 3.5)

        x2 = 0.88 * x2 + 0.30 * x1 + 0.15 * np.sin(2.5 * current + 0.7 * phase) - 0.05 * curvature + 0.14 * hold
        x2 = np.clip(x2, -3.5, 3.5)

        x3 = 0.86 * x3 + 0.28 * x2 + 0.14 * np.cos(3.3 * tracking_error + 0.4 * phase) + 0.08 * np.tanh(delayed_1 - 2.0) + 0.11 * hold
        x3 = np.clip(x3, -3.5, 3.5)

        Vehicle_Velocity[t] = (
            1.05
            + 0.32 * x1
            + 0.25 * x2
            + 0.22 * x3
            + 0.56 * hold
            + 0.18 * burst
            + 0.10 * np.sin(4.0 * current)
            - 0.08 * curvature
            + 0.06 * np.sin(0.9 * phase + 1.5 * tracking_error)
        )

    return np.clip(Vehicle_Velocity, SUT2["output_range"][0], SUT2["output_range"][1])


def get_requirement_for_benchmark(benchmark):
    if benchmark != "sut2":
        raise ValueError(f"Unsupported benchmark: {benchmark}")

    calibrated_threshold = float(SUT2["default_stl_threshold"])
    formular = SUT2["formula_template"].format(
        horizon=SUT2["horizon"],
        threshold=calibrated_threshold,
        recovery_threshold=SUT2["recovery_threshold"],
    )
    return {
        "name": SUT2["name"],
        "formular": formular,
        "horizon": SUT2["horizon"],
        "target_falsification_probability": SUT2["target_falsification_probability"],
        "probability_safety_margin": SUT2["probability_safety_margin"],
        "calibration_samples": SUT2["calibration_samples"],
        "calibration_seed": SUT2["calibration_seed"],
        "calibrated_threshold": calibrated_threshold,
        "calibrated_empirical_probability": None,
        "threshold_source": "default",
        "strict_horizon_check": True,
        "sampling_period": SUT2["monitor_sampling_period"],
        "scale": True,
    }


SUT2_INPUT_FEATURES, SUT2_OUTPUT_FEATURE = _build_io_features(SUT2)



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

    elif identifier == "STOCHASTIC-UNIFORM":
        tsg_parameters["scheduler"]["q_min"] = 0.0
        tsg_parameters["initial_weights"] = {"LLM": 0.0, "Stochastic": 1.0}
        tsg_parameters["client_parameters"]["model_type"] = "mock"
        tsg = LLM_TestSuiteGeneratorInLoop(parameters=tsg_parameters)

    elif identifier == "OGAN-ORIGINAL":
        network_type = "convolution"
        tsg_parameters = get_OGAN_parameters(identifier="default", execution_budget=execution_budget, network_type=network_type)
        tsg_parameters["random_search_proportion"] = 0.002
        tsg_parameters["log_base_dir"] = results_dir
        tsg = OGAN_TestSuiteGenerator(parameters=tsg_parameters)
        
    else:
        raise ValueError(f"Unsupported identifier: {identifier}")

    return tsg_parameters, tsg


def sut2(Brake_Pressure):
    timestamps, Brake_Pressure_values = _expand_control_points(
        Brake_Pressure, 
        SUT2["piece_durations"], 
        SUT2["signal_sampling_period"]
    )
    Vehicle_Velocity_values = _simulate_sut2_output(Brake_Pressure_values)
    
    return [[timestamps, Vehicle_Velocity_values]]

sut2.__annotations__ = {
    "Brake_Pressure": SUT2_INPUT_FEATURES[0],
    "return": FeatureVector(features=[SUT2_OUTPUT_FEATURE]),
}

benchmarks = { "sut2": sut2,}

def test_synthetic_benchmarks_sota():

    target_sut_names = ["sut2"]
    execution_budget = 1500
    seeds = [1,2,3,4,5,6,7,8,9,10]


    # OPENAI-GPT-5-2025-08-07, MOCK-LLM, DEEPSEEK-R1-8B, OGAN-ORIGINAL, STOCHASTIC-UNIFORM, ANTHROPIC-SONNET-4.6, OPENAI-GPT-5.4-2026-03-05
    identifiers = ["OPENAI-GPT-5-2025-08-07", "OPENAI-GPT-5.4-2026-03-05"] 
    alpha_renaming = False # Whether to enable interface aliasing for LLM-facing prompts/schemas

    for identifier in identifiers:
        for benchmark in benchmarks:
            if benchmark not in target_sut_names:
                continue
            else:
                primary_requirement = get_requirement_for_benchmark(benchmark)
                threshold_source = primary_requirement.get("threshold_source", "calibrated")
                empirical_probability = primary_requirement.get("calibrated_empirical_probability")

                if threshold_source == "default":
                    print(
                        f"[{benchmark}] Using default STL threshold={primary_requirement['calibrated_threshold']:.6f}; "
                        f"calibration skipped (target p={primary_requirement['target_falsification_probability']:.4f}, "
                        f"calibration_seed={primary_requirement['calibration_seed']})."
                    )
                else:
                    print(
                        f"[{benchmark}] Calibrated threshold={primary_requirement['calibrated_threshold']:.6f} for target p={primary_requirement['target_falsification_probability']:.4f}; "
                        f"empirical p~{empirical_probability:.4f} from {primary_requirement['calibration_samples']} samples "
                        f"(calibration_seed={primary_requirement['calibration_seed']})"
                    )

                for seed in seeds:
                    req = primary_requirement
                    seed_folder = f"seed_{seed}"
                    if alpha_renaming and identifier in {"DEEPSEEK-R1-8B", "OPENAI-GPT-5-2025-08-07", "OPENAI-GPT-5.4-2026-03-05", "ANTHROPIC-SONNET-4.6"}:
                        results_dir = f"./Experiments_sota/synthetic/{benchmark}_{req['name']}_results/{identifier}_renamed"
                    elif not alpha_renaming and identifier in {"DEEPSEEK-R1-8B", "OPENAI-GPT-5-2025-08-07", "OPENAI-GPT-5.4-2026-03-05", "ANTHROPIC-SONNET-4.6"}:
                        results_dir = f"./Experiments_sota/synthetic/{benchmark}_{req['name']}_results/{identifier}_unrenamed"
                    else:
                        results_dir = f"./Experiments_sota/synthetic/{benchmark}_{req['name']}_results/{identifier}_na"
                    tsg_parameters, tsg = _build_tsg_parameters(
                        identifier,
                        results_dir,
                        execution_budget,
                        seed,
                        alpha_renaming,
                    )
                    formular = req['formular']
                    strict_horizon_check = req['strict_horizon_check']
                    sampling_period = req['sampling_period']


                    sut = as_SystemUnderTest(benchmarks[benchmark])
                    limit = ExecutionCount(execution_budget)
                    # tsg_parameters.setdefault("prompt_parameters", {})["goal_text"] = str(formular)

                    critical_tests, all_tests, tester = falsify(
                        sut=sut,
                        seed=seed,
                        formula=formular,
                        limit=limit,
                        test_suite_generator=tsg,
                        strict_horizon_check=strict_horizon_check,
                        sampling_period=sampling_period,
                        scale=req['scale']
                    )
                    run_uuid = str(tsg.parameters.get("run_uuid", tsg.parameters.get("run_id", "run")))
                    source_run_dir = Path(results_dir) / run_uuid
                    run_dir = Path(results_dir) / seed_folder
                    _relocate_run_artifacts(source_run_dir, run_dir)

                    try:
                        _plot_lineage_if_history_exists(tester, run_dir, source_run_dir)
                    except Exception:
                        # Keep CI from failing if plotting fails or history is empty.
                        pass
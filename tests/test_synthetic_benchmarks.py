import os
from pathlib import Path

import numpy as np
import pandas as pd

from stgem.features import *
from stgem.limit import ExecutionCount
from stgem.sut import as_SystemUnderTest
from stgem.task import falsify
from stgem.testsuitegenerator.llm import LLM_TestSuiteGeneratorInLoop
from stgem.testsuitegenerator.parameters_inloop import get_LLM_inloop_parameters
from stgem.testsuitegenerator.parameters import get_OGAN_parameters
from stgem.testsuitegenerator.ogan.ogan import OGAN_TestSuiteGenerator


# Shared helpers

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


def _expand_control_points(control_points, piece_durations, sampling_period):
    piece_samples = np.maximum(
        1,
        np.rint(np.asarray(piece_durations, dtype=float) / sampling_period).astype(int),
    )
    values = np.repeat(np.asarray(control_points, dtype=float), piece_samples)
    values = np.append(values, float(control_points[-1]))
    timestamps = sampling_period * np.arange(values.size, dtype=float)
    return timestamps, values


def _calibrate_threshold(sample_count, seed, safety_margin, target_falsification_probability, sample_fn):
    rng = np.random.default_rng(seed)
    scores = np.empty(sample_count, dtype=float)

    effective_target = max(1.0 / sample_count, target_falsification_probability - safety_margin)
    quantile = 1.0 - effective_target

    for i in range(sample_count):
        scores[i] = float(sample_fn(rng))

    threshold = float(np.quantile(scores, quantile) + 1e-9)
    empirical_probability = float(np.mean(scores > threshold))
    return threshold, empirical_probability


def _build_requirement(
    name,
    formular,
    horizon,
    target_falsification_probability,
    probability_safety_margin,
    calibration_samples,
    calibration_seed,
    calibrated_threshold,
    calibrated_empirical_probability,
    threshold_source,
    sampling_period,
    scale=True,
):
    return {
        "name": name,
        "formular": formular,
        "horizon": horizon,
        "target_falsification_probability": target_falsification_probability,
        "probability_safety_margin": probability_safety_margin,
        "calibration_samples": calibration_samples,
        "calibration_seed": calibration_seed,
        "calibrated_threshold": calibrated_threshold,
        "calibrated_empirical_probability": calibrated_empirical_probability,
        "threshold_source": threshold_source,
        "strict_horizon_check": True,
        "sampling_period": sampling_period,
        "scale": scale,
    }

def _build_io_features(spec):
    input_features = tuple(
        _piecewise_input(
            f"IN_{index}",
            value_range[0],
            value_range[1],
            spec["piece_durations"],
            spec["signal_sampling_period"],
        )
        for index, value_range in enumerate(spec["input_ranges"], start=1)
    )
    output_feature = _continuous_output(
        "OUT_1",
        spec["output_range"][0],
        spec["output_range"][1],
        spec["signal_sampling_period"],
    )
    return input_features, output_feature


def _make_calibration_sample(spec, simulator, score_fn):
    def sample(rng):
        input_values = []
        control_point_count = len(spec["piece_durations"])
        for min_value, max_value in spec["input_ranges"]:
            control_points = rng.uniform(min_value, max_value, size=control_point_count)
            _, values = _expand_control_points(control_points, spec["piece_durations"], spec["signal_sampling_period"])
            input_values.append(values)

        output_values = simulator(*input_values)
        return score_fn(output_values, input_values)

    return sample


# History helpers

def load_history(path: Path) -> pd.DataFrame:
    required_columns = {"k", "lineage_step", "rho", "proposer"}
    df = pd.read_csv(path)
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"history.csv missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("history.csv has no rows")

    df = df.copy()
    df["k"] = pd.to_numeric(df["k"], errors="coerce").astype("Int64")
    df["lineage_step"] = pd.to_numeric(df["lineage_step"], errors="coerce").fillna(0).astype("Int64")
    df["rho"] = pd.to_numeric(df["rho"], errors="coerce")
    return df.dropna(subset=["k", "lineage_step"])


def build_parent_map(df: pd.DataFrame) -> dict[int, int]:
    parent_map: dict[int, int] = {}
    for row in df.itertuples(index=False):
        k = int(row.k)
        parent = int(row.lineage_step) if row.lineage_step is not None else 0
        parent_map[k] = parent
    return parent_map


def compute_depths(parent_map: dict[int, int]) -> dict[int, int]:
    depth_cache: dict[int, int] = {}

    def _depth(k: int) -> int:
        if k in depth_cache:
            return depth_cache[k]
        parent = parent_map.get(k, 0)
        if parent <= 0 or parent == k:
            depth_cache[k] = 0
        else:
            depth_cache[k] = _depth(parent) + 1
        return depth_cache[k]

    for node in parent_map:
        _depth(node)
    return depth_cache


def critical_path(df: pd.DataFrame, parent_map: dict[int, int]) -> set[int]:
    if df.empty:
        return set()

    best = df.loc[df["rho"].idxmin()] if df["rho"].notna().any() else df.iloc[0]
    path: set[int] = set()
    cursor = int(best.k)
    while cursor not in path:
        path.add(cursor)
        parent = parent_map.get(cursor, 0)
        if parent <= 0:
            break
        cursor = parent
    return path


def plot_lineage(df, parent_map, depths, critical, *, out_path: Path, show=False):
    # Best-effort plotting: avoid hard import dependency for test collection.
    try:
        import importlib

        matplotlib = importlib.import_module("matplotlib")
        matplotlib.use("Agg")
        plt = importlib.import_module("matplotlib.pyplot")
        nx = importlib.import_module("networkx")
    except Exception:
        return None

    graph = nx.DiGraph()
    for row in df.itertuples(index=False):
        k = int(row.k)
        graph.add_node(k, proposer=getattr(row, "proposer", None), rho=getattr(row, "rho", None))
    for child, parent in parent_map.items():
        if parent > 0 and child in graph and parent in graph:
            graph.add_edge(parent, child)

    positions = {}
    levels: dict[int, list[int]] = {}
    for node in graph.nodes:
        levels.setdefault(depths.get(node, 0), []).append(node)
    for depth in sorted(levels):
        nodes = sorted(set(levels[depth]))
        count = len(nodes)
        xs = [0.0] if count == 1 else np.linspace(-2.5, 2.5, num=count)
        for node, x in zip(nodes, xs):
            positions[node] = (float(x), -float(depth))

    fig, ax = plt.subplots(figsize=(12, 7))
    nx.draw_networkx_nodes(graph, positions, node_size=40, node_color="#6baed6", ax=ax)

    critical_edges = {(parent_map[c], c) for c in critical if parent_map.get(c, 0) in critical}
    other_edges = [edge for edge in graph.edges if edge not in critical_edges]
    if other_edges:
        nx.draw_networkx_edges(graph, positions, edgelist=other_edges, arrows=True, width=0.6, alpha=0.3, ax=ax)
    if critical_edges:
        nx.draw_networkx_edges(
            graph,
            positions,
            edgelist=list(critical_edges),
            arrows=True,
            width=2.8,
            edge_color="#d62728",
            alpha=0.9,
            ax=ax,
        )
        nx.draw_networkx_nodes(graph, positions, nodelist=list(critical), node_size=70, node_color="#d62728", ax=ax)

    ax.set_title("Lineage relationships (critical path highlighted)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(Path(out_path), dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return out_path


# Benchmark configuration

# =======================Benchmarks and requirements=======================

SUT_SPECS = {
    "sut1": {
        "name": "s1r1",
        "piece_durations": [10] * 12,
        "signal_sampling_period": 0.1,
        "monitor_sampling_period": 0.01,
        "input_ranges": ((0, 10), (0, 10)),
        "output_range": (0, 60),
        "target_falsification_probability": 0.005,
        "probability_safety_margin": 0.002,
        "calibration_samples": 3000,
        "horizon": 100,
        "calibration_seed": 42,
        "default_stl_threshold": 80.618242,
        "formula_template": "always[0,{horizon}] OUT_1 <= {threshold:.6f}",
    },
    "sut2": {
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
            "always[0,{horizon}]( eventually[0,5]( always[0,59]( IN_1 >= {threshold:.6f} ) )"
            " -> eventually[0,6]( always[0,2]( OUT_1 <= {recovery_threshold:.6f} ) ) )"
        ),
    },
    "sut3": {
        "name": "s3r1",
        "piece_durations": [6] * 8,
        "signal_sampling_period": 0.02,
        "monitor_sampling_period": 0.01,
        "input_ranges": ((-4, 10),),
        "output_range": (0, 12),
        "target_falsification_probability": 0.05,
        "probability_safety_margin": 0.002,
        "calibration_samples": 3000,
        "horizon": 64,
        "calibration_seed": 42,
        "default_stl_threshold": None,
        "formula_template": (
            "always[3,{horizon}]( finally[0,4]( OUT_1 >= {threshold:.6f} )"
            " -> finally[0,4]( OUT_1 <= {threshold:.6f} ) )"
        ),
    },
}

SUT1 = SUT_SPECS["sut1"]
SUT2 = SUT_SPECS["sut2"]
SUT3 = SUT_SPECS["sut3"]




# SUT simulators

def _simulate_sut1_output(IN_1, IN_2):
    n = min(len(IN_1), len(IN_2))
    IN_1 = np.asarray(IN_1[:n], dtype=float)
    IN_2 = np.asarray(IN_2[:n], dtype=float)
    OUT_1 = np.empty(n, dtype=float)

    x1 = 0.0
    x2 = 0.0
    for t in range(n):
        delayed_2 = IN_2[t - 1] if t > 0 else IN_2[0]
        x1 = 0.95 * x1 + 0.8 * IN_1[t] - 1.0 * delayed_2
        x1 = np.clip(x1, -4.0, 4.0)

        x2 = 0.90 * x2 + 0.4 * x1 + 0.15 * np.tanh(2.0 * IN_1[t] - IN_2[t])
        x2 = np.clip(x2, -4.0, 4.0)

        OUT_1[t] = 30.0 + 5.0 * x1 + 4.0 * x2 + 1.5 * IN_1[t] - 2.5 * IN_2[t]

    return OUT_1


def _simulate_sut2_output(IN_1):
    IN_1 = np.asarray(IN_1, dtype=float)
    n = IN_1.size
    OUT_1 = np.empty(n, dtype=float)

    x1 = 0.0
    x2 = 0.0
    x3 = 0.0
    hold = 0.0
    for t in range(n):
        current = IN_1[t]
        delayed_1 = IN_1[t - 4] if t >= 4 else IN_1[0]
        delayed_2 = IN_1[t - 12] if t >= 12 else IN_1[0]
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

        OUT_1[t] = (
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

    return np.clip(OUT_1, SUT2["output_range"][0], SUT2["output_range"][1])


def _simulate_sut3_output(IN_1):
    IN_1 = np.asarray(IN_1, dtype=float)
    n = IN_1.size
    OUT_1 = np.empty(n, dtype=float)

    low, high = SUT3["input_ranges"][0]
    span = float(high - low)
    x1 = 0.0
    x2 = 0.0
    x3 = 0.0
    x4 = 0.0
    envelope = 0.0
    for t in range(n):
        current = IN_1[t]
        normalized = np.clip((current - low) / span, 0.0, 1.0)
        interior_bias = 4.0 * normalized * (1.0 - normalized)
        center_distance = current - 3.0
        ridge_left = np.exp(-((current - 1.6) * (current - 1.6)) / 0.42)
        ridge_right = np.exp(-((current - 5.6) * (current - 5.6)) / 0.78)
        ridge_middle = np.exp(-(center_distance * center_distance) / 1.35)
        boundary_penalty = 1.0 - interior_bias

        envelope = 0.91 * envelope + 0.27 * interior_bias + 0.12 * np.sin(0.55 * t + 0.35 * current)
        envelope = np.clip(envelope, -2.5, 2.5)

        x1 = 0.92 * x1 + 0.44 * np.tanh(1.1 * center_distance) + 0.18 * ridge_middle - 0.08 * boundary_penalty
        x1 = np.clip(x1, -2.5, 2.5)

        x2 = 0.89 * x2 + 0.31 * x1 + 0.24 * ridge_left + 0.15 * np.sin(0.8 * t + current) - 0.14 * boundary_penalty
        x2 = np.clip(x2, -2.5, 2.5)

        x3 = 0.87 * x3 + 0.28 * x2 + 0.21 * ridge_right + 0.11 * np.tanh(envelope + x1)
        x3 = np.clip(x3, -2.5, 2.5)

        x4 = 0.90 * x4 + 0.33 * np.tanh(x3 + 0.25 * x2) + 0.19 * ridge_middle * np.cos(0.4 * t)
        x4 = np.clip(x4, -2.5, 2.5)

        OUT_1[t] = (
            0.08 * current
            + 1.35 * interior_bias
            + 0.95 * ridge_middle
            + 0.65 * ridge_left
            + 0.55 * ridge_right
            + 0.48 * np.tanh(x1)
            + 0.40 * np.tanh(x2)
            + 0.34 * np.tanh(x3)
            + 0.26 * x4
            + 0.12 * np.sin(0.9 * t + 0.6 * center_distance)
            - 0.45 * boundary_penalty * (1.0 + np.abs(center_distance))
        )

    return np.clip(OUT_1, SUT3["output_range"][0], SUT3["output_range"][1])



# Feature and calibration setup

SUT1_INPUT_FEATURES, SUT1_OUTPUT_FEATURE = _build_io_features(SUT1)
SUT2_INPUT_FEATURES, SUT2_OUTPUT_FEATURE = _build_io_features(SUT2)
SUT3_INPUT_FEATURES, SUT3_OUTPUT_FEATURE = _build_io_features(SUT3)

def _resolve_stl_threshold(spec, simulator, score_fn):
    default_threshold = spec.get("default_stl_threshold")
    if default_threshold is not None:
        return float(default_threshold), None, "default"

    threshold, empirical_probability = _calibrate_threshold(
        sample_count=spec["calibration_samples"],
        seed=spec["calibration_seed"],
        safety_margin=spec["probability_safety_margin"],
        target_falsification_probability=spec["target_falsification_probability"],
        sample_fn=_make_calibration_sample(spec, simulator, score_fn),
    )
    return threshold, empirical_probability, "calibrated"

THRESHOLD_STRATEGIES = {
    "sut1": (_simulate_sut1_output, lambda output_values, _input_values: np.max(output_values)),
    "sut2": (_simulate_sut2_output, lambda output_values, input_values: np.max(np.abs(output_values - input_values[0]))),
    "sut3": (_simulate_sut3_output, lambda output_values, _input_values: np.max(output_values)),
}

_REQUIREMENTS_CACHE: dict[str, dict] = {}


def get_requirement_for_benchmark(benchmark):
    cached = _REQUIREMENTS_CACHE.get(benchmark)
    if cached is not None:
        return cached

    spec = SUT_SPECS[benchmark]
    simulator, score_fn = THRESHOLD_STRATEGIES[benchmark]
    if benchmark == "sut2":
        calibrated_threshold = float(spec["default_stl_threshold"])
        calibrated_empirical_probability = None
        threshold_source = "default"
        formular = spec["formula_template"].format(
            horizon=spec["horizon"],
            threshold=calibrated_threshold,
            recovery_threshold=spec["recovery_threshold"],
        )
    else:
        calibrated_threshold, calibrated_empirical_probability, threshold_source = _resolve_stl_threshold(
            spec,
            simulator,
            score_fn,
        )
        formular = spec["formula_template"].format(horizon=spec["horizon"], threshold=calibrated_threshold)

    req = _build_requirement(
        name=spec["name"],
        formular=formular,
        horizon=spec["horizon"],
        target_falsification_probability=spec["target_falsification_probability"],
        probability_safety_margin=spec["probability_safety_margin"],
        calibration_samples=spec["calibration_samples"],
        calibration_seed=spec["calibration_seed"],
        calibrated_threshold=calibrated_threshold,
        calibrated_empirical_probability=calibrated_empirical_probability,
        threshold_source=threshold_source,
        sampling_period=spec["monitor_sampling_period"],
        scale=True,
    )
    _REQUIREMENTS_CACHE[benchmark] = req
    return req


# SUT wrappers

def sut1(IN_1, IN_2):
    timestamps, IN_1_values = _expand_control_points(IN_1, SUT1["piece_durations"], SUT1["signal_sampling_period"])
    _, IN_2_values = _expand_control_points(IN_2, SUT1["piece_durations"], SUT1["signal_sampling_period"])
    OUT_1_values = _simulate_sut1_output(IN_1_values, IN_2_values)
    return [[timestamps, OUT_1_values]]
sut1.__annotations__ = {
    "IN_1": SUT1_INPUT_FEATURES[0],
    "IN_2": SUT1_INPUT_FEATURES[1],
    "return": FeatureVector(features=[SUT1_OUTPUT_FEATURE]),
}

def sut2(IN_1):
    timestamps, IN_1_values = _expand_control_points(IN_1, SUT2["piece_durations"], SUT2["signal_sampling_period"])
    OUT_1_values = _simulate_sut2_output(IN_1_values)
    return [[timestamps, OUT_1_values]]
sut2.__annotations__ = {
    "IN_1": SUT2_INPUT_FEATURES[0],
    "return": FeatureVector(features=[SUT2_OUTPUT_FEATURE]),
}


def sut3(IN_1):
    timestamps, IN_1_values = _expand_control_points(IN_1, SUT3["piece_durations"], SUT3["signal_sampling_period"])
    OUT_1_values = _simulate_sut3_output(IN_1_values)
    return [[timestamps, OUT_1_values]]
sut3.__annotations__ = {
    "IN_1": SUT3_INPUT_FEATURES[0],
    "return": FeatureVector(features=[SUT3_OUTPUT_FEATURE]),
}


# Benchmark registry

benchmarks = {"sut1": sut1, "sut2": sut2, "sut3": sut3}


DEFAULT_BENCHMARK = "sut1"


# Test entry point

def _build_tsg_parameters(identifier, results_dir, execution_budget, seed):
    tsg_parameters = get_LLM_inloop_parameters("default")
    tsg_parameters["execution_budget"] = execution_budget
    tsg_parameters["stop_on_falsification"] = True
    tsg_parameters["client_parameters"]["log_base_dir"] = results_dir
    tsg_parameters["seed"] = seed

    if identifier == "STOCHASTIC-ONLY":
        tsg_parameters["scheduler"]["q_min"] = 0.0
        tsg_parameters["initial_weights"] = {"LLM": 0.0, "Stochastic": 1.0}
        tsg_parameters["client_parameters"]["model_type"] = "mock"
        tsg = LLM_TestSuiteGeneratorInLoop(parameters=tsg_parameters)
    elif identifier == "MOCK-LLM-ONLY":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["client_parameters"]["model_type"] = "mock"
        tsg_parameters["interface_aliasing"]["enabled"] = True
        tsg = LLM_TestSuiteGeneratorInLoop(parameters=tsg_parameters)
    elif identifier == "LLM-ONLY-GPT-5-2025-08-07":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["max_candidates"] = 8
        tsg_parameters["interface_aliasing"]["enabled"] = True
        tsg_parameters["client_parameters"].update(
            {
                "model_type": "openai_env",
                "model": "gpt-5-2025-08-07",
                "max_tokens": 25000,
            }
        )
        tsg = LLM_TestSuiteGeneratorInLoop(parameters=tsg_parameters)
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
            "temperature": 0.0,
            "top_p": 0.1,
            "max_tokens": 4096,                 # mapped to Ollama num_predict
            "request_timeout": 180,             # recommend lower than 500 to avoid long stalls
            "ollama_response_format": "json_schema",
            "ollama_think": False,              # key for reducing long reasoning
            "ollama_debug_dump_raw_response": True,
            }
        )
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


def test_synthetic_benchmarks():
    target_sut_names = [ 'sut2']
    execution_budget = 1500
    seeds = [1]
    # identifiers = [ 'MOCK-LLM-ONLY', 'STOCHASTIC-ONLY'] # OGAN-ORIGINAL, MOCK-LLM-ONLY, STOCHASTIC-ONLY, LLM-ONLY-GPT-5-2025-08-07, LLM-ONLY-DEEPSEEK-R1-8B
    identifiers = [ 'LLM-ONLY-DEEPSEEK-R1-8B']  
    # identifiers = [ 'OGAN-ORIGINAL',  'STOCHASTIC-ONLY', 'MOCK-LLM-ONLY']  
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
                    results_dir = f"./Experiments/Trace_Generation/{identifier}/{benchmark}_{req['name']}_real_results"
                    tsg_parameters, tsg = _build_tsg_parameters(identifier, results_dir, execution_budget, seed)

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

                    run_dir = Path(results_dir) / tsg.parameters.get("run_uuid", tsg.parameters.get("run_id", "run"))
                    run_dir.mkdir(parents=True, exist_ok=True)

                    history_path = None
                    llm_loop = getattr(tester, "llm_loop", None)
                    if llm_loop is not None:
                        ledger = getattr(llm_loop, "ledger", None)
                        projection_path = getattr(ledger, "projection_path", None) if ledger is not None else None
                        if projection_path is not None and Path(projection_path).exists():
                            history_path = Path(projection_path)

                    if history_path is None:
                        projected_history = run_dir / "history.csv"
                        if projected_history.exists():
                            history_path = projected_history

                    # Emit lineage plot directly from history.csv; skip DOT/Graphviz artifacts.
                    try:
                        if history_path is not None and history_path.exists():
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
from __future__ import annotations

import argparse
import csv
import dill as pickle
import glob
import os
import random
import re
import time
from datetime import datetime
from typing import Iterable, List, Sequence

import numpy as np
import torch

from models.config import get_requirement, get_sut, requirements
from stgem.limit import ExecutionCount
from stgem.task import falsify
from stgem.testsuitegenerator import parameters
from stgem.testsuitegenerator.cfogan import (
    ContinousFalsificationAlgorithm,
    build_transfer_parameters,
)


os.environ["CUDA_VISIBLE_DEVICES"] = ""

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Keep results and pickles under the repository root (the directory containing this script).
ROOT_DIR = _SCRIPT_DIR
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
PICKLE_ROOT_BASE = os.path.join(RESULTS_DIR, "pickles")
PRETRAINED_ROOT = os.path.join(ROOT_DIR, "pretrained_models")

MODEL_PATTERN_MAP = {
    "AT": "Autotrans_shift*",
    "CC": "cars*",
    "F16": "run_f16*",
    "NN": "run_neural*",
    "PM": "Model1*",
}

DEFAULT_INITIAL_ITERATIONS = 1000
DEFAULT_TRANSFER_ITERATIONS = 1000
DEFAULT_BASELINE_ITERATIONS = 1000
DEFAULT_ADAPTATION_MODE = "both"
DEFAULT_MODEL_PATTERN = "Autotrans_shift*"
DEFAULT_NETWORK_TYPE = "convolution"
DEFAULT_RANDOM_SEARCH_PROPORTION = 0.08
DEFAULT_SHRINK_FACTOR = 0.9
DEFAULT_THETA_CONSTANT = 0.15
MODEL_SEED_MULTIPLIER = 10

CSV_FIELDNAMES = [
    "replica",
    "replica_seed",
    "model_file",
    "model_idx",
    "formula_idx",
    "formula",
    "falsified",
    "iterations_used",
    "execution_time",
    "error",
    "transfer_learning",
    "test_result",
]


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_formulas(benchmark: str) -> dict:
    benchmark = benchmark.upper()
    requirement_collection = requirements[benchmark]

    if isinstance(requirement_collection, dict):
        requirement_names = list(requirement_collection.keys())
    else:
        requirement_names = list(requirement_collection)

    requirement_names.sort()

    return {
        requirement: get_requirement(benchmark, requirement)[0][0]
        for requirement in requirement_names
    }


def get_model_list(model_pattern: str, model_dir: str | None = None) -> List[str]:
    """Get a list of available mutated models matching the given pattern."""

    if model_dir is None:
        if model_pattern.startswith("Autotrans"):
            model_dir = os.path.join("models", "at")
        elif model_pattern.startswith("cars"):
            model_dir = os.path.join("models", "cc")
        elif model_pattern.startswith("run_f16"):
            model_dir = os.path.join("models", "f16")
        elif model_pattern.startswith("run_neural"):
            model_dir = os.path.join("models", "nn")
        elif model_pattern.startswith("Model"):
            model_dir = os.path.join("models", "pm")
        else:
            model_dir = os.path.join("models")

    if model_pattern.startswith("Autotrans") or model_pattern.startswith("cars"):
        extension = "mdl"
    elif model_pattern.startswith("run"):
        extension = "m"
    else:
        extension = "slx"

    base_model = (
        model_pattern.split("_mut_")[0]
        if "_mut_" in model_pattern
        else model_pattern.rstrip("*")
    )

    model_files = glob.glob(os.path.join(model_dir, f"{model_pattern}.{extension}"))
    model_files = [os.path.splitext(os.path.basename(f))[0] for f in model_files]

    def sort_key(name: str) -> tuple:
        match = re.search(r"_mut_(\d+)", name)
        if match:
            return (1, int(match.group(1)))
        return (0, name)

    model_files.sort(key=sort_key)

    original_model_path = os.path.join(model_dir, f"{base_model}.{extension}")
    if base_model not in model_files and os.path.exists(original_model_path):
        model_files.insert(0, base_model)

    if not model_files:
        print(
            f"WARNING: No models found matching pattern '{model_pattern}' in "
            f"directory '{model_dir}'"
        )

    return model_files


def log_experiment_configuration(
    network_type,
    model_parameters,
    generator_parameters,
    random_search_proportion,
    theta_constant,
    model_type,
    warmup_description,
):
    generator_hidden_neurons = (
        model_parameters.get("generator_mlm_parameters", {}).get(
            "hidden_neurons", "NOT SET"
        )
    )
    print(f"Network type: {network_type}")
    print(f"Generator hidden neurons: {generator_hidden_neurons}")

    discriminator_parameters = model_parameters.get("discriminator_mlm_parameters", {})
    if network_type == "convolution":
        feature_maps = discriminator_parameters.get("feature_maps", "NOT SET")
        kernel_sizes = discriminator_parameters.get("kernel_sizes", "NOT SET")
        dense_neurons = discriminator_parameters.get("dense_neurons", "NOT SET")
        print(f"Discriminator feature maps: {feature_maps}")
        print(f"Discriminator kernel sizes: {kernel_sizes}")
        print(f"Discriminator dense neurons: {dense_neurons}")
    else:
        hidden_neurons = discriminator_parameters.get("hidden_neurons", "NOT SET")
        print(f"Discriminator hidden neurons: {hidden_neurons}")

    if isinstance(generator_parameters, dict):
        generator_pretrained = generator_parameters.get("generator_pretrained", "NOT SET")
        discriminator_pretrained = generator_parameters.get(
            "discriminator_pretrained", "NOT SET"
        )
    else:
        generator_pretrained = "NOT SET"
        discriminator_pretrained = "NOT SET"

    print(f"Generator pretrained: {generator_pretrained}")
    print(f"Discriminator pretrained: {discriminator_pretrained}")
    print(f"Random search proportion: {random_search_proportion}")
    print(f"Theta constant: {theta_constant}")
    print(f"Warm-up period: {warmup_description}")
    print(f"Model type: {model_type}")


def write_results_csv(csv_filename: str, all_results: List[dict]) -> None:
    """Persist cumulative experiment results to disk."""

    with open(csv_filename, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=CSV_FIELDNAMES)
        if len(all_results) <= 1:
            writer.writeheader()
        writer.writerows(all_results)


def modify_parameters(
    model_idx: int,
    replica_idx: int,
    formula_idx: int,
    shrink_factor: float = DEFAULT_SHRINK_FACTOR,
    budget: int = DEFAULT_TRANSFER_ITERATIONS,
    network_type: str = DEFAULT_NETWORK_TYPE,
    theta_constant: float = DEFAULT_THETA_CONSTANT,
    adaptation_mode: str = DEFAULT_ADAPTATION_MODE,
    random_search_proportion: float = DEFAULT_RANDOM_SEARCH_PROPORTION,
    verbose: bool = False):
    # Use base parameters for the first model and transfer-aware parameters
    # for later revisions.
    base_parameters = parameters.get_parameters(
        identifier="cf",
        execution_budget=budget,
        network_type=network_type,
        theta_constant=theta_constant,
        random_search_proportion=random_search_proportion,
    )

    if model_idx == 0:
        return base_parameters

    print("Using weights from previous model (transfer learning)")
    if verbose:
        print(f"Using network_type: {network_type}")

    # Extend network capacity and wire pretrained weight paths for transfer.
    return build_transfer_parameters(
        base_parameters=base_parameters,
        model_idx=model_idx,
        replica_idx=replica_idx,
        formula_idx=formula_idx,
        shrink_factor=shrink_factor,
        adaptation_mode=adaptation_mode,
        pretrained_root=PRETRAINED_ROOT,
        verbose=verbose,
    )


def run_experiments_on_multiple_models(
    *,
    algorithm_type: str,
    seed: int,
    benchmark: str,
    iterations: Sequence[int],
    adaptation_mode: str | None,
    model_pattern: str,
    replicas: int,
    random_search_proportion: float,
    network_type: str,
    shrink_factor: float,
    theta_constant: float,
    pickle_mode: str,
    verbose: bool,
) -> str | None:
    """Run experiments across multiple models for the requested algorithm type."""

    use_transfer_learning = algorithm_type == "cfogan"
    algorithm_label = "cfogan" if use_transfer_learning else "baseline"

    model_files = get_model_list(model_pattern)
    if not model_files:
        print(f"No models found matching pattern: {model_pattern}")
        return None

    print(f"Found {len(model_files)} models to test:")
    for idx, model in enumerate(model_files, start=1):
        print(f"  {idx}. {model}")

    formulas_dict = get_formulas(benchmark)
    formulas = list(formulas_dict.values())

    num_iterations_initial = iterations[0]
    num_iterations_transfer = iterations[1] if len(iterations) > 1 else iterations[0]

    if not use_transfer_learning:
        num_iterations_transfer = num_iterations_initial

    print(f"Using benchmark: {benchmark} with base seed: {seed}")
    print(f"Loaded formulas: {len(formulas)}")
    print(
        f"Initial iterations: {num_iterations_initial}, "
        f"Transfer iterations: {num_iterations_transfer}"
    )
    print(f"Network type: {network_type}")
    if use_transfer_learning:
        print(f"Adaptation mode: {adaptation_mode} neural network(s)")
    print(f"Running {replicas} replica(s) for each model")

    all_results: List[dict] = []

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "csv"), exist_ok=True)
    os.makedirs(PICKLE_ROOT_BASE, exist_ok=True)
    if use_transfer_learning:
        os.makedirs(PRETRAINED_ROOT, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if use_transfer_learning:
        csv_filename = (
            "results/csv/"
            f"cfogan_results_{benchmark}_{network_type}_"
            f"replicas{replicas}_{timestamp}.csv"
        )
    else:
        csv_filename = (
            "results/csv/"
            f"baseline_non-transfer_results_{benchmark}_{network_type}_"
            f"replicas{replicas}_{timestamp}.csv"
        )

    for replica_idx in range(replicas):
        replica_seed_prefix = (seed + replica_idx) * MODEL_SEED_MULTIPLIER
        print(
            f"\n\n========== STARTING REPLICA {replica_idx + 1}/{replicas} "
            f"(Seed: {replica_seed_prefix}) =========="
        )

        for formula_idx, formula in enumerate(formulas):
            print(
                f"\n=== Replica {replica_idx + 1}, "
                f"Running formula {formula_idx + 1}/{len(formulas)} ==="
            )

            for model_idx, model_file in enumerate(model_files):
                print(
                    f"\n=== Model {model_idx + 1}/{len(model_files)}: {model_file} ==="
                )
                start_time = time.time()
                model_digit = model_idx % MODEL_SEED_MULTIPLIER
                structured_seed = replica_seed_prefix + model_digit
                set_seed(structured_seed)

                sut = get_sut(benchmark, "normal", model_file=model_file)

                is_transfer_model = use_transfer_learning and model_idx > 0

                if use_transfer_learning:
                    current_random_search_proportion = (
                        random_search_proportion
                        if model_idx == 0
                        else max(0.01, 0.04 - (model_idx - 1) * 0.01)
                    )

                    transfer_theta_base = theta_constant * 0.53  
                    current_theta_constant = (
                        theta_constant
                        if model_idx == 0
                        else max(theta_constant * 0.27, transfer_theta_base - (model_idx - 1) * 0.01)
                    )

                    iteration_budget = (
                        num_iterations_initial
                        if model_idx == 0
                        else num_iterations_transfer
                    )
                else:
                    current_random_search_proportion = random_search_proportion
                    current_theta_constant = theta_constant
                    iteration_budget = num_iterations_initial

                base_parameters = parameters.get_parameters(
                    identifier="cf",
                    execution_budget=iteration_budget,
                    network_type=network_type,
                    theta_constant=current_theta_constant,
                    random_search_proportion=current_random_search_proportion,
                )

                if is_transfer_model:
                    current_parameters = modify_parameters(
                        model_idx=model_idx,
                        replica_idx=replica_idx,
                        formula_idx=formula_idx,
                        shrink_factor=shrink_factor,
                        budget=iteration_budget,
                        network_type=network_type,
                        theta_constant=current_theta_constant,
                        adaptation_mode=adaptation_mode or "both",
                        random_search_proportion=current_random_search_proportion,
                        verbose=verbose,
                    )
                else:
                    current_parameters = base_parameters

                generator_parameters = current_parameters["generator_parameters"]
                model_parameters = current_parameters["model_parameters"]
                current_parameters["train_delay"] = 1

                if verbose:
                    log_experiment_configuration(
                        network_type=network_type,
                        model_parameters=model_parameters,
                        generator_parameters=generator_parameters,
                        random_search_proportion=current_random_search_proportion,
                        theta_constant=current_theta_constant,
                        model_type=(
                            "Transfer Learning"
                            if is_transfer_model
                            else "Baseline (from scratch)"
                        ),
                        warmup_description=(
                            "0 (eliminated for transfer learning)"
                            if is_transfer_model
                            else "30 iterations"
                        ),
                    )

                adaptation_setting = None if not is_transfer_model else adaptation_mode
                freeze_except_last = is_transfer_model

                generator = ContinousFalsificationAlgorithm(
                    parameters=current_parameters,
                    adaptation_mode=adaptation_setting,
                    generator_parameters=generator_parameters,
                    model_parameters=model_parameters,
                    random_search_proportion=current_random_search_proportion,
                    freeze_except_last=freeze_except_last,
                    pretrained_root=PRETRAINED_ROOT,
                    replica_idx=replica_idx,
                    formula_idx=formula_idx,
                    model_idx=model_idx,
                    auto_transfer=use_transfer_learning,
                    auto_save_weights=use_transfer_learning,
                    verbose=verbose,
                )

                generator.setup(seed=structured_seed)

                print(
                    "Current structured seed: " if not use_transfer_learning else "Current model seed: ",
                    structured_seed,
                    sep="",
                )

                sampling_period = (
                    0.001 if benchmark in ["NN", "PM"] else 0.01
                )

                test_result = falsify(
                    sut=sut,
                    formula=formula,
                    limit=ExecutionCount(iteration_budget),
                    test_suite_generator=generator,
                    sampling_period=sampling_period,
                    strict_horizon_check=False,
                )

                duration = time.time() - start_time

                try:
                    cr, ar, tsg = test_result
                    robustness_data = cr["robustness"]
                    min_robustness = (
                        robustness_data.min()
                        if hasattr(robustness_data, "min")
                        else (
                            min(robustness_data)
                            if robustness_data
                            else 1
                        )
                    )
                    falsified = min_robustness <= 0
                    iterations_used = len(ar)
                    error_msg = ""

                    pickle_dir = os.path.join(
                        PICKLE_ROOT_BASE,
                        algorithm_label,
                        f"replica_{replica_idx}",
                        benchmark,
                        f"formula_{formula_idx}",
                    )
                    os.makedirs(pickle_dir, exist_ok=True)
                    pickle_filename = os.path.join(
                        pickle_dir, f"{model_file}_model{model_idx}.pkl"
                    )
                    if pickle_mode == "full":
                        with open(pickle_filename, "wb") as handle:
                            pickle.dump(test_result, handle)
                    else:
                        cr.to_pickle(pickle_filename)
                except Exception as exc:
                    min_robustness = 1.0
                    falsified = False
                    iterations_used = iteration_budget
                    error_msg = str(exc)
                    pickle_filename = "N/A (error occurred)"
                    print(f"Error during falsification: {exc}")

                result = {
                    "replica": replica_idx + 1,
                    "replica_seed": structured_seed,
                    "model_file": model_file,
                    "model_idx": model_idx,
                    "formula_idx": formula_idx,
                    "formula": formula,
                    "falsified": "Falsified" if falsified else "Not Falsified",
                    "iterations_used": iterations_used,
                    "execution_time": round(duration, 2),
                    "error": error_msg,
                    "transfer_learning": use_transfer_learning and model_idx > 0,
                    "test_result": pickle_filename,
                }

                all_results.append(result)

            print(f"  Result: {result['falsified']}")
            print(f"  Time: {duration:.2f}s, Iterations: {iterations_used}")

            write_results_csv(csv_filename, all_results)

    print("\n=== Results Summary ===")
    print(
        f"{'Replica':8} | {'Model':20} | {'Formula':10} | {'Falsified':10} | "
        f"{'Time (s)':8} | {'Iterations':10}"
    )
    print("-" * 90)

    for replica in range(1, replicas + 1):
        replica_results = [r for r in all_results if r["replica"] == replica]
        if not replica_results:
            continue

        print(f"\n--- Replica {replica} ---")
        for idx, formula in enumerate(formulas):
            formula_results = [r for r in replica_results if r["formula_idx"] == idx]
            for result in formula_results:
                model_file = result["model_file"]
                falsified = "Yes" if result["falsified"] == "Falsified" else "No"
                time_taken = f"{result['execution_time']:.2f}"
                iterations_used = str(result["iterations_used"])
                formula_idx_str = f"F{result['formula_idx']}"
                print(
                    f"{result['replica']:8} | {model_file:20} | {formula_idx_str:10} | "
                    f"{falsified:10} | {time_taken:8} | {iterations_used:10}"
                )

    print(f"\nAll results saved to: {csv_filename}")
    return csv_filename


def _print_summary(csv_files: Iterable[str]) -> None:
    csv_files = [path for path in csv_files if path]
    if not csv_files:
        print("No CSV files were generated. Check the logs above for warnings.")
        return

    print("\nGenerated result files:")
    for path in csv_files:
        print(f"- {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CF-OGAN or non-transfer baseline experiments with default settings.",
    )
    parser.add_argument(
        "--benchmarks",
        type=str,
        default="AT,CC,NN,F16,PM",
        help=(
            "Comma-separated list of benchmarks to run. Default mirrors the CF-OGAN "
            "multi-model script: AT,CC,NN,F16,PM"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Base random seed to use (default: 1).",
    )
    parser.add_argument(
        "--replicas",
        type=int,
        default=10,
        help="Number of replicas to run for each configuration (default: 10).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output matching the underlying experiment scripts.",
    )
    parser.add_argument(
        "--type",
        choices=["cfogan", "baseline"],
    default="cfogan",
        help="Select which experiment pipeline to execute (default: cfogan).",
    )
    parser.add_argument(
        "--pickle-mode",
        choices=["counterexamples", "full"],
        default="counterexamples",
        help="Save only counterexamples or the full test_result tuple.",
    )

    args = parser.parse_args()
    args.benchmark_list = [
        benchmark.strip().upper()
        for benchmark in args.benchmarks.split(",")
        if benchmark.strip()
    ]
    if not args.benchmark_list:
        raise ValueError("At least one benchmark must be specified via --benchmarks.")
    return args


def main() -> None:
    args = parse_args()

    print(f"Running experiments for benchmarks: {args.benchmark_list}")

    csv_files = []
    for benchmark in args.benchmark_list:
        print(f"\n\n===== STARTING BENCHMARK: {benchmark} =====\n")
        model_pattern = MODEL_PATTERN_MAP.get(benchmark, DEFAULT_MODEL_PATTERN)
        
        if benchmark in ["AT", "CC"]:
            theta_constant = 0.25
        else:
            theta_constant = DEFAULT_THETA_CONSTANT
        
        print(f"Using theta_constant={theta_constant} for benchmark {benchmark}")
        
        if args.type == "cfogan":
            csv_file = run_experiments_on_multiple_models(
                algorithm_type="cfogan",
                seed=args.seed,
                benchmark=benchmark,
                iterations=[DEFAULT_INITIAL_ITERATIONS, DEFAULT_TRANSFER_ITERATIONS],
                adaptation_mode=DEFAULT_ADAPTATION_MODE,
                model_pattern=model_pattern,
                replicas=args.replicas,
                random_search_proportion=DEFAULT_RANDOM_SEARCH_PROPORTION,
                network_type="dense" if model_pattern == "run_f16*" else DEFAULT_NETWORK_TYPE,
                shrink_factor=DEFAULT_SHRINK_FACTOR,
                theta_constant=theta_constant,
                pickle_mode=args.pickle_mode,
                verbose=args.verbose,
            )
        else:
            csv_file = run_experiments_on_multiple_models(
                algorithm_type="baseline",
                seed=args.seed,
                benchmark=benchmark,
                iterations=[DEFAULT_BASELINE_ITERATIONS, DEFAULT_BASELINE_ITERATIONS],
                adaptation_mode=None,
                model_pattern=model_pattern,
                replicas=args.replicas,
                random_search_proportion=DEFAULT_RANDOM_SEARCH_PROPORTION,
                network_type="dense" if model_pattern == "run_f16*" else DEFAULT_NETWORK_TYPE,
                shrink_factor=DEFAULT_SHRINK_FACTOR,
                theta_constant=theta_constant,
                pickle_mode=args.pickle_mode,
                verbose=args.verbose,
            )
        csv_files.append(csv_file)

    _print_summary(csv_files)


if __name__ == "__main__":
    main()

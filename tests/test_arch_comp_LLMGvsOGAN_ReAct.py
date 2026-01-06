from __future__ import annotations

import importlib.util
import os
import re
import sys
import uuid
from copy import deepcopy
from pathlib import Path

import pytest

from stgem.limit import ExecutionCount
from stgem.task import falsify
from stgem.testsuitegenerator.parameters_react import MethodID, get_ReAct_parameters
from stgem.testsuitegenerator.llm.logging_react import ReActTelemetry
from stgem.testsuitegenerator.llm.reporting_react import parse_react_run
from stgem.testsuitegenerator.llm.tsg_react import LLM_TestSuiteGenerator_React


def dynamic_import_models():
	package_name = "models"
	repo_root = Path(__file__).resolve().parents[1]
	package_dir = repo_root / package_name

	if not package_dir.exists():
		raise RuntimeError(
			"Missing 'models' package. Clone arch-comp models repo into the project root as 'models'."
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


def _prepare_parameters_for_seed(
	base_parameters: dict,
	seed: int,
	method_identifier: str,
	benchmark: str,
	requirements: list[str],
) -> dict:
	"""Clone base parameters and customize logging/seed for this run."""
	seed_parameters = deepcopy(base_parameters)
	seed_parameters.setdefault("experiment", {})["seeds"] = [seed]
	requirement_tokens = requirements or ["requirements"]
	requirement_label = "+".join(str(req) for req in requirement_tokens)
	safe_benchmark = benchmark or "benchmark"
	raw_name = f"{safe_benchmark}_{requirement_label}_{method_identifier}_{seed}"
	safe_name = re.sub(r"[^A-Za-z0-9_.+-]", "_", raw_name)
	run_id = f"{safe_name}_{uuid.uuid4().hex[:12]}"
	logging_cfg = dict(seed_parameters.get("logging", {}))
	results_root = Path(logging_cfg.get("results_root", "./Experiments"))
	method_root = Path(logging_cfg.get("method_root", results_root / f"{method_identifier}_Results"))
	run_dir = method_root / run_id
	logging_cfg.update(
		{
			"results_root": str(results_root),
			"method_root": str(method_root),
			"run_id": run_id,
			"run_dir": str(run_dir),
			"step_sections_log_path": str(run_dir / "steps.jsonl"),
			"validation_log_path": str(run_dir / "validation.jsonl"),
			"summary_path": str(run_dir / "summary.json"),
		}
	)
	seed_parameters["logging"] = logging_cfg
	return seed_parameters


@pytest.mark.arch_comp
def test_arch_comp_LLMGvsOGAN_react():
	try:
		get_requirement, get_sut, benchmarks, requirements = dynamic_import_models()
	except RuntimeError as exc:  # pragma: no cover - infra guard
		pytest.skip(str(exc))

	for method in [MethodID.CTRLR_EN.value]:
	# for method in [MethodID.RAND.value, MethodID.LLMR_BASE.value, MethodID.LLMR_EN.value, MethodID.CTRLR_BASE.value, MethodID.CTRLR_EN.value]:

		method_identifier = os.getenv("STGEM_REACT_METHOD", method) #     RAND, LLMR_BASE, LLMR_EN, CTRLR_BASE, CTRLR_EN
		react_parameters = get_ReAct_parameters(method_identifier)
		benchmark = "AT"
		requirement = "AT6B"
		react_parameters["experiment"]["targets"] = [{"benchmark": benchmark, "requirements": [requirement]}]

		base_budget = react_parameters["limit"].get("max_executions", 50)
		execution_budget = min(base_budget, 15)
		react_parameters["limit"]["max_executions"] = execution_budget
		react_parameters["limit"]["stl_monitor_invocations"] = execution_budget



		formulas, strict_horizon_check, sampling_period, mode = get_requirement(benchmark, requirement)
		sut = get_sut(benchmark, mode)
		target_requirements = react_parameters["experiment"]["targets"][0]["requirements"]
		seeds = react_parameters["experiment"].get("seeds", [0])
		for seed in seeds:
			seed_parameters = _prepare_parameters_for_seed(
				react_parameters,
				seed=seed,
				method_identifier=react_parameters["method_id"],
				benchmark=benchmark,
				requirements=target_requirements,
			)
			tsg = LLM_TestSuiteGenerator_React(parameters=seed_parameters)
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

			assert hasattr(all_tests, "__len__")
			assert tester is not None
			assert hasattr(critical_tests, "__len__")
			assert "robustness" in all_tests

			telemetry = tsg.telemetry
			assert telemetry is not None, "Telemetry should be initialized after Phase 6"
			assert telemetry.paths.step_sections_log.exists()

			metrics = ReActTelemetry.compute_success_metrics(
				telemetry.paths.step_sections_log,
				robustness_threshold=tsg.robustness_threshold,
				budget=execution_budget,
			)
			assert metrics["total_executions"] > 0
			assert metrics["success_rate"] >= 0.0
			tree_records = ReActTelemetry.reconstruct_tree_from_log(telemetry.paths.step_sections_log)
			assert len(tree_records) == metrics["total_executions"]
			selection_strategy = seed_parameters.get("generator_selection_strategy")
			run_dir = Path(telemetry.paths.run_dir)
			parse_result = parse_react_run(
				telemetry.paths.run_dir,
				metadata={
					"benchmark": benchmark,
					"requirement": requirement,
					"seed": seed,
					"selection_strategy": selection_strategy,
					"method_id": react_parameters.get("method_id"),
				},
			)

			assert parse_result.observations_csv and parse_result.observations_csv.exists()
			assert parse_result.tree_csv and parse_result.tree_csv.exists()
			assert parse_result.per_step_csv and parse_result.per_step_csv.exists()
			if parse_result.per_step_plot is not None:
				assert parse_result.per_step_plot.exists()
			parsed_dir = run_dir / "parsed"
			assert parsed_dir.exists()
			steps_dir = parsed_dir / "steps"
			assert steps_dir.exists()
			step_txt_files = sorted(steps_dir.glob("step_*.txt"))
			assert len(step_txt_files) == metrics["total_executions"]				

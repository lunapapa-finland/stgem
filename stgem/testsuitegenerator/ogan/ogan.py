import json
import platform
import sys
import uuid
import csv
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.rng import RandomNumberGenerator
from stgem.sut import SystemUnderTest
from stgem.testgenerator.ogan.generator import OGAN
from stgem.testgenerator.random import RandomGenerator, Uniform, LHS
from stgem.testsuitegenerator import TestSuiteGenerator, ExploreExploitOneGoal
from stgem.testsuitegenerator.parameters import get_OGAN_parameters as get_parameters
from stgem.features import PiecewiseConstantSignal, Real
from stgem.testsuitegenerator.parameters import get_LLM_parameters

_LLM_CONSTANTS = get_LLM_parameters(include_constants=True)
STATUS_BUDGET_EXHAUSTED = _LLM_CONSTANTS["STATUS_BUDGET_EXHAUSTED"]
STATUS_FALSIFIED = _LLM_CONSTANTS["STATUS_FALSIFIED"]
STATUS_INTERACTION_FAILURE = _LLM_CONSTANTS["STATUS_INTERACTION_FAILURE"]
STATUS_RUNNING = _LLM_CONSTANTS["STATUS_RUNNING"]


class OGAN_TestSuiteGenerator(ExploreExploitOneGoal):
    """Implements the OGAN test suite generator as described in the paper

    J. Peltomäki, I. Porres: Requirement falsification for cyber-physical
    systems using generative models (2023), arXiv:2310.20493."""

    # The default parameters will be fetched via the function get_parameters.
    default_parameters = {}

    def __init__(self,
                 *,
                 sut: SystemUnderTest | None = None,
                 goal: Monitor | None = None,
                 limit: Limit | None = None,
                 parameters: dict = None):
        if parameters is None:
            has_signal_input = False
            if sut is not None:
                for feature in sut.new_ifv().flatten_to_list():
                    if isinstance(feature, PiecewiseConstantSignal):
                        has_signal_input = True
                        break
            
            network_type = "convolution" if has_signal_input else "dense"
            parameters = get_parameters("default", network_type=network_type)
        TestSuiteGenerator.__init__(self, sut=sut, goal=goal, limit=limit, parameters=parameters)  # pylint: disable=non-parent-init-called

        self.random_exploration = False
        self.random_generator = None
        self.explore_generator = None
        self.ogan_generator = None
        self.ogan_selected = 0

        self.robustness_threshold = 0.0

        # OGAN run artifacts, aligned with the in-loop file layout.
        self.run_uuid = None
        self.run_dir = None
        self.ledger_path = None
        self.projection_path = None
        self._artifact_history = []
        self._artifact_iteration = 1
        self.telemetry = None

    def __str__(self):
        str1 = f"OGAN {self.random_search}, {self.random_search_proportion}"
        str2 = "reset training" if self.reset_each_training else ""
        str3 = f",θ={self.random_exploration_probability}" if self.random_exploration else ""
        return f"{self.__class__.__name__}({str1},{str2}{str3})"

    def setup(self,  # pylint: disable=too-many-positional-arguments,too-many-arguments
              sut: SystemUnderTest | None = None,
              goal: Monitor | None = None,
              limit: Limit | None = None,
              seed: int | None = None,
              rng: RandomNumberGenerator | None = None):
        # The inheritance is a bit complicated. We want to use the step method
        # from ExploreExploitGoal but its __init__ is quite different.
        TestSuiteGenerator.setup(self, sut=sut, goal=goal, limit=limit, seed=seed, rng=rng)

    def initialize(self):
        if self.has_been_initialized: return
        TestSuiteGenerator.initialize(self)

        self._initialize_artifact_context()

        if self.search_space is None:
            raise RuntimeError("Search space not set up when initializing the test suite generator.")

        self.random_search_limit = (1 - self.random_search_proportion)*self.limit.remaining()
        match self.random_search.lower():
            case "uniform":
                random_model = Uniform()
            case "lhs":
                random_model = LHS({"samples": self.lhs_samples})
            case _:
                raise ValueError(f"Unknown random search type '{self.random_search_lower}'.")
        self.random_generator = RandomGenerator(random_model)
        self.random_generator.setup(search_space=self.search_space)

        if "random_exploration_probability" in self.parameters and self.random_exploration_probability > 0.0:
            self.random_exploration = True
            self.explore_generator = RandomGenerator(Uniform())
            self.explore_generator.setup(search_space=self.search_space)
            if "exploration_warm_up" not in self.parameters:
                self.parameters["exploration_warm_up"] = 30

        generator_parameters = self.parameters["generator_parameters"] if "generator_parameters" in self.parameters else None
        model_parameters = self.parameters["model_parameters"] if "model_parameters" in self.parameters else None
        self.ogan_generator = OGAN(parameters=generator_parameters, model_parameters=model_parameters)
        self.ogan_generator.setup(search_space=self.search_space)

        self.perform_generator_training = False
        self.never_trained = True
        self.not_trained_count = 0

    def _initialize_artifact_context(self):
        run_id = self.parameters.get("run_uuid") or self.parameters.get("run_id") or str(uuid.uuid4())
        self.run_uuid = str(run_id)
        self.parameters["run_uuid"] = self.run_uuid
        self.parameters.setdefault("run_id", self.run_uuid)

        base_dir = Path(self.parameters.get("log_base_dir") or "./runs")
        self.run_dir = base_dir / self.run_uuid
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.telemetry = SimpleNamespace(run_id=self.run_uuid)
        self.ledger_path = self.run_dir / "llm_inloop_ledger.jsonl"
        self.projection_path = self.run_dir / "history.csv"

        constraint_schema = self._build_constraint_schema()
        if not self.ledger_path.exists() or self.ledger_path.stat().st_size == 0:
            self._log_ledger(
                {
                    "type": "header",
                    "run_uuid": self.run_uuid,
                    "run_label": self.parameters.get("run_label"),
                    "parameters": self.parameters,
                    "constraint_schema": constraint_schema,
                    "toolchain": {"python": sys.version, "platform": platform.platform()},
                    "paths": {
                        "run_dir": str(self.run_dir),
                        "ledger": str(self.ledger_path),
                        "projection": str(self.projection_path),
                        "lineage_graph": str(self.run_dir / "history.dot"),
                    },
                    "replay_hint": {"model_type": "ogan", "run_uuid": self.run_uuid},
                }
            )

        schema_path = self.run_dir / "llm_request_schema.json"
        gate_path = self.run_dir / "gate_schema.json"
        schema_text = json.dumps(constraint_schema, ensure_ascii=False, indent=2)
        schema_path.write_text(schema_text, encoding="utf-8")
        gate_path.write_text(schema_text, encoding="utf-8")

    def _log_ledger(self, record):
        if self.ledger_path is None:
            return
        payload = self._jsonable({"ts": time.time(), **record})
        with self.ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False))
            handle.write("\n")

    def _jsonable(self, value):
        if isinstance(value, dict):
            return {str(k): self._jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._jsonable(v) for v in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        return value

    def _log_projection_row(self, record):
        if self.projection_path is None:
            return
        header = [
            "k",
            "batch_id",
            "prompt_id",
            "proposal_idx",
            "proposer",
            "lineage_step",
            "rho",
            "est_r",
            "reason",
            "input",
            "metadata",
            "status",
        ]
        new_file = not self.projection_path.exists()
        with self.projection_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if new_file:
                writer.writerow(header)
            writer.writerow(
                [
                    record.get("k"),
                    record.get("batch_id"),
                    record.get("prompt_id"),
                    record.get("proposal_idx"),
                    record.get("proposer"),
                    record.get("lineage_step"),
                    record.get("rho"),
                    record.get("est_r"),
                    record.get("reason"),
                    self._jsonable(record.get("input")),
                    self._jsonable(record.get("metadata")),
                    record.get("status"),
                ]
            )

    def _build_constraint_schema(self):
        schema = {"type": "object", "properties": {}, "required": []}
        if self.sut is None:
            return schema

        for feature in self.sut.new_ifv():
            if isinstance(feature, PiecewiseConstantSignal):
                schema["properties"][feature.name] = {
                    "type": "array",
                    "minItems": int(feature._N_control_points),  # pylint: disable=protected-access
                    "maxItems": int(feature._N_control_points),  # pylint: disable=protected-access
                    "items": {
                        "type": "number",
                        "minimum": float(feature._min_value),  # pylint: disable=protected-access
                        "maximum": float(feature._max_value),  # pylint: disable=protected-access
                    },
                }
                schema["required"].append(feature.name)
            elif isinstance(feature, Real):
                min_value = feature._min_value  # pylint: disable=protected-access
                max_value = feature._max_value  # pylint: disable=protected-access
                prop = {"type": "number"}
                if min_value is not None:
                    prop["minimum"] = float(min_value)
                if max_value is not None:
                    prop["maximum"] = float(max_value)
                schema["properties"][feature.name] = prop
                schema["required"].append(feature.name)

        return schema
    
    def set_generator(self, random_generator=None, generator=None):
        raise NotImplementedError()

    def select_generator(self):
        if self.limit.remaining() > self.random_search_limit:
            generator = self.random_generator
            self.perform_generator_training = False
        else:
            # If an exploration probability is specified, then the explore
            # generator (uniform random search) is used according to this
            # probability instead of the OGAN generator. During the warm-up
            # period only OGAN generator is selected.
            if (self.random_exploration and self.ogan_selected > self.exploration_warm_up and
                    self.search_space.get_rng("numpy").uniform() <= self.random_exploration_probability):
                generator = self.explore_generator
                self.perform_generator_training = False
            else:
                generator = self.ogan_generator
                self.perform_generator_training = self.never_trained or self.not_trained_count >= self.train_delay - 1
                self.never_trained = False
                self.ogan_selected += 1

        return generator

    def train_generator(self, generator):
        if self.perform_generator_training:
            if self.reset_each_training:
                for model in generator.get_models():
                    model.reset()
            training_performance = generator.train_on_search_space(remaining=self.limit.remaining())
            self.not_trained_count = 0

            self.perform_generator_training = False
        else:
            training_performance = {}
            self.not_trained_count += 1

        return training_performance

    def finalize_step(self, data, step_result):
        if self.ledger_path is None:
            return

        row_idx = int(data.iloc[-1]["idx"]) if "idx" in data.columns else len(data)
        rho = float(step_result.get("robustness", float("inf")))
        status = STATUS_FALSIFIED if rho <= self.robustness_threshold else STATUS_RUNNING

        input_payload = {}
        if self.search_space is not None and hasattr(self.search_space, "input_vector"):
            for name in getattr(self.search_space.input_vector, "names", []):
                if name in step_result:
                    input_payload[name] = step_result.get(name)

        record = {
            "k": row_idx,
            "batch_id": None,
            "prompt_id": None,
            "proposal_idx": 0,
            "proposer": step_result.get("generator", "OGAN"),
            "lineage_step": 0,
            "rho": rho,
            "est_r": step_result.get("estimated_robustness"),
            "reason": "OGAN generation",
            "input": input_payload,
            "metadata": {
                "generator": step_result.get("generator"),
            },
            "status": status,
        }
        self._artifact_history.append(record)
        self._log_projection_row(record)
        self._log_ledger(
            {
                "type": "iteration",
                "iteration": self._artifact_iteration,
                "proposer": step_result.get("generator", "OGAN"),
                "accepted": [record],
                "rejected": [],
                "executed": [record],
                "unexecuted_plan": [],
                "reward": 1.0 - rho,
                "weights": {"OGAN": 1.0},
                "batch_size": 1,
                "allow_lineage": [0],
                "gate_outcomes": [],
                "llm_io": [],
                "status": status,
                "budget_remaining": self.limit.remaining() if self.limit else None,
            }
        )
        self._artifact_iteration += 1

    def finalize_run(self, data):
        if self.run_dir is None or self.ledger_path is None:
            return

        final_status = STATUS_RUNNING
        if any(float(item.get("rho", float("inf"))) <= self.robustness_threshold for item in self._artifact_history):
            final_status = STATUS_FALSIFIED
        elif self.limit is not None and self.limit.finished():
            final_status = STATUS_BUDGET_EXHAUSTED

        if self._artifact_history:
            best = min(self._artifact_history, key=lambda item: float(item.get("rho", float("inf"))) )
            best_payload = {
                "k": best.get("k"),
                "rho": best.get("rho"),
                "input": best.get("input"),
                "lineage_step": best.get("lineage_step"),
                "proposer": best.get("proposer"),
            }
        else:
            best_payload = {"k": None, "rho": None, "input": None, "lineage_step": None, "proposer": None}

        evidence = {
            "run_uuid": self.run_uuid,
            "run_label": self.parameters.get("run_label"),
            "status": final_status,
            "total_executed": len(self._artifact_history),
            "best": best_payload,
            "weights": {"OGAN": 1.0},
            "q_l": 1.0,
            "toolchain": {
                "python": sys.version,
                "platform": platform.platform(),
            },
            "paths": {
                "run_dir": str(self.run_dir),
                "ledger": str(self.ledger_path),
                "projection": str(self.projection_path),
                "lineage_graph": str(self.run_dir / "history.dot"),
            },
            "unexecuted_plan": [],
            "rejections": {
                "schema": 0,
                "constraint": 0,
                "inbatch": 0,
                "history": 0,
            },
            "llm_calls": 0,
            "iterations_logged": len(self._artifact_history),
            "total_unexecuted": 0,
            "termination_counts": {
                "interaction_failures": 0,
                "falsified": 1 if final_status == STATUS_FALSIFIED else 0,
                "budget_exhausted": 1 if final_status == STATUS_BUDGET_EXHAUSTED else 0,
            },
        }
        (self.run_dir / "evidence_bundle.json").write_text(
            json.dumps(self._jsonable(evidence), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


OGANAlgorithm = OGAN_TestSuiteGenerator

"""Test suite generator entrypoint for the in-loop LLM stack."""

from __future__ import annotations

from typing import Any, Dict

from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal
from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.search import SearchSpace
from stgem.sut import SystemUnderTest
from stgem.testsuitegenerator import TestSuiteGenerator
from stgem.testsuitegenerator.llm.llm_inloop import LLMInLoop
from stgem.testsuitegenerator.parameters_inloop import (
    STATUS_BUDGET_EXHAUSTED,
    STATUS_FALSIFIED,
    STATUS_INTERACTION_FAILURE,
    STATUS_RUNNING,
    get_LLM_inloop_parameters,
)


def _build_input_features(sut: SystemUnderTest) -> Dict[str, Dict[str, Any]]:
    inputs: Dict[str, Dict[str, Any]] = {}
    for feature in sut.new_ifv():
        if isinstance(feature, PiecewiseConstantSignal):
            inputs[feature.name] = {
                "type": feature.__class__.__name__,
                "min": float(feature._min_value),  # pylint: disable=protected-access
                "max": float(feature._max_value),  # pylint: disable=protected-access
                "control_point": feature._N_control_points,  # pylint: disable=protected-access
                "duration": sum(feature._piece_durations),  # pylint: disable=protected-access
                "piece_durations": list(feature._piece_durations),  # pylint: disable=protected-access
            }
        else:
            # Unsupported feature types are skipped for now.
            continue
    return inputs


def _build_output_features(sut: SystemUnderTest) -> Dict[str, Dict[str, Any]]:
    outputs: Dict[str, Dict[str, Any]] = {}
    try:
        for feature in sut.new_ofv():
            if isinstance(feature, PiecewiseConstantSignal):
                outputs[feature.name] = {
                    "type": feature.__class__.__name__,
                    "min": float(feature._min_value),  # pylint: disable=protected-access
                    "max": float(feature._max_value),  # pylint: disable=protected-access
                    "control_point": feature._N_control_points,  # pylint: disable=protected-access
                    "duration": sum(feature._piece_durations),  # pylint: disable=protected-access
                    "piece_durations": list(feature._piece_durations),  # pylint: disable=protected-access
                }
            elif isinstance(feature, Signal):
                outputs[feature.name] = {
                    "type": feature.__class__.__name__,
                    "min": float(getattr(feature, "_min_value", 0.0)),
                    "max": float(getattr(feature, "_max_value", 0.0)),
                }
            else:
                continue
    except Exception:
        return outputs
    return outputs


class LLM_TestSuiteGeneratorInLoop(TestSuiteGenerator):
    """Thin adapter that evaluates LLMInLoop candidates on a SUT/goal."""

    default_parameters: dict[str, Any] = {}

    def __init__(
        self,
        *,
        sut: SystemUnderTest | None = None,
        goal: Monitor | None = None,
        limit: Limit | None = None,
        parameters: dict | None = None,
    ):
        if parameters is None:
            parameters = get_LLM_inloop_parameters("default")

        super().__init__(sut=sut, goal=goal, limit=limit, parameters=parameters)

        self.llm_loop = LLMInLoop(parameters=self.parameters)
        # Propagate resolved parameters (including run_uuid, client log paths) back to the TSG view
        self.parameters = self.llm_loop.parameters
        self.input_features: Dict[str, Dict[str, Any]] = {}
        self.output_features: Dict[str, Dict[str, Any]] = {}
        self.internal_results: list[dict[str, Any]] = []

    def _exhaust_limit(self):
        def exhaust(lim):
            if hasattr(lim, "limits") and hasattr(lim, "quantities"):
                for k, v in lim.limits.items():
                    lim.quantities[k] = v
            if hasattr(lim, "resources"):
                for child in getattr(lim, "resources", []):
                    exhaust(child)
            if hasattr(lim, "goals"):
                for child in getattr(lim, "goals", []):
                    exhaust(child)

        if self.limit:
            exhaust(self.limit)

    def initialize(self):
        if self.has_been_initialized:
            return
        super().initialize()

        if self.sut is None or self.goal is None:
            raise RuntimeError("sut and goal must be set before initialize().")

        self.input_features = _build_input_features(self.sut)
        self.output_features = _build_output_features(self.sut)
        prompt_params = self.parameters.setdefault("prompt_parameters", {})
        prompt_params.setdefault("goal_text", str(self.goal))
        # Align the already-constructed prompt builder with the resolved goal text.
        try:
            self.llm_loop.generator.prompt_parameters["goal_text"] = prompt_params["goal_text"]
            if getattr(self.llm_loop.generator, "prompt_builder", None):
                self.llm_loop.generator.prompt_builder.parameters["goal_text"] = prompt_params["goal_text"]
        except Exception:  # pylint: disable=broad-except
            pass
        self.llm_loop.setup(input_features=self.input_features, output_features=self.output_features)

    def _candidate_to_ifv(self, candidate: dict) -> FeatureVector:
        fv = self.search_space.new_ifv()
        for name, values in (candidate.get("input") or {}).items():
            try:
                fv.feature(name).set(values)
            except Exception:
                continue
        return fv

    def step(self):
        if not self.has_been_initialized:
            self.initialize()

        budget_remaining = int(self.parameters.get("execution_budget", 1)) - len(self.llm_loop.history)
        if budget_remaining <= 0:
            self.llm_loop.status = STATUS_BUDGET_EXHAUSTED
            raise StopIteration

        accepted, rejected, meta, proposer, _ = self.llm_loop.propose(budget_remaining)
        if not accepted:
            self.llm_loop.status = STATUS_INTERACTION_FAILURE
            self.llm_loop.observe(proposer, meta.get("prompt_id"), [], [], self.llm_loop.status)
            self._exhaust_limit()
            return {
                "proposer": proposer,
                "status": self.llm_loop.status,
                "accepted": [],
                "rejected": rejected,
                "results": [],
                "robustness": float("inf"),
            }

        rewards: list[float] = []
        exec_results: list[dict[str, Any]] = []
        status = STATUS_RUNNING
        execution_budget = int(self.parameters.get("execution_budget", 0))
        for cand in accepted:
            if len(self.llm_loop.history) + len(exec_results) >= execution_budget:
                status = STATUS_BUDGET_EXHAUSTED
                break
            input_fv = self._candidate_to_ifv(cand)
            output_fv, _ = self.sut.execute_test_fv(input_fv)
            if self.limit:
                self.limit.add("executed_tests")
            robustness = self.goal(input_fv | output_fv)
            if isinstance(robustness, (tuple, list)):
                robustness = robustness[0]
            reward = 1.0 - float(robustness)
            rewards.append(reward)
            exec_results.append({"candidate": cand, "robustness": robustness})
            self.search_space.record(input_fv, robustness)
            self.min_robustness = min(self.min_robustness, robustness)
            if robustness <= 0.0:
                status = STATUS_FALSIFIED
                break

        # Pass the full accepted batch so the ledger can record unexecuted suffixes for provenance.
        self.llm_loop.observe(proposer, meta.get("prompt_id"), accepted, rewards, status)
        if status != STATUS_RUNNING or self.llm_loop.status != STATUS_RUNNING:
            self.llm_loop.status = status
            self._exhaust_limit()
        robustness_summary = min((r.get("robustness", float("inf")) for r in exec_results), default=float("inf"))
        step_result = {
            "proposer": proposer,
            "status": status,
            "accepted": accepted,
            "rejected": rejected,
            "results": exec_results,
            "robustness": robustness_summary,
        }
        self.internal_results.append(step_result)
        return step_result
        
        # unreachable

    def finalize_step(self, data, step_result):
        # Expand the dataframe so that each executed test counts as a row, aligning iteration count with executed_tests for shared task reporting.
        executed_count = len(step_result.get("results", []))
        if executed_count <= 1:
            return
        last_idx = data.index.max()
        for i in range(executed_count - 1):
            data.loc[last_idx + 1 + i] = data.loc[last_idx]

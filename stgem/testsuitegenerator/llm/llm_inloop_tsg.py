"""Test suite generator entrypoint for the in-loop LLM stack."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from stgem.features import FeatureVector, PiecewiseConstantSignal, Real, Signal, SignalRepresentation
from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.search import SearchSpace
from stgem.sut import SystemUnderTest
from stgem.testsuitegenerator import TestSuiteGenerator
from stgem.testsuitegenerator.llm.llm_inloop import LLMInLoop
from stgem.testsuitegenerator.parameters import get_LLM_parameters

_LLM_CONSTANTS = get_LLM_parameters(include_constants=True)
STATUS_BUDGET_EXHAUSTED = _LLM_CONSTANTS["STATUS_BUDGET_EXHAUSTED"]
STATUS_FALSIFIED = _LLM_CONSTANTS["STATUS_FALSIFIED"]
STATUS_INTERACTION_FAILURE = _LLM_CONSTANTS["STATUS_INTERACTION_FAILURE"]
STATUS_RUNNING = _LLM_CONSTANTS["STATUS_RUNNING"]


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
        elif isinstance(feature, Real):
            min_value = feature._min_value  # pylint: disable=protected-access
            max_value = feature._max_value  # pylint: disable=protected-access
            inputs[feature.name] = {
                "type": feature.__class__.__name__,
                "min": float(min_value) if min_value is not None else None,
                "max": float(max_value) if max_value is not None else None,
                "control_point": 1,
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


def _build_interface_aliasing(
    input_features: Dict[str, Dict[str, Any]],
    output_features: Dict[str, Dict[str, Any]],
    *,
    enabled: bool,
) -> tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], dict[str, Any] | None]:
    if not enabled:
        return dict(input_features), dict(output_features), None

    input_original_to_alias = {
        name: f"IN_{idx}"
        for idx, name in enumerate(input_features.keys(), start=1)
    }
    output_original_to_alias = {
        name: f"OUT_{idx}"
        for idx, name in enumerate(output_features.keys(), start=1)
    }

    llm_input_features = {
        alias: dict(input_features[orig])
        for orig, alias in input_original_to_alias.items()
    }
    llm_output_features = {
        alias: dict(output_features[orig])
        for orig, alias in output_original_to_alias.items()
    }

    alias_bundle = {
        "enabled": True,
        "inputs": {
            "original_to_alias": input_original_to_alias,
            "alias_to_original": {v: k for k, v in input_original_to_alias.items()},
        },
        "outputs": {
            "original_to_alias": output_original_to_alias,
            "alias_to_original": {v: k for k, v in output_original_to_alias.items()},
        },
    }
    return llm_input_features, llm_output_features, alias_bundle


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
            parameters = get_LLM_parameters()

        super().__init__(sut=sut, goal=goal, limit=limit, parameters=parameters)

        self.llm_loop = LLMInLoop(parameters=self.parameters)
        # Propagate resolved parameters (including run_uuid, client log paths) back to the TSG view
        self.parameters = self.llm_loop.parameters
        self.input_features: Dict[str, Dict[str, Any]] = {}
        self.output_features: Dict[str, Dict[str, Any]] = {}
        self.internal_results: list[dict[str, Any]] = []
        self.trace_and_raw_robustness_records: list[dict[str, Any]] = []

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
        alias_cfg = self.parameters.get("interface_aliasing", {}) or {}
        llm_input_features, llm_output_features, alias_bundle = _build_interface_aliasing(
            self.input_features,
            self.output_features,
            enabled=bool(alias_cfg.get("enabled", False)),
        )
        prompt_params = self.parameters.setdefault("prompt_parameters", {})
        prompt_params.setdefault("goal_text", str(self.goal))
        # Align the already-constructed prompt builder with the resolved goal text.
        try:
            self.llm_loop.generator.prompt_parameters["goal_text"] = prompt_params["goal_text"]
            if getattr(self.llm_loop.generator, "prompt_builder", None):
                self.llm_loop.generator.prompt_builder.parameters["goal_text"] = prompt_params["goal_text"]
        except Exception:  # pylint: disable=broad-except
            pass
        self.llm_loop.setup(
            input_features=self.input_features,
            output_features=self.output_features,
            llm_input_features=llm_input_features,
            llm_output_features=llm_output_features,
            interface_alias_map=alias_bundle,
        )

    def _candidate_to_ifv(self, candidate: dict) -> FeatureVector:
        fv = self.search_space.new_ifv()
        for name, values in (candidate.get("input") or {}).items():
            try:
                feature = fv.feature(name)
                coerced = values
                if isinstance(values, list):
                    if len(values) == 1 and not isinstance(feature, PiecewiseConstantSignal):
                        coerced = values[0]
                    else:
                        coerced = list(values)
                elif isinstance(values, (tuple, set)):
                    coerced = list(values)
                feature.set(coerced)
            except Exception:
                continue
        return fv

    def record_trace_and_raw_robustness(self, input_fv, output_fv, robustness):
        def _to_list(arr):
            try:
                return np.asarray(arr).tolist()
            except Exception:
                return [arr]

        def _coerce(obj):
            if isinstance(obj, (str, int, float, bool)) or obj is None:
                return obj
            if isinstance(obj, (list, tuple)):
                return [_coerce(o) for o in obj]
            if isinstance(obj, dict):
                return {str(k): _coerce(v) for k, v in obj.items()}
            return str(obj)

        def _serialize_fv(fv: FeatureVector | None):
            if fv is None:
                return {}
            payload: dict[str, Any] = {}
            ranges = getattr(fv, "ranges", {}) or {}
            for name in getattr(fv, "names", []):
                try:
                    feature = fv.feature(name)
                    value = fv[name]
                    if isinstance(feature, Signal):
                        timestamps = value[0, :] if hasattr(value, "__getitem__") else value[0]
                        values = value[1, :] if hasattr(value, "__getitem__") else value[1]
                    elif isinstance(feature, SignalRepresentation):
                        timestamps, values = feature.synthesize_signal()
                    elif np.isscalar(value):
                        timestamps = [0]
                        values = [value]
                    else:
                        continue
                    payload[name] = {
                        "type": feature.__class__.__name__,
                        "timestamps": _to_list(timestamps),
                        "values": _to_list(values),
                        "range": ranges.get(name),
                    }
                except Exception:
                    continue
            return payload

        try:
            scalar = robustness

            if isinstance(robustness, (tuple, list)):
                ValueError("Expected scalar robustness for recording, got tuple/list.")
            record = {
                "k": len(self.trace_and_raw_robustness_records) + 1,
                "input": _serialize_fv(input_fv),
                "output": _serialize_fv(output_fv),
                "robustness_raw": scalar,
            }

            # try:
            #     record["robustness_scalar"] = float(scalar)
            # except Exception:
            #     record["robustness_scalar"] = _coerce(scalar)

            # if hint is not None:
            #     record["robustness_hint"] = _coerce(hint)

            self.trace_and_raw_robustness_records.append(record)

            run_dir = getattr(self.llm_loop, "run_dir", None)
            if run_dir:
                out_path = Path(run_dir) / "trace_and_raw_robustness.jsonl"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.touch(exist_ok=True)
                with out_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
        except Exception:
            # Keep recording non-fatal.
            return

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
        stop_on_falsification = bool(self.parameters.get("stop_on_falsification", True))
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
            if self.parameters.get('record_traces', False):
                # Need a way to record the input, output and raw robustness
                self.record_trace_and_raw_robustness(input_fv, output_fv, robustness)

            if isinstance(robustness, (tuple, list)):
                robustness = robustness[0]
            reward = 1.0 - float(robustness)
            rewards.append(reward)
            exec_results.append({"candidate": cand, "robustness": robustness})
            self.search_space.record(input_fv, robustness)
            self.min_robustness = min(self.min_robustness, robustness)
            if robustness <= 0.0:
                if stop_on_falsification:
                    status = STATUS_FALSIFIED
                    break

        # Pass the full accepted batch so the ledger can record unexecuted suffixes for provenance.
        self.llm_loop.observe(proposer, meta.get("prompt_id"), accepted, rewards, status)
        hard_stop = status in {STATUS_BUDGET_EXHAUSTED, STATUS_INTERACTION_FAILURE}
        if stop_on_falsification and status == STATUS_FALSIFIED:
            hard_stop = True
        if hard_stop or self.llm_loop.status != STATUS_RUNNING:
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
        # Expand the dataframe so each executed test is a distinct row with its own robustness/status.
        exec_results = step_result.get("results", []) or []
        if not exec_results:
            return

        # Ensure the row we just appended reflects the first executed result.
        base_idx = data.index.max()
        base_row_id = data.loc[base_idx, "idx"] if "idx" in data.columns else base_idx
        first = exec_results[0]
        data.loc[base_idx, "robustness"] = first.get("robustness")
        data.loc[base_idx, "result_status"] = (
            STATUS_FALSIFIED if float(first.get("robustness", float("inf"))) <= 0.0 else step_result.get("status")
        )

        # Duplicate the row structure for the remaining results, adjusting idx/robustness per result.
        for offset, res in enumerate(exec_results[1:], start=1):
            target_idx = base_idx + offset
            data.loc[target_idx] = data.loc[base_idx]
            if "idx" in data.columns:
                data.loc[target_idx, "idx"] = base_row_id + offset
            data.loc[target_idx, "robustness"] = res.get("robustness")
            data.loc[target_idx, "result_status"] = (
                STATUS_FALSIFIED if float(res.get("robustness", float("inf"))) <= 0.0 else step_result.get("status")
            )

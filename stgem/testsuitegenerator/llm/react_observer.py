"""Observer tier for the ReAct refactor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, MutableMapping, Sequence, TYPE_CHECKING

from .logging_react import ReActTelemetry
from .react_loop_components import ActionResult, ObservationFrame, ObserverTier, ReasoningDecision

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .tsg_react import LLM_TestSuiteGenerator_React


@dataclass
class DefaultObserverTier(ObserverTier):
    """Observer responsible for telemetry logging and dataframe assembly."""

    driver: "LLM_TestSuiteGenerator_React"

    def record(
        self,
        *,
        step_index: int,
        decision: ReasoningDecision,
        action_result: ActionResult,
        loop_context: Mapping[str, Any] | None,
    ) -> ObservationFrame:
        reasoner_snapshot = self._build_reasoner_snapshot(
            step_index=step_index,
            evaluations=action_result.evaluations,
        )
        aggregates = {
            "reasoner_snapshot": reasoner_snapshot,
            "controller_reward": action_result.reward,
        }
        observation_frame = ObservationFrame(
            step_index=step_index,
            records=list(action_result.evaluations),
            aggregates=aggregates,
        )
        telemetry = self.driver.telemetry
        if telemetry:
            self._log_step_sections(
                telemetry,
                step_index=step_index,
                decision=decision,
                action_result=action_result,
                observation_frame=observation_frame,
                loop_context=loop_context or {},
            )
            telemetry.write_step_summary(
                step_index=step_index,
                executions=action_result.tree_size,
                best_robustness=action_result.best_robustness,
                reward=action_result.reward,
                budget=self.driver.execution_budget,
            )
        return observation_frame

    def _log_step_sections(
        self,
        telemetry: ReActTelemetry,
        *,
        step_index: int,
        decision: ReasoningDecision,
        action_result: ActionResult,
        observation_frame: ObservationFrame,
        loop_context: Mapping[str, Any],
    ) -> None:
        raw_source: Sequence[Mapping[str, Any]] = action_result.extra.get("raw_observations", []) if action_result.extra else []
        raw_observations = [dict(payload) for payload in raw_source]
        reasoning_outputs = self._serialize_reasoning_outputs(decision)
        method_id = self.driver.react_parameters.get("method_id") or self.driver.react_parameters.get("reasoner", {}).get("type")
        tree_nodes = [dict(node) for node in action_result.tree_records]
        stl_hints = [dict(record) for record in action_result.stl_hints]
        acting_outputs = {
            "evaluations": raw_observations,
            "tree_nodes": tree_nodes,
            "stl_hints": stl_hints,
        }
        exp3_snapshot = action_result.extra.get("selector_snapshot") if action_result.extra else None
        record = {
            "step_index": step_index,
            "method_id": method_id,
            "reasoning": {
                "inputs": loop_context,
                "outputs": reasoning_outputs,
            },
            "acting": {
                "inputs": reasoning_outputs,
                "operations": {
                    "candidates": list(action_result.candidate_snapshots),
                },
                "outputs": acting_outputs,
            },
            "observing": {
                "inputs": {
                    "evaluations": raw_observations,
                },
                "outputs": {
                    "reward": action_result.reward,
                    "best_robustness": action_result.best_robustness,
                    "tree_size": action_result.tree_size,
                    "observation_records": observation_frame.records,
                    "aggregates": dict(observation_frame.aggregates),
                },
            },
        }
        if exp3_snapshot is not None or action_result.reward is not None:
            record["exp3"] = {
                "arm_label": decision.arm_label,
                "reward": action_result.reward,
                "selector": self.driver._json_safe(exp3_snapshot) if exp3_snapshot is not None else None,
            }
        telemetry.log_step_sections(self.driver._json_safe(record))

    def _serialize_reasoning_outputs(self, decision: ReasoningDecision) -> Mapping[str, Any]:
        return {
            "generator_type": decision.generator_type,
            "arm_label": decision.arm_label,
            "explore": decision.explore,
            "rationale": decision.rationale,
            "tool_plan": [
                {
                    "name": invocation.name,
                    "parameters": dict(invocation.parameters),
                }
                for invocation in decision.tool_plan
            ],
        }

    def _build_reasoner_snapshot(
        self,
        *,
        step_index: int,
        evaluations: Sequence[Mapping[str, Any]],
    ) -> MutableMapping[str, Any]:
        records = list(evaluations)
        return {
            "step_index": step_index,
            "record_count": len(records),
            "best_node_based_on_robustness": self._select_best_by_robustness(records),
            "best_node_based_on_stl_hint": self._select_best_by_hint(records),
        }

    def _select_best_by_robustness(
        self,
        records: Sequence[Mapping[str, Any]],
    ) -> MutableMapping[str, Any] | None:
        best_record: Mapping[str, Any] | None = None
        best_value: float | None = None
        for record in records:
            robustness = self._coerce_float(record.get("robustness"))
            if robustness is None:
                continue
            if best_value is None or robustness < best_value:
                best_value = robustness
                best_record = record
        return self._summarize_record(best_record, extra_fields={"robustness": best_value}) if best_record else None

    def _select_best_by_hint(
        self,
        records: Sequence[Mapping[str, Any]],
    ) -> MutableMapping[str, Any] | None:
        best_record: Mapping[str, Any] | None = None
        best_score: float | None = None
        for record in records:
            hint_summary = record.get("stl_hint_summary")
            coverage = self._hint_coverage(hint_summary)
            if coverage is None:
                continue
            if best_score is None or coverage > best_score:
                best_score = coverage
                best_record = record
        return self._summarize_record(
            best_record,
            extra_fields={"near_critical_fraction_of_horizon": best_score},
        ) if best_record else None

    def _summarize_record(
        self,
        record: Mapping[str, Any] | None,
        *,
        extra_fields: Mapping[str, Any] | None = None,
    ) -> MutableMapping[str, Any] | None:
        if record is None:
            return None
        summary: MutableMapping[str, Any] = {
            "node_id": record.get("node_id"),
            "parent_id": record.get("parent_id"),
            "arm_label": record.get("arm_label"),
            "source": record.get("source"),
        }
        if "robustness" in record:
            summary["robustness"] = record.get("robustness")
        hint_summary = record.get("stl_hint_summary")
        if hint_summary is not None:
            summary["stl_hint_summary"] = hint_summary
        if extra_fields:
            for key, value in extra_fields.items():
                if value is not None:
                    summary[key] = value
        return summary

    def _hint_coverage(self, hint_summary: Any) -> float | None:
        if not isinstance(hint_summary, Mapping):
            return None
        coverage = self._coerce_float(hint_summary.get("near_critical_fraction_of_horizon"))
        if coverage is not None:
            return coverage
        start = self._coerce_float(hint_summary.get("near_critical_start_time"))
        end = self._coerce_float(hint_summary.get("near_critical_end_time"))
        horizon = self._coerce_float(hint_summary.get("horizon"))
        if None in (start, end, horizon) or horizon is None or horizon <= 0:
            return None
        span = end - start if end is not None and start is not None else None
        if span is None or span <= 0:
            return None
        return max(0.0, min(1.0, span / horizon))

    @staticmethod
    def _coerce_float(value: Any) -> float | None:
        if isinstance(value, (int, float)):
            return float(value)
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

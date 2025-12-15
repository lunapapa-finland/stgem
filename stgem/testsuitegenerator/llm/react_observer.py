"""Observer tier for the ReAct refactor."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, MutableMapping, Sequence, TYPE_CHECKING

from .logging_react import ReActTelemetry
from .react_loop_components import ActionResult, ObservationFrame, ObserverTier, ReasoningDecision
from .react_types import format_react_step_label, parse_react_step_id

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
        if self.driver.run_stats is not None:
            self.driver.run_stats.note_observer_call()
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
        llm_section: Dict[str, Any] | None = None
        llm_tool = getattr(self.driver, "llm_tool", None)
        if llm_tool is not None:
            events = []
            if hasattr(llm_tool, "drain_client_events"):
                try:
                    events = llm_tool.drain_client_events()
                except Exception:  # pragma: no cover - telemetry is best-effort
                    events = []
            totals = {}
            if hasattr(llm_tool, "client_usage_totals"):
                try:
                    totals = llm_tool.client_usage_totals()
                except Exception:  # pragma: no cover
                    totals = {}
            if events or totals:
                llm_section = {"events": events}
                if totals:
                    llm_section["totals"] = totals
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
        if llm_section is not None:
            record["llm"] = llm_section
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
        records = self._gather_history_records(evaluations)
        controller_variant = None
        if hasattr(self.driver, "controller_variant"):
            controller_variant = self.driver.controller_variant()
        controller_best = (
            self._select_best_step_by_controller(records)
            if controller_variant
            else None
        )
        snapshot = {
            "step_index": step_index,
            "record_count": len(records),
            "best_step_based_on_robustness": self._select_best_step_by_robustness(records),
            "best_step_based_on_surrogate_score": self._select_best_step_by_surrogate(records),
        }
        surrogate_entry = snapshot.get("best_step_based_on_surrogate_score")
        if isinstance(surrogate_entry, Mapping):
            surrogate_value = self._surrogate_value(surrogate_entry.get("stl_hint_summary"))
            if surrogate_value is None:
                surrogate_value = self._coerce_float(surrogate_entry.get("surrogate_score"))
            if surrogate_value is not None:
                snapshot["best_surrogate_score"] = surrogate_value
        if controller_best:
            snapshot["best_step_based_on_controller_score"] = controller_best
        if controller_variant:
            snapshot["controller_variant"] = controller_variant
        history_summary = self._history_summary(records)
        if history_summary:
            snapshot["history_summary"] = history_summary
        setattr(self.driver, "history_summary", snapshot.get("history_summary"))
        return snapshot

    def _gather_history_records(
        self,
        recent_records: Sequence[Mapping[str, Any]],
    ) -> list[Mapping[str, Any]]:
        tree = getattr(self.driver, "tree", None)
        if tree is None or not hasattr(tree, "values"):
            return self._deduplicate_records(recent_records)
        history: Dict[int | None, MutableMapping[str, Any]] = {}
        for node in tree.values():
            entry = self._record_from_tree_node(node)
            if entry is None:
                continue
            step_key = self._step_key(entry.get("step_id"))
            if step_key in history:
                continue
            history[step_key] = entry
        if history:
            ordered_keys = sorted(history, key=lambda key: key if key is not None else -1)
            return [history[key] for key in ordered_keys]
        return self._deduplicate_records(recent_records)

    @staticmethod
    def _coerce_int(value: Any) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    def _record_from_tree_node(self, node: Any) -> MutableMapping[str, Any] | None:  # noqa: ANN401 - dynamic payload
        payload = getattr(node, "payload", None)
        if not isinstance(payload, Mapping):
            return None
        step_id = getattr(node, "step_id", payload.get("step_id"))
        parent_step_id = getattr(node, "parent_step_id", payload.get("parent_step_id"))
        summary: MutableMapping[str, Any] = {
            "step_id": step_id,
            "parent_step_id": parent_step_id,
            "arm_label": payload.get("arm_label"),
            "source": payload.get("source"),
            "robustness": payload.get("robustness"),
            "stl_hint_summary": payload.get("stl_hint_summary"),
        }
        result = payload.get("result")
        if isinstance(result, Mapping):
            summary.setdefault("arm_label", result.get("arm_label"))
            summary.setdefault("source", result.get("source"))
            summary.setdefault("step_id", result.get("step_id"))
            summary.setdefault("parent_step_id", result.get("parent_step_id"))
            if summary.get("robustness") is None:
                summary["robustness"] = result.get("robustness")
            if summary.get("stl_hint_summary") is None:
                summary["stl_hint_summary"] = result.get("stl_hint_summary") or self._derive_hint_summary(result.get("stl_hint"))
        return summary

    def _deduplicate_records(
        self,
        records: Sequence[Mapping[str, Any]],
    ) -> list[Mapping[str, Any]]:
        unique: Dict[int | None, MutableMapping[str, Any]] = {}
        ordered_keys: list[int | None] = []
        for record in records:
            if not isinstance(record, Mapping):
                continue
            key = self._step_key(record.get("step_id"))
            if key in unique:
                continue
            unique[key] = dict(record)
            ordered_keys.append(key)
        if not unique:
            return [dict(record) for record in records if isinstance(record, Mapping)]
        return [unique[key] for key in ordered_keys]

    def _step_key(self, value: Any) -> int | None:
        if value in (None, ""):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _derive_hint_summary(self, hint_payload: Any) -> Mapping[str, Any] | None:
        if not isinstance(hint_payload, Mapping):
            return None
        exposing = hint_payload.get("llm_exposing") or {}
        debug = hint_payload.get("llm_non_exposing") or {}
        summary = {
            "robustness": exposing.get("robustness"),
            "surrogate_score": exposing.get("surrogate_score"),
            "min_robustness_score": exposing.get("min_robustness_score"),
            "peak_time_score": exposing.get("peak_time_score"),
            "horizon": debug.get("horizon"),
            "trace_duration": debug.get("trace_duration"),
            "num_robustness_samples": debug.get("num_robustness_samples"),
            "min_robustness_raw": debug.get("min_robustness_raw"),
            "peak_time_raw": debug.get("peak_time_raw"),
        }
        compact = {key: value for key, value in summary.items() if value is not None}
        return compact or None

    def _select_best_step_by_robustness(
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

    def _select_best_step_by_surrogate(
        self,
        records: Sequence[Mapping[str, Any]],
    ) -> MutableMapping[str, Any] | None:
        best_record: Mapping[str, Any] | None = None
        best_score: float | None = None
        for record in records:
            score = self._surrogate_value(record.get("stl_hint_summary"))
            if score is None:
                continue
            if best_score is None or score < best_score:
                best_score = score
                best_record = record
        return self._summarize_record(
            best_record,
            extra_fields={"surrogate_score": best_score},
        ) if best_record else None

    def _select_best_step_by_controller(
        self,
        records: Sequence[Mapping[str, Any]],
    ) -> MutableMapping[str, Any] | None:
        score_fn = getattr(self.driver, "controller_step_score", None)
        if not callable(score_fn):
            return None
        best_record: Mapping[str, Any] | None = None
        best_score: float | None = None
        for record in records:
            robustness = self._coerce_float(record.get("robustness"))
            surrogate = self._surrogate_value(record.get("stl_hint_summary"))
            score = score_fn(robustness, surrogate)
            if score is None:
                continue
            if best_score is None or score > best_score:
                best_score = score
                best_record = record
        if best_record is None or best_score is None:
            return None
        return self._summarize_record(
            best_record,
            extra_fields={"controller_score": best_score},
        )

    def _summarize_record(
        self,
        record: Mapping[str, Any] | None,
        *,
        extra_fields: Mapping[str, Any] | None = None,
    ) -> MutableMapping[str, Any] | None:
        if record is None:
            return None
        summary: MutableMapping[str, Any] = {
            "step_id": record.get("step_id"),
            "parent_step_id": record.get("parent_step_id"),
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

    def _surrogate_value(self, hint_summary: Any) -> float | None:
        if not isinstance(hint_summary, Mapping):
            return None
        value = hint_summary.get("surrogate_score")
        try:
            score = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(score):
            return None
        return max(0.0, score)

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

    def _history_summary(self, records: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
        best_robust_record: Mapping[str, Any] | None = None
        best_robust_value: float | None = None
        best_surrogate_record: Mapping[str, Any] | None = None
        best_surrogate_value: float | None = None
        for record in records:
            robustness = self._coerce_float(record.get("robustness"))
            if robustness is not None and (best_robust_value is None or robustness < best_robust_value):
                best_robust_value = robustness
                best_robust_record = record
            surrogate = self._surrogate_value(record.get("stl_hint_summary"))
            if surrogate is not None and (best_surrogate_value is None or surrogate < best_surrogate_value):
                best_surrogate_value = surrogate
                best_surrogate_record = record
        summary: Dict[str, Any] = {}
        if best_robust_record is not None:
            summary["lowest_robustness_step"] = self._compose_summary_entry(
                best_robust_record,
                label="lowest_robustness",
                title="Lowest robustness so far",
                reason="global minimum robustness observed",
                robustness=best_robust_value,
            )
        if best_surrogate_record is not None:
            summary["best_surrogate_score_step"] = self._compose_summary_entry(
                best_surrogate_record,
                label="best_surrogate_score",
                title="Lowest surrogate score so far",
                reason="minimum surrogate score observed",
                surrogate=best_surrogate_value,
                robustness=self._coerce_float(best_surrogate_record.get("robustness")),
            )
        return summary or None

    def _compose_summary_entry(
        self,
        record: Mapping[str, Any],
        *,
        label: str,
        title: str,
        reason: str,
        robustness: float | None = None,
        surrogate: float | None = None,
    ) -> Dict[str, Any]:
        hint_summary = record.get("stl_hint_summary") if isinstance(record.get("stl_hint_summary"), Mapping) else None
        step_id = parse_react_step_id(record.get("step_id"))
        parent_step_id = record.get("parent_step_id")
        entry: Dict[str, Any] = {
            "label": label,
            "title": title,
            "reason": reason,
            "step_id": step_id,
            "display_step": format_react_step_label(step_id),
            "parent_step_id": parent_step_id,
            "arm_label": record.get("arm_label"),
            "source": record.get("source"),
        }
        if robustness is not None:
            entry["robustness"] = robustness
        if surrogate is not None:
            entry["surrogate_score"] = surrogate
        if isinstance(hint_summary, Mapping):
            for key in ("horizon", "trace_duration", "num_robustness_samples", "min_robustness_raw", "peak_time_raw"):
                if hint_summary.get(key) is not None:
                    entry[key] = hint_summary.get(key)
            if surrogate is None and hint_summary.get("surrogate_score") is not None:
                entry["surrogate_score"] = hint_summary.get("surrogate_score")
        return entry

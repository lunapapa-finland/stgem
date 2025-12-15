"""Tiered Reasoner implementations for the ReAct refactor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

from stgem.testgenerator.llm.llmg_react import LLMG_React
from ..parameters_react import _default_dynamic_reward_config

from .exp3_react import Exp3SelectorReact
from .react_loop_components import ObservationFrame, ReasonerTier, ReasoningDecision, ToolInvocation

from .react_types import ReActSearchTree, format_react_step_label, parse_react_step_id
from .reasoners_react import ReasonerContextBuilder
from .reasoner_gate import ReasonerDecisionError
SUT_INVOCATION = ToolInvocation(name="SUT")
MONITOR_INVOCATION = ToolInvocation(name="MONITOR")


def _annotate_with_lineage(
    tree: ReActSearchTree,
    payload: Mapping[str, Any],
) -> Dict[str, Any]:
    enriched = {key: value for key, value in payload.items()}
    step_id = parse_react_step_id(enriched.get("step_id"))
    enriched["step_id"] = step_id
    enriched.update(_lineage_metadata(tree, step_id))
    return enriched


def _lineage_metadata(tree: ReActSearchTree, step_token: Any) -> Dict[str, Any]:
    step_id = parse_react_step_id(step_token)
    if step_id in (None, 0):
        return {
            "lineage_chain_length": 0,
            "lineage_depth": 0,
            "lineage_chain": "<root>",
            "lineage_path": [],
        }
    path: List[int] = []
    visited: Set[int] = set()
    current = step_id
    while current is not None and current not in visited:
        visited.add(current)
        path.append(current)
        try:
            node = tree.get_by_step(current)
        except (KeyError, ValueError):
            break
        current = node.parent_step_id
    ordered = list(reversed(path))
    lineage_chain_length = len(ordered)
    lineage_depth = max(lineage_chain_length - 1, 0)
    display_tokens = [format_react_step_label(step) for step in ordered]
    lineage_chain = " -> ".join(display_tokens) if display_tokens else format_react_step_label(step_id)
    return {
        "lineage_chain_length": lineage_chain_length,
        "lineage_depth": lineage_depth,
        "lineage_chain": lineage_chain or str(step_id),
        "lineage_path": [str(step) for step in ordered] or [str(step_id)],
    }


def _build_generator_parameters(parent_nodes: Sequence[Mapping[str, Any]] | None) -> Dict[str, Any]:
    if not parent_nodes:
        return {}
    normalized: List[Dict[str, Any]] = []
    for entry in parent_nodes:
        if isinstance(entry, Mapping):
            normalized.append({key: value for key, value in entry.items()})
    if not normalized:
        return {}
    return {"step_id": normalized}


def _compose_plan(
    generator_name: str,
    parent_nodes: Sequence[Mapping[str, Any]] | None = None,
) -> Tuple[ToolInvocation, ToolInvocation, ToolInvocation]:
    parameters = _build_generator_parameters(parent_nodes)
    generator_invocation = ToolInvocation(name=generator_name, parameters=parameters)
    return (generator_invocation, SUT_INVOCATION, MONITOR_INVOCATION)


@dataclass
class RandReasonerTier(ReasonerTier):
    """Always explore via the uniform arm."""

    rationale: str = "RAND baseline explores"

    def decide(
        self,
        *,
        tree: ReActSearchTree,
        observation: ObservationFrame | None,
        feedback: Mapping[str, Any] | None = None,
    ) -> ReasoningDecision:  # noqa: ARG002
        tool_plan = _compose_plan("UNIFORM", None)
        return ReasoningDecision(
            explore=True,
            generator_type="UNIFORM",
            rationale=self.rationale,
            tool_plan=tool_plan,
        )

    def update(self, *, observation: ObservationFrame, decision: ReasoningDecision) -> None:  # noqa: ARG002
        return


@dataclass
class LLMReasonerTier(ReasonerTier):
    """Reasoner backed by an LLM call focused solely on the reasoning step."""

    llm_tool: LLMG_React
    context_builder: ReasonerContextBuilder
    def decide(
        self,
        *,
        tree: ReActSearchTree,
        observation: ObservationFrame | None,
        feedback: Mapping[str, Any] | None = None,
    ) -> ReasoningDecision:  # noqa: ARG002
        reasoning = self._invoke_llm(tree, observation, feedback)
        if not reasoning:
            raise ReasonerDecisionError("LLM reasoner returned an empty payload")
        explore = bool(reasoning.get("explore", True))
        rationale = self._coerce_rationale(reasoning.get("rationale"), explore)
        generator_type = "UNIFORM" if explore else "LLM"
        parent_nodes = None if explore else self._parent_nodes_from_reasoning(tree, reasoning)
        plan = _compose_plan(generator_type, parent_nodes)
        return ReasoningDecision(
            explore=explore,
            generator_type=generator_type,
            rationale=rationale,
            tool_plan=plan,
        )

    def update(self, *, observation: ObservationFrame, decision: ReasoningDecision) -> None:  # noqa: ARG002
        return

    def _invoke_llm(
        self,
        tree: ReActSearchTree,
        observation: ObservationFrame | None,
        feedback: Mapping[str, Any] | None,
    ) -> Mapping[str, Any]:
        context = self._compose_context(tree, observation)
        self._apply_feedback(context, feedback)
        return self._call_reason_llm(context)

    def _compose_context(
        self,
        tree: ReActSearchTree,
        observation: ObservationFrame | None,
    ) -> Mapping[str, Any]:
        context = self.context_builder.build(tree)
        if observation is not None:
            context["recent_observations"] = list(observation.records)
            context["observation_aggregates"] = dict(observation.aggregates)
        return context

    def _call_reason_llm(self, context: Mapping[str, Any]) -> Mapping[str, Any]:
        reasoning = self.llm_tool.reason(dict(context))
        if not isinstance(reasoning, Mapping):
            return {}
        return reasoning

    def _apply_feedback(self, context: Dict[str, Any], feedback: Mapping[str, Any] | None) -> None:
        if not feedback:
            return
        errors = feedback.get("validation_errors")
        if isinstance(errors, Sequence) and errors:
            context["validation_feedback"] = list(errors)
        message = feedback.get("last_error")
        if isinstance(message, str) and message.strip():
            context["fallback_prompt"] = self._format_feedback_prompt("reasoning", message)

    def _parent_nodes_from_reasoning(
        self,
        tree: ReActSearchTree,
        payload: Mapping[str, Any],
    ) -> List[Mapping[str, Any]]:
        raw_step = payload.get("step_id")
        step_id = parse_react_step_id(raw_step)
        if step_id is None:
            return []
        try:
            tree.get_by_step(step_id)
        except (KeyError, ValueError):
            raise ReasonerDecisionError(
                f"Reasoner referenced ReAct Loop Step '{raw_step}' which does not exist."
            )
        reason = payload.get("step_id_reason") or payload.get("rationale") or "LLM-selected parent step"
        base = {
            "step_id": step_id,
            "label": "llm_selected_step",
            "reason": str(reason),
        }
        return [_annotate_with_lineage(tree, base)]

    @staticmethod
    def _coerce_rationale(value: Any, explore: bool) -> str:
        if isinstance(value, str) and value.strip():
            return value
        return "LLM reasoner defaulted to explore" if explore else "LLM reasoner defaulted to exploit"

    @staticmethod
    def _format_feedback_prompt(stage: str, message: str) -> str:
        return (
            f"\nAlert: the previous {stage} response was invalid because {message}. "
            "Review the schema and return corrected JSON."
        )


@dataclass
class CtrlReasonerTier(ReasonerTier):
    """Controller-driven reasoner using EXP3 arm selection."""

    selector: Exp3SelectorReact
    context_builder: ReasonerContextBuilder
    controller_variant: str | None = None

    def decide(
        self,
        *,
        tree: ReActSearchTree,
        observation: ObservationFrame | None,
        feedback: Mapping[str, Any] | None = None,
    ) -> ReasoningDecision:
        arm_label = self.selector.select_arm()
        explore = arm_label == "UNIFORM"
        rationale = "EXP3 chose explore"
        snapshot = self._extract_snapshot(observation)
        if not explore:
            parent_nodes = self._parent_nodes_from_snapshot(tree, snapshot)
            rationale = self._exploitation_rationale(parent_nodes)
            if tree.size() == 0 or not parent_nodes:
                explore = True
                arm_label = "UNIFORM"
                rationale = "EXP3 fell back to explore because no parent nodes were available"
                parent_nodes = None
        else:
            parent_nodes = None
        generator_type = "UNIFORM" if explore else "LLM"
        plan = _compose_plan(generator_type, parent_nodes)
        return ReasoningDecision(
            explore=explore,
            generator_type=generator_type,
            rationale=rationale,
            tool_plan=plan,
        )

    def update(self, *, observation: ObservationFrame, decision: ReasoningDecision) -> None:  # noqa: ARG002
        raw_reward = observation.aggregates.get("controller_reward")
        if raw_reward is None:
            raw_reward = observation.aggregates.get("reward", 0.0)
        reward = float(raw_reward or 0.0)
        arm_label = decision.arm_label or ("UNIFORM" if decision.explore else "LLM")
        self.selector.update(arm_label, reward)

    @staticmethod
    def _extract_snapshot(observation: ObservationFrame | None) -> Mapping[str, Any] | None:
        if observation is None:
            return None
        aggregates = getattr(observation, "aggregates", None)
        if not isinstance(aggregates, Mapping):
            return None
        snapshot = aggregates.get("reasoner_snapshot")
        return snapshot if isinstance(snapshot, Mapping) else None

    def _uses_hint(self) -> bool:
        return (self.controller_variant or "").upper() == "CTRLR_EN"

    def _parent_nodes_from_snapshot(
        self,
        tree: ReActSearchTree,
        snapshot: Mapping[str, Any] | None,
    ) -> List[Mapping[str, Any]]:
        if not isinstance(snapshot, Mapping):
            return []

        slot_entries: List[Mapping[str, Any]] = []
        for slot in ("reward", "min_robustness", "max_coverage"):
            entry = self._slot_entry_for_snapshot(tree, snapshot, slot)
            if entry is not None:
                slot_entries.append(entry)
        if self._uses_hint():
            entry = self._surrogate_entry_from_snapshot(tree, snapshot)
            return [entry] if entry is not None else []
        return slot_entries

    def _exploitation_rationale(self, parent_nodes: Sequence[Mapping[str, Any]] | None) -> str:
        """Summarize why EXP3 decided to exploit a specific parent node."""

        if not parent_nodes:
            return "EXP3 chose exploitation"

        if self._uses_hint():
            entry = parent_nodes[0]
            lineage = entry.get("lineage_chain") or format_react_step_label(entry.get("step_id"))
            surrogate = self._as_float(entry.get("surrogate_score"))
            robustness = self._as_float(entry.get("robustness"))
            fragments: List[str] = []
            if surrogate is not None:
                fragments.append(f"surrogate score {surrogate:}")
            if robustness is not None:
                fragments.append(f"ρ {robustness:}")
            reason = (entry.get("reason") or "").strip()
            if reason:
                fragments.append(reason)
            descriptor = "; ".join(fragments) if fragments else "no surrogate metrics available"
            return f"Reasoner chose exploitation via lineage chain '{lineage}' ({descriptor})"
            # return ""
        slot_map = self._organize_slots(parent_nodes)
        titles = self._slot_titles()
        details: List[str] = []
        for slot in ("reward", "min_robustness", "max_coverage"):
            entry = slot_map.get(slot)
            if not entry:
                continue
            lineage = entry.get("lineage_chain") or format_react_step_label(entry.get("step_id"))
            descriptor = titles.get(slot, slot)
            entry_details: List[str] = []
            if slot == "reward":
                controller_score = self._as_float(entry.get("controller_score"))
                if controller_score is not None:
                    entry_details.append(f"controller score {controller_score:.3f}")
                reward_hint = self._reward_policy_summary(self._coverage_from_hint(entry.get("stl_hint_summary")))
                if reward_hint:
                    entry_details.append(reward_hint)
            robustness = self._as_float(entry.get("robustness"))
            if robustness is not None:
                entry_details.append(f"ρ {robustness:.3f}")
            if slot == "max_coverage":
                coverage = self._coverage_from_hint(entry.get("stl_hint_summary"))
                if coverage is not None:
                    entry_details.append(f"coverage {coverage:.2%}")
            reason = (entry.get("reason") or "").strip()
            if reason:
                entry_details.append(reason)
            if not entry_details:
                entry_details.append("insufficient metrics captured")
            details.append(f"{descriptor}: lineage {lineage} ({'; '.join(entry_details)})")

        if not details:
            return "EXP3 prepared exploitation menu but no metrics were available"
        return "EXP3 prepared exploitation menu: " + " | ".join(details)

    @staticmethod
    def _as_float(value: Any) -> float | None:
        if isinstance(value, (int, float)):
            return float(value)
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _coverage_from_hint(self, summary: Any) -> float | None:
        if not isinstance(summary, Mapping):
            return None
        coverage = self._as_float(summary.get("near_critical_fraction_of_horizon"))
        if coverage is not None:
            return coverage
        start = self._as_float(summary.get("near_critical_start_time"))
        end = self._as_float(summary.get("near_critical_end_time"))
        horizon = self._as_float(summary.get("horizon"))
        if None in (start, end, horizon) or horizon is None or horizon <= 0:
            return None
        span = (end or 0.0) - (start or 0.0)
        if span <= 0:
            return None
        return max(0.0, min(1.0, span / horizon))

    def _slot_entry_for_snapshot(
        self,
        tree: ReActSearchTree,
        snapshot: Mapping[str, Any],
        slot: str,
    ) -> Mapping[str, Any] | None:
        record = self._preferred_record(snapshot, slot)
        if record is None:
            summary = snapshot.get("history_summary") if isinstance(snapshot.get("history_summary"), Mapping) else None
            record = self._summary_record(summary, slot)
        if record is None and slot != "min_robustness":
            # final fallback so we always surface three options
            record = self._preferred_record(snapshot, "min_robustness")
        if record is None:
            return None
        payload = {key: value for key, value in record.items()}
        step = parse_react_step_id(payload.get("step_id") or payload.get("parent_step_id"))
        if step is None:
            return None
        payload["step_id"] = step
        payload["selection_slot"] = slot
        payload.setdefault("label", self._slot_titles().get(slot, slot))
        payload["reason"] = self._slot_reason(slot, payload)
        return _annotate_with_lineage(tree, payload)

    def _surrogate_entry_from_snapshot(
        self,
        tree: ReActSearchTree,
        snapshot: Mapping[str, Any],
    ) -> Mapping[str, Any] | None:
        record = snapshot.get("best_step_based_on_surrogate_score")
        if not isinstance(record, Mapping):
            return None
        payload = {key: value for key, value in record.items()}
        step = parse_react_step_id(payload.get("step_id") or payload.get("parent_step_id"))
        if step is None:
            return None
        payload["step_id"] = step
        payload.setdefault("surrogate_score", self._as_float(payload.get("surrogate_score")))
        payload["selection_slot"] = "surrogate"
        payload.setdefault("label", self._slot_titles().get("surrogate", "surrogate"))
        payload["reason"] = self._slot_reason("surrogate", payload)
        return _annotate_with_lineage(tree, payload)

    def _preferred_record(self, snapshot: Mapping[str, Any], slot: str) -> Mapping[str, Any] | None:
        slot_keys = {
            "reward": (
                "best_step_based_on_controller_score",
                "best_step_based_on_robustness",
                "best_node_based_on_robustness",
            ),
            "min_robustness": (
                "best_step_based_on_robustness",
                "best_node_based_on_robustness",
            ),
            "max_coverage": (
                "best_step_based_on_stl_hint",
                "best_node_based_on_stl_hint",
            ),
            "surrogate": (
                "best_step_based_on_surrogate_score",
            ),
        }
        for key in slot_keys.get(slot, ()):  # pragma: no branch - tight loop
            record = snapshot.get(key)
            if isinstance(record, Mapping):
                return record
        return None

    def _summary_record(self, summary: Mapping[str, Any] | None, slot: str) -> Mapping[str, Any] | None:
        if not isinstance(summary, Mapping):
            return None
        if slot == "min_robustness":
            entry = summary.get("lowest_robustness_step")
        elif slot == "surrogate":
            entry = summary.get("best_surrogate_score_step")
        elif slot == "max_coverage":
            entry = summary.get("widest_near_critical_fraction_step")
        else:
            entry = summary.get("lowest_robustness_step") or summary.get("best_surrogate_score_step")
        return entry if isinstance(entry, Mapping) else None

    def _slot_titles(self) -> Dict[str, str]:
        return {
            "reward": "Dynamic reward lineage",
            "min_robustness": "Lowest robustness lineage",
            "max_coverage": "Widest near-critical coverage lineage",
            "surrogate": "Lowest surrogate score lineage",
        }

    def _slot_reason(self, slot: str, payload: Mapping[str, Any]) -> str:
        if slot == "reward":
            controller_score = self._as_float(payload.get("controller_score"))
            if controller_score is not None:
                return f"Dynamic reward focus (balance robustness and surrogate) with controller score {controller_score:.3f}"
            return "Dynamic reward focus (balance robustness and surrogate)"
        if slot == "min_robustness":
            robustness = self._as_float(payload.get("robustness"))
            if robustness is not None:
                return f"Global minimum robustness ρ={robustness:.3f}"
            return "Global minimum robustness"
        if slot == "max_coverage":
            coverage = self._coverage_from_hint(payload.get("stl_hint_summary"))
            if coverage is not None:
                return f"Max near-critical coverage {coverage:.2%}"
            return "Maximized near-critical coverage"
        if slot == "surrogate":
            surrogate = self._as_float(payload.get("surrogate_score"))
            if surrogate is not None:
                return ""
            return "Global minimum surrogate score"
        return payload.get("reason") or slot

    @staticmethod
    def _organize_slots(parent_nodes: Sequence[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
        slots: Dict[str, Mapping[str, Any]] = {}
        for entry in parent_nodes:
            slot = entry.get("selection_slot")
            if isinstance(slot, str) and slot not in slots:
                slots[slot] = entry
        return slots

    def _reward_policy_summary(self, coverage: float | None) -> str | None:
        """Describe the dynamic reward policy derived from parameters_react."""

        config = self._dynamic_reward_config()
        if not bool(config.get("enabled", False)):
            return None
        min_alpha = self._as_float(config.get("min_alpha"))
        max_alpha = self._as_float(config.get("max_alpha"))
        coverage_bias = self._as_float(config.get("coverage_bias"))
        near_zero_band = self._as_float(config.get("near_zero_band"))
        if coverage is None:
            components: List[str] = ["dynamic reward active"]
            if min_alpha is not None and max_alpha is not None:
                components.append(f"alpha range {min_alpha:.2f}-{max_alpha:.2f}")
            if coverage_bias is not None:
                components.append(f"coverage bias {coverage_bias:.0%}")
            if near_zero_band is not None:
                components.append(f"near-zero band +/-{near_zero_band:.3f}")
            return "; ".join(components)
        if coverage_bias is None:
            return f"dynamic reward monitoring coverage {coverage:.2%}"
        qualifier = "meeting" if coverage >= coverage_bias else "below"
        return f"dynamic reward {qualifier} coverage bias {coverage_bias:.0%} with coverage {coverage:.2%}"

    def _dynamic_reward_config(self) -> Mapping[str, Any]:
        if not self._uses_hint():
            return {"enabled": False}
        try:
            return _default_dynamic_reward_config(True, 1.0)
        except Exception:
            return {"enabled": False}


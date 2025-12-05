"""Tiered Reasoner implementations for the ReAct refactor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

from stgem.testgenerator.llm.llmg_react import LLMG_React

from .exp3_react import Exp3SelectorReact
from .react_loop_components import ObservationFrame, ReasonerTier, ReasoningDecision, ToolInvocation

from .react_types import ReActSearchTree
from .reasoners_react import ReasonerContextBuilder
from .reasoner_gate import ReasonerDecisionError

ROOT_PARENT_ID = "0"
SUT_INVOCATION = ToolInvocation(name="SUT")
MONITOR_INVOCATION = ToolInvocation(name="MONITOR")


def _uniform_parent_payload(reason: str) -> List[Mapping[str, Any]]:
    payload: Dict[str, Any] = {
        "node_id": ROOT_PARENT_ID,
        "label": "root",
        "reason": reason,
    }
    payload.update(_root_lineage_metadata())
    return [payload]


def _root_lineage_metadata() -> Dict[str, Any]:
    return {
        "lineage_step": 0,
        "lineage_chain": "root",
        "lineage_path": ["root"],
    }


def _annotate_with_lineage(
    tree: ReActSearchTree,
    payload: Mapping[str, Any],
) -> Dict[str, Any]:
    enriched = {key: value for key, value in payload.items()}
    node_id = enriched.get("node_id")
    enriched.update(_lineage_metadata(tree, node_id))
    return enriched


def _lineage_metadata(tree: ReActSearchTree, node_id: Any) -> Dict[str, Any]:
    if node_id in (None, "", ROOT_PARENT_ID):
        return _root_lineage_metadata()
    current_id = str(node_id)
    stack: List[str] = []
    visited: Set[str] = set()
    while current_id and current_id not in visited:
        visited.add(current_id)
        stack.append(current_id)
        try:
            node = tree.get(current_id)
        except KeyError:
            break
        parent_id = node.parent_id
        if parent_id in (None, "", ROOT_PARENT_ID):
            if parent_id == ROOT_PARENT_ID:
                stack.append(ROOT_PARENT_ID)
            break
        current_id = str(parent_id)
    path = list(reversed(stack)) if stack else []
    lineage_step = max(len(path) - 1, 0)
    lineage_chain = " -> ".join(path) if path else str(node_id)
    return {
        "lineage_step": lineage_step,
        "lineage_chain": lineage_chain or str(node_id),
        "lineage_path": path or [str(node_id)],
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
    return {"parent_node_id": normalized}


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
        tool_plan = _compose_plan("UNIFORM", _uniform_parent_payload(self.rationale))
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
        if explore:
            parent_nodes = _uniform_parent_payload(rationale)
        else:
            parent_nodes = self._parent_nodes_from_reasoning(tree, reasoning)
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
        node_id = payload.get("parent_node_id")
        if node_id in (None, ""):
            return []
        reason = payload.get("parent_node_reason") or payload.get("rationale") or "LLM-selected parent node"
        base = {
            "node_id": str(node_id),
            "label": "llm_selected_node",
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
            rationale = "EXP3 chose exploitation"
            parent_nodes = self._parent_nodes_from_snapshot(tree, snapshot)
            if tree.size() == 0 or not parent_nodes:
                explore = True
                arm_label = "UNIFORM"
                rationale = "EXP3 fell back to explore because no parent nodes were available"
                parent_nodes = _uniform_parent_payload(rationale)
        else:
            parent_nodes = _uniform_parent_payload(rationale)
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

    def _parent_nodes_from_snapshot(
        self,
        tree: ReActSearchTree,
        snapshot: Mapping[str, Any] | None,
    ) -> List[Mapping[str, Any]]:
        if not isinstance(snapshot, Mapping):
            return []
        nodes: List[Mapping[str, Any]] = []
        best_robust = snapshot.get("best_node_based_on_robustness")
        if isinstance(best_robust, Mapping) and best_robust.get("node_id"):
            payload = {key: value for key, value in best_robust.items()}
            payload.setdefault("label", "best_node_based_on_robustness")
            payload["reason"] = "global min robustness"
            nodes.append(_annotate_with_lineage(tree, payload))
        best_hint = snapshot.get("best_node_based_on_stl_hint")
        if isinstance(best_hint, Mapping) and best_hint.get("node_id"):
            payload = {key: value for key, value in best_hint.items()}
            payload.setdefault("label", "best_node_based_on_stl_hint")
            payload["reason"] = "max near-critical coverage"
            nodes.append(_annotate_with_lineage(tree, payload))
        return nodes


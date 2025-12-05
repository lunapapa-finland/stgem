"""Shared validation gate for every ReasonerTier output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, Sequence

from .react_loop_components import ObservationFrame, ReasonerTier, ReasoningDecision, ToolInvocation
from .react_types import ReActSearchTree

ROOT_PARENT_ID = "0"
GENERATOR_NAMES = {"UNIFORM", "LLM"}


class ReasonerDecisionError(RuntimeError):
    """Raised when a reasoner fails before producing a valid decision."""


@dataclass
class ReasonerDecisionGate:
    """Validates ReasoningDecision objects regardless of the underlying reasoner."""

    max_retries: int = 3

    def obtain_decision(
        self,
        *,
        reasoner: ReasonerTier,
        tree: ReActSearchTree,
        observation: ObservationFrame | None,
    ) -> ReasoningDecision:
        errors: List[str] = []
        attempts = max(1, int(self.max_retries))
        for attempt in range(1, attempts + 1):
            feedback = self._format_feedback(errors, attempt)
            try:
                decision = reasoner.decide(tree=tree, observation=observation, feedback=feedback)
            except ReasonerDecisionError as exc:
                errors.append(str(exc))
                continue
            except Exception as exc:  # pragma: no cover - defensive safeguard
                errors.append(f"Reasoner raised {exc.__class__.__name__}: {exc}")
                continue
            validation_error = self._validate_decision(decision, tree)
            if validation_error is None:
                return decision
            errors.append(validation_error)
        detail = errors[-1] if errors else "unknown validation failure"
        raise RuntimeError(
            f"Reasoner decision failed validation after {attempts} attempt(s): {detail}"
        )

    @staticmethod
    def _format_feedback(errors: Sequence[str], attempt: int) -> Mapping[str, Any] | None:
        if not errors:
            return None
        return {
            "validation_errors": list(errors),
            "last_error": errors[-1],
            "retry_count": attempt - 1,
        }

    def _validate_decision(self, decision: ReasoningDecision, tree: ReActSearchTree) -> str | None:
        if not isinstance(decision, ReasoningDecision):
            return "Reasoner returned an unexpected object instead of ReasoningDecision"
        rationale = getattr(decision, "rationale", "")
        if not isinstance(rationale, str) or not rationale.strip():
            return "ReasoningDecision must include a non-empty rationale"
        if not isinstance(decision.tool_plan, Sequence) or not decision.tool_plan:
            return "ReasoningDecision must include a non-empty tool plan"
        generator_invocation = self._extract_generator_invocation(decision.tool_plan)
        if generator_invocation is None:
            return "ReasoningDecision tool plan is missing the generator invocation"
        generator_name = generator_invocation.name.upper()
        if generator_name not in GENERATOR_NAMES:
            return f"Unsupported generator '{generator_invocation.name}' in ReasoningDecision"
        if decision.explore and generator_name != "UNIFORM":
            return "Explore decisions must select the UNIFORM generator"
        if not decision.explore and generator_name != "LLM":
            return "Exploit decisions must select the LLM generator"
        parent_entries = self._extract_parent_entries(generator_invocation)
        if not parent_entries:
            return "ReasoningDecision must include at least one parent entry"
        if decision.explore:
            for entry in parent_entries:
                if str(entry.get("node_id", "")) != ROOT_PARENT_ID:
                    return "Explore decisions must target the synthetic root (parent_id '0')"
            return None
        for entry in parent_entries:
            node_id = str(entry.get("node_id", ""))
            if not node_id:
                return "Exploit decisions must include node_id for each parent entry"
            if node_id == ROOT_PARENT_ID:
                return "Exploit decisions cannot target root parent_id '0'"
            if not self._tree_contains(tree, node_id):
                return f"Parent node '{node_id}' referenced by the reasoner does not exist in the search tree"
        return None

    @staticmethod
    def _extract_generator_invocation(tool_plan: Sequence[ToolInvocation]) -> ToolInvocation | None:
        for invocation in tool_plan:
            if invocation.name.upper() in GENERATOR_NAMES:
                return invocation
        return None

    @staticmethod
    def _extract_parent_entries(invocation: ToolInvocation) -> Sequence[Mapping[str, Any]]:
        parameters = invocation.parameters or {}
        parent_payload = parameters.get("parent_node_id")
        if isinstance(parent_payload, Sequence):
            normalized: List[Mapping[str, Any]] = []
            for entry in parent_payload:
                if isinstance(entry, Mapping):
                    normalized.append(entry)
            return normalized
        return []

    @staticmethod
    def _tree_contains(tree: ReActSearchTree, node_id: str) -> bool:
        try:
            tree.get(node_id)
            return True
        except KeyError:
            return False

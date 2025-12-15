"""Shared validation gate for every ReasonerTier output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, Sequence

from .react_loop_components import ObservationFrame, ReasonerTier, ReasoningDecision, ToolInvocation
from .react_metrics import ReActRunStats
from .react_types import ReActSearchTree, parse_react_step_id
GENERATOR_NAMES = {"UNIFORM", "LLM"}
ERROR_HISTORY_LIMIT = 10


class ReasonerDecisionError(RuntimeError):
    """Raised when a reasoner fails before producing a valid decision."""


@dataclass
class ReasonerDecisionGate:
    """Validates ReasoningDecision objects regardless of the underlying reasoner."""

    max_retries: int | None = 0
    stats: ReActRunStats | None = None

    def attach_stats(self, stats: ReActRunStats | None) -> None:
        self.stats = stats

    def obtain_decision(
        self,
        *,
        reasoner: ReasonerTier,
        tree: ReActSearchTree,
        observation: ObservationFrame | None,
    ) -> ReasoningDecision:
        errors: List[str] = []
        limit = self._retry_limit()
        attempt = 0
        while True:
            attempt += 1
            feedback = self._format_feedback(errors, attempt)
            try:
                if self.stats is not None:
                    self.stats.note_reasoner_attempt()
                decision = reasoner.decide(tree=tree, observation=observation, feedback=feedback)
            except ReasonerDecisionError as exc:
                errors.append(str(exc))
                if self.stats is not None:
                    self.stats.note_reasoner_failure()
                if limit is not None and attempt >= limit:
                    break
                continue
            except Exception as exc:  # pragma: no cover - defensive safeguard
                errors.append(f"Reasoner raised {exc.__class__.__name__}: {exc}")
                if self.stats is not None:
                    self.stats.note_reasoner_failure()
                if limit is not None and attempt >= limit:
                    break
                continue
            validation_error = self._validate_decision(decision, tree)
            if validation_error is None:
                return decision
            errors.append(validation_error)
            if self.stats is not None:
                self.stats.note_reasoner_failure()
            if limit is not None and attempt >= limit:
                break
        detail = errors[-1] if errors else "unknown validation failure"
        attempt_limit = limit if limit is not None else attempt
        raise RuntimeError(
            f"Reasoner decision failed validation after {attempt_limit} attempt(s): {detail}"
        )

    @staticmethod
    def _format_feedback(errors: Sequence[str], attempt: int) -> Mapping[str, Any] | None:
        if not errors:
            return None
        window = errors[-ERROR_HISTORY_LIMIT:]
        return {
            "validation_errors": list(window),
            "last_error": window[-1],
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
        if decision.explore:
            # Exploration can omit parent guidance or explicitly signal a new root via null.
            if not parent_entries:
                return None
            for entry in parent_entries:
                step_token = entry.get("step_id")
                if parse_react_step_id(step_token) not in (None, 0):
                    return "Explore decisions cannot lock onto existing ReAct Loop Steps"
            return None
        if not parent_entries:
            return "Exploit decisions must include at least one parent entry"
        for entry in parent_entries:
            step_token = entry.get("step_id")
            step_id = parse_react_step_id(step_token)
            if step_id is None:
                return "Exploit decisions must include a numeric ReAct Loop Step id for each parent entry"
            if not self._tree_contains_step(tree, step_id):
                return f"ReAct Loop Step '{step_token}' referenced by the reasoner does not exist in the search tree"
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
        parent_payload = parameters.get("step_id")
        if isinstance(parent_payload, Sequence):
            normalized: List[Mapping[str, Any]] = []
            for entry in parent_payload:
                if isinstance(entry, Mapping):
                    normalized.append(entry)
            return normalized
        return []

    @staticmethod
    def _tree_contains_step(tree: ReActSearchTree, step_id: int) -> bool:
        try:
            tree.get_by_step(step_id)
            return True
        except (KeyError, ValueError):
            return False

    def _retry_limit(self) -> int | None:
        if self.max_retries is None:
            return None
        try:
            value = int(self.max_retries)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

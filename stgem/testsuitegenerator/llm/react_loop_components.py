"""Tiered Reasoner/Actor/Observer contracts for the ReAct refactor.

These lightweight dataclasses and protocols centralize the interfaces shared
between the three tiers (reasoner, actor, observer) while remaining agnostic of
individual ablations. They provide a neutral coordination layer so that each
ablation can plug in its own Reasoner+Actor pairing without rewriting the
ReAct loop itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, MutableMapping, Protocol, Sequence

from .react_types import ReActSearchTree


@dataclass(frozen=True)
class ToolInvocation:
    """Describes a single tool call the actor must execute in order."""

    name: str
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReasoningDecision:
    """Normalized output of the reasoning tier."""

    explore: bool
    generator_type: str
    rationale: str
    tool_plan: Sequence[ToolInvocation]

    @property
    def arm_label(self) -> str:
        """Backwards-compatible alias for generator_type."""

        return self.generator_type


@dataclass
class ActionResult:
    """Output of the actor tier including evaluated candidates."""

    candidate_snapshots: Sequence[Mapping[str, Any]]
    evaluations: Sequence[Mapping[str, Any]]
    tree_records: Sequence[Mapping[str, Any]]
    stl_hints: Sequence[Mapping[str, Any]]
    reward: float
    best_robustness: float | None
    tree_size: int
    extra: MutableMapping[str, Any] = field(default_factory=dict)


@dataclass
class ObservationFrame:
    """Tabular-ish bundle returned by the observer tier each iteration."""

    step_index: int
    records: Sequence[Mapping[str, Any]]
    aggregates: MutableMapping[str, Any]


@dataclass
class ToolSuite:
    """Container referencing the concrete tool facades available to actors."""

    uniform: Any
    llm: Any | None
    sut_executor: Any
    monitor: Any


class ReasonerTier(Protocol):
    """Protocol all reasoner variants must satisfy."""

    def decide(
        self,
        *,
        tree: ReActSearchTree,
        observation: ObservationFrame | None,
        feedback: Mapping[str, Any] | None = None,
    ) -> ReasoningDecision:
        """Produce the next tool plan and high-level explore/exploit choice."""

    def update(self, *, observation: ObservationFrame, decision: ReasoningDecision) -> None:
        """Record the observation frame for future calls (no-op by default)."""


class ActorTier(Protocol):
    """Protocol implemented by each actor variant."""

    def run(
        self,
        *,
        step_index: int,
        decision: ReasoningDecision,
        tool_suite: ToolSuite,
        tree: ReActSearchTree,
    ) -> ActionResult:
        """Execute the prescribed tool plan and return the evaluation bundle."""


class ObserverTier(Protocol):
    """Observer collects execution artifacts and normalizes them."""

    def record(
        self,
        *,
        step_index: int,
        decision: ReasoningDecision,
        action_result: ActionResult,
        loop_context: Mapping[str, Any] | None,
    ) -> ObservationFrame:
        """Convert raw evaluations to the canonical observation frame."""

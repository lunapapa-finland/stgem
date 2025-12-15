from __future__ import annotations

import pytest

from stgem.testsuitegenerator.llm.reasoner_gate import (
    ReasonerDecisionGate,
    ReasonerDecisionError,
)
from stgem.testsuitegenerator.llm.react_loop_components import ReasoningDecision, ToolInvocation
from stgem.testsuitegenerator.llm.react_metrics import ReActRunStats
from stgem.testsuitegenerator.llm.react_types import ReActSearchTree


def _build_decision(step_id: int) -> ReasoningDecision:
    plan = [
        ToolInvocation(name="LLM", parameters={"step_id": [{"step_id": step_id}]}),
        ToolInvocation(name="SUT"),
        ToolInvocation(name="MONITOR"),
    ]
    return ReasoningDecision(
        explore=False,
        generator_type="LLM",
        rationale=f"lock onto {step_id}",
        tool_plan=plan,
    )


class _ParentSwitchingReasoner:
    def __init__(self, valid_step: int) -> None:
        self._valid_step = valid_step
        self.calls = 0

    def decide(self, *, tree, observation, feedback=None):  # noqa: ARG002
        self.calls += 1
        if self.calls < 3:
            return _build_decision(999)
        return _build_decision(self._valid_step)

    def update(self, *, observation, decision):  # noqa: ARG002
        return


class _AlwaysFailReasoner:
    def __init__(self) -> None:
        self.calls = 0

    def decide(self, *, tree, observation, feedback=None):  # noqa: ARG002
        self.calls += 1
        raise ReasonerDecisionError("synthetic failure")

    def update(self, *, observation, decision):  # noqa: ARG002
        return


def test_reasoner_gate_infinite_retries_until_valid_decision():
    tree = ReActSearchTree()
    tree.add_node(parent_id=None, payload={"input": {"x": 0}}, step_index=0)
    reasoner = _ParentSwitchingReasoner(valid_step=1)
    gate = ReasonerDecisionGate(max_retries=0)
    stats = ReActRunStats()
    gate.attach_stats(stats)

    decision = gate.obtain_decision(reasoner=reasoner, tree=tree, observation=None)

    assert decision.tool_plan[0].parameters["step_id"][0]["step_id"] == 1
    assert reasoner.calls == 3
    assert stats.reasoner_attempts == 3
    assert stats.reasoner_failures == 2


def test_reasoner_gate_respects_retry_limit():
    tree = ReActSearchTree()
    reasoner = _AlwaysFailReasoner()
    gate = ReasonerDecisionGate(max_retries=2)
    stats = ReActRunStats()
    gate.attach_stats(stats)

    with pytest.raises(RuntimeError):
        gate.obtain_decision(reasoner=reasoner, tree=tree, observation=None)

    assert reasoner.calls == 2
    assert stats.reasoner_attempts == 2
    assert stats.reasoner_failures == 2

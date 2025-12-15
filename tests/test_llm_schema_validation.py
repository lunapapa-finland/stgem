from __future__ import annotations

import json
from typing import Any, Dict

import pytest

from stgem.testsuitegenerator.llm.generator_gate import GeneratorGate, GeneratorValidationError
from stgem.testsuitegenerator.llm.react_types import ReActSearchTree
from stgem.testsuitegenerator.llm.logging_react import ReActTelemetry
from stgem.testsuitegenerator.llm.react_metrics import ReActRunStats


class _DummyFeatureVector:
    def __init__(self, payload: Dict[str, Any]) -> None:
        self._payload = dict(payload)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self._payload)


class _DummyDriver:
    def __init__(self, tree: ReActSearchTree) -> None:
        self.tree = tree

    def prepare_candidate_vector(self, candidate):  # pragma: no cover - simple stub
        if not isinstance(candidate.input_candidates, dict):
            raise ValueError("candidate inputs must be a dict")
        if "out_of_bounds" in candidate.input_candidates:
            raise ValueError("input outside search space")
        return _DummyFeatureVector(candidate.input_candidates)


def test_generator_gate_infinite_retries_until_success():
    tree = ReActSearchTree()
    driver = _DummyDriver(tree)
    gate = GeneratorGate(max_retries=0)
    stats = ReActRunStats()
    gate.attach_stats(stats)

    attempts = {"count": 0}

    def invoke(feedback):  # noqa: ARG001 - feedback unused in test
        attempts["count"] += 1
        if attempts["count"] < 4:
            return [
                {"parent_id": "react_step_999", "input_candidates": {"x": attempts["count"]}, "comment": "invalid"}
            ]
        return [
            {"parent_id": None, "input_candidates": {"x": 42}, "comment": "valid"}
        ]

    candidates = gate.obtain_candidates(
        generator_name="LLM",
        invoke=invoke,
        driver=driver,
        tree=tree,
        step_index=2,
    )

    assert len(candidates) == 1
    assert candidates[0].parent_id is None
    assert attempts["count"] == 4
    assert stats.generator_attempts.get("LLM", 0) == 4
    assert stats.generator_failures.get("LLM", 0) == 3
    assert stats.generator_successes.get("LLM", 0) == 1


def test_generator_gate_retries_and_emits_events():
    tree = ReActSearchTree()
    driver = _DummyDriver(tree)
    events: list[dict] = []
    gate = GeneratorGate(max_retries=2, validation_callback=events.append)

    payloads = [
        [
            {"parent_id": "react_step_999", "input_candidates": {"x": 1}, "comment": "invalid parent"}
        ],
        [
            {"parent_id": None, "input_candidates": {"x": 2}, "comment": "valid candidate"}
        ],
    ]
    attempts = {"index": 0}

    def invoke(feedback):
        attempts["index"] += 1
        return payloads[attempts["index"] - 1]

    candidates = gate.obtain_candidates(
        generator_name="LLM",
        invoke=invoke,
        driver=driver,
        tree=tree,
        step_index=3,
    )

    assert len(candidates) == 1
    assert events and events[0]["stage"] == "generator::llm"
    assert events[0]["step_index"] == 3
    assert attempts["index"] == 2


def test_generator_gate_blocks_duplicates_and_raises():
    tree = ReActSearchTree()
    driver = _DummyDriver(tree)
    tree.add_node(parent_id=None, payload={"input": {"x": 5}}, step_index=0)
    gate = GeneratorGate(max_retries=1)

    def invoke(feedback):
        return [
            {"parent_id": None, "input_candidates": {"x": 5}, "comment": "duplicate"}
        ]

    with pytest.raises(GeneratorValidationError):
        gate.obtain_candidates(
            generator_name="LLM",
            invoke=invoke,
            driver=driver,
            tree=tree,
            step_index=4,
        )


def test_validation_events_persisted(tmp_path):
    telemetry = ReActTelemetry({"run_dir": tmp_path})
    telemetry.log_validation_event({"stage": "unittest", "errors": ["boom"], "step_index": 7})
    records = list(tmp_path.glob("validation.jsonl"))
    assert records, "validation log should exist after event"
    payloads = [json.loads(line) for line in records[0].read_text(encoding="utf-8").splitlines() if line]
    assert payloads and payloads[0]["errors"] == ["boom"]
    assert payloads[0]["stage"] == "unittest"


def test_generator_gate_accepts_numeric_parent_ids():
    tree = ReActSearchTree()
    driver = _DummyDriver(tree)
    node_id = tree.add_node(parent_id=None, payload={"input": {"x": 1.0}}, step_index=0)
    assert node_id
    gate = GeneratorGate(max_retries=1)

    def invoke(feedback):  # noqa: ARG001 - feedback unused in test
        return [
            {
                "parent_id": 1,
                "input_candidates": {"x": 2.5},
                "comment": "numeric parent id",
            }
        ]

    candidates = gate.obtain_candidates(
        generator_name="LLM",
        invoke=invoke,
        driver=driver,
        tree=tree,
        step_index=5,
    )

    assert len(candidates) == 1
    assert candidates[0].parent_id == 1


def test_generator_gate_blocks_disallowed_parent_ids():
    tree = ReActSearchTree()
    driver = _DummyDriver(tree)
    tree.add_node(parent_id=None, payload={"input": {"x": 0}}, step_index=0)
    tree.add_node(parent_id=None, payload={"input": {"x": 1}}, step_index=1)
    gate = GeneratorGate(max_retries=1)

    def invoke_invalid(feedback):  # noqa: ARG001 - feedback unused
        return [
            {
                "parent_id": 2,
                "input_candidates": {"x": 3},
                "comment": "disallowed parent",
            }
        ]

    with pytest.raises(GeneratorValidationError) as excinfo:
        gate.obtain_candidates(
            generator_name="LLM",
            invoke=invoke_invalid,
            driver=driver,
            tree=tree,
            step_index=6,
            allowed_parent_steps=[1],
        )
    assert "allowed step" in str(excinfo.value)

    def invoke_valid(feedback):  # noqa: ARG001 - feedback unused
        return [
            {
                "parent_id": 1,
                "input_candidates": {"x": 4},
                "comment": "allowed",
            }
        ]

    candidates = gate.obtain_candidates(
        generator_name="LLM",
        invoke=invoke_valid,
        driver=driver,
        tree=tree,
        step_index=7,
        allowed_parent_steps=[1],
    )

    assert len(candidates) == 1
    assert candidates[0].parent_id == 1
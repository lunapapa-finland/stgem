from __future__ import annotations

import pytest

from stgem.testsuitegenerator.llm.clients import ReActClientAdapter


def test_adapter_collects_events_and_usage() -> None:
    adapter = ReActClientAdapter({"client": {"name": "mock"}})
    result = adapter.reason({"tree_size": 0, "nodes_index": {}})

    assert isinstance(result.payload, dict)
    events = [event.to_dict() for event in adapter.drain_events()]
    assert events and events[0]["usage"]["calls"] == 1
    totals = adapter.usage_totals().to_dict()
    assert totals["calls"] == 1
    assert totals["input_tokens"] == 0


def test_adapter_respects_call_quota() -> None:
    adapter = ReActClientAdapter({"client": {"name": "mock", "max_calls": 1}})
    adapter.reason({"tree_size": 0, "nodes_index": {}})

    with pytest.raises(RuntimeError):
        adapter.reason({"tree_size": 0, "nodes_index": {}})

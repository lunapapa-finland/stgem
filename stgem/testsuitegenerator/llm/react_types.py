"""Shared data structures for the ReAct refactor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence


@dataclass
class ReActCandidate:
    """Container for candidate inputs returned by tools."""

    parent_id: str | None
    input_parameters: Any
    comment: str | None = None


@dataclass
class ReActNode:
    node_id: str
    parent_id: str | None
    payload: Dict[str, object]


class ReActSearchTree:
    """Lightweight tree structure to store ReAct history."""

    def __init__(self) -> None:
        self._nodes: Dict[str, ReActNode] = {}
        self._counter: int = 0
        self._history: List[str] = []

    def add_node(self, parent_id: str | None, payload: Dict[str, object]) -> str:
        node_id = f"n{self._counter}"
        self._counter += 1
        self._nodes[node_id] = ReActNode(node_id=node_id, parent_id=parent_id, payload=payload)
        self._history.append(node_id)
        return node_id

    def get(self, node_id: str) -> ReActNode:
        return self._nodes[node_id]

    def values(self) -> Iterable[ReActNode]:
        return self._nodes.values()

    def recent(self, limit: int) -> Sequence[ReActNode]:
        if limit <= 0:
            return []
        slice_ids = self._history[-limit:]
        return [self._nodes[node_id] for node_id in slice_ids]

    def size(self) -> int:
        return len(self._nodes)
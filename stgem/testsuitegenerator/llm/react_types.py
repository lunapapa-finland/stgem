"""Shared data structures for the ReAct refactor."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, Iterable, List, Sequence


@dataclass
class ReActCandidate:
    """Container for candidate inputs returned by tools."""

    parent_id: int | None
    input_candidates: Any
    comment: str | None = None


@dataclass
class ReActNode:
    node_id: str
    step_id: int
    parent_id: str | None
    parent_step_id: int | None
    payload: Dict[str, object]


class ReActSearchTree:
    """Lightweight tree structure to store ReAct history."""

    def __init__(self) -> None:
        self._nodes: Dict[str, ReActNode] = {}
        self._history: List[str] = []
        self._step_counters: Dict[int, int] = {}
        self._step_alias: Dict[str, str] = {}

    def add_node(
        self,
        *,
        parent_id: str | None,
        payload: Dict[str, object],
        step_index: int,
        candidate_rank: int | None = None,
    ) -> str:
        step_number = max(int(step_index), 0) + 1
        if candidate_rank is None:
            next_rank = self._step_counters.get(step_number, 0) + 1
        else:
            next_rank = max(int(candidate_rank), 1)
        self._step_counters[step_number] = max(self._step_counters.get(step_number, 0), next_rank)
        suffix = "" if next_rank == 1 else f"_{next_rank}"
        node_id = f"react_step_{step_number}{suffix}"
        payload = dict(payload)
        parent_step = parse_react_step_id(parent_id)
        payload.setdefault("react_loop_step", step_number)
        payload.setdefault("react_candidate_rank", next_rank)
        payload.setdefault("step_id", step_number)
        payload.setdefault("parent_step_id", parent_step)
        self._nodes[node_id] = ReActNode(
            node_id=node_id,
            step_id=step_number,
            parent_id=parent_id,
            parent_step_id=parent_step,
            payload=payload,
        )
        self._history.append(node_id)
        step_key = str(step_number)
        self._step_alias.setdefault(step_key, node_id)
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

    def alias_lookup(self) -> Dict[str, str]:
        """Return a mapping from loop-step identifiers to raw node ids."""

        return dict(self._step_alias)

    def get_by_step(self, step_token: Any) -> ReActNode:
        step_id = parse_react_step_id(step_token)
        if step_id is None:
            raise KeyError(step_token)
        node_id = self._step_alias[str(step_id)]
        return self._nodes[node_id]


STEP_ID_PATTERN = re.compile(r"(?:react_)?step_(\d+)(?:_(\d+))?", re.IGNORECASE)


def parse_react_step_id(value: Any) -> int | None:
    """Convert mixed step tokens (react_step_#, strings, ints) into integers."""

    if value in (None, "", "<root>"):
        return None
    if isinstance(value, bool):  # bool is subclass of int; guard explicitly
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    token = str(value).strip()
    if not token:
        return None
    if token.isdigit():
        return int(token)
    match = STEP_ID_PATTERN.fullmatch(token)
    if match:
        return int(match.group(1))
    return None


def format_react_step_label(step_id: int | None) -> str:
    """Return a user-facing label for a ReAct loop step."""

    return "<root>" if step_id in (None, 0) else str(step_id)


__all__ = [
    "ReActCandidate",
    "ReActNode",
    "ReActSearchTree",
    "parse_react_step_id",
    "format_react_step_label",
]
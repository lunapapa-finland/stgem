"""Utilities shared by the tiered ReAct reasoners."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

from .react_types import ReActSearchTree

if TYPE_CHECKING:  # pragma: no cover - typing only
    from stgem.testsuitegenerator.llm.tsg_react import LLM_TestSuiteGenerator_React


@dataclass
class ReasonerContextBuilder:
    """Utility for constructing shared LLM context snippets."""

    driver: "LLM_TestSuiteGenerator_React"
    include_tree_context: bool
    include_stl_hints: bool
    recent_limit: int = 5

    def build(self, tree: ReActSearchTree) -> Dict[str, Any]:
        nodes_index: Dict[str, Any] = {node.node_id: node.payload for node in tree.values()}
        promising_node_id, best_robustness = self._find_best_node(nodes_index)
        context: Dict[str, Any] = {
            "tree_size": tree.size(),
            "best_robustness": getattr(self.driver, "best_robustness", None),
            "promising_node_id": promising_node_id,
            "nodes_index": nodes_index,
        }
        current_step = getattr(self.driver, "current_step_index", None)
        if current_step is not None:
            context["step_index"] = current_step
        if self.include_tree_context:
            context["recent_nodes"] = self._recent_nodes(tree)
        if self.include_stl_hints:
            context["stl_hints"] = self._stl_hints(nodes_index)
        if best_robustness is not None:
            context["lowest_robustness"] = best_robustness
        return context

    def _recent_nodes(self, tree: ReActSearchTree) -> List[Dict[str, Any]]:
        recent = tree.recent(self.recent_limit)
        summary: List[Dict[str, Any]] = []
        for node in recent:
            payload = node.payload
            result = payload.get("result", {})
            summary.append(
                {
                    "node_id": node.node_id,
                    "parent_id": node.parent_id,
                    "robustness": result.get("robustness"),
                    "stl_hint": result.get("stl_hint"),
                }
            )
        return summary

    def _stl_hints(self, nodes_index: Dict[str, Any]) -> Dict[str, Any]:
        hints: Dict[str, Any] = {}
        for node_id, payload in nodes_index.items():
            result = payload.get("result", {})
            hint = result.get("stl_hint")
            if hint is not None:
                hints[node_id] = hint
        return hints

    def _find_best_node(self, nodes_index: Dict[str, Any]) -> Tuple[Optional[str], Optional[float]]:
        best_id: Optional[str] = None
        best_value: Optional[float] = None
        for node_id, payload in nodes_index.items():
            result = payload.get("result", {})
            robustness = result.get("robustness")
            if robustness is None:
                continue
            if best_value is None or robustness < best_value:
                best_value = robustness
                best_id = node_id
        return best_id, best_value

"""Utilities shared by the tiered ReAct reasoners."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple, TYPE_CHECKING

from .react_types import ReActSearchTree, format_react_step_label, parse_react_step_id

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
        nodes_index, best_snapshot = self._summarize_nodes(tree)
        best_step_id, best_robustness = best_snapshot
        context: Dict[str, Any] = {
            "tree_size": tree.size(),
            "best_robustness": getattr(self.driver, "best_robustness", None),
            "promising_step_id": best_step_id,
            "nodes_index": nodes_index,
        }
        context["best_surrogate_score"] = getattr(self.driver, "best_surrogate_score", None)
        context["controller_variant"] = self.driver.controller_variant()
        history_summary = getattr(self.driver, "history_summary", None)
        if history_summary is not None:
            context["history_summary"] = copy.deepcopy(history_summary)
        current_step = getattr(self.driver, "current_step_index", None)
        if current_step is not None:
            context["step_index"] = current_step
        if self.include_tree_context:
            context["recent_nodes"] = self._recent_nodes(tree)
        if self.include_stl_hints:
            context["stl_hints"] = self._stl_hints(nodes_index)
        if best_robustness is not None:
            context["lowest_robustness"] = best_robustness
        surrogate_cfg = {}
        if hasattr(self.driver, "react_parameters"):
            params = getattr(self.driver, "react_parameters", {})
            if isinstance(params, Mapping):
                raw_cfg = params.get("surrogate_stl")
                if isinstance(raw_cfg, Mapping):
                    surrogate_cfg = raw_cfg
        depth_weight = surrogate_cfg.get("depth_weight")
        time_weight = surrogate_cfg.get("time_weight")
        if depth_weight is not None:
            context["depth_weight"] = depth_weight
        if time_weight is not None:
            context["time_weight"] = time_weight
        return context

    def _recent_nodes(self, tree: ReActSearchTree) -> List[Dict[str, Any]]:
        recent = tree.recent(self.recent_limit)
        summary: List[Dict[str, Any]] = []
        for node in recent:
            payload = node.payload
            result = payload.get("result", {})
            summary.append(
                {
                    "step_id": node.step_id,
                    "parent_step_id": node.parent_step_id,
                    "robustness": result.get("robustness"),
                    "stl_hint": result.get("stl_hint"),
                }
            )
        return summary

    def _stl_hints(self, nodes_index: Dict[str, Any]) -> Dict[str, Any]:
        hints: Dict[str, Any] = {}
        for key, payload in nodes_index.items():
            result = payload.get("result", {})
            hint = result.get("stl_hint")
            if hint is not None:
                hints[key] = hint
        return hints

    def _summarize_nodes(self, tree: ReActSearchTree) -> Tuple[Dict[str, Any], Tuple[Optional[int], Optional[float]]]:
        nodes_index: Dict[str, Any] = {}
        best_step_id: Optional[int] = None
        best_value: Optional[float] = None
        for node in tree.values():
            entry = self._summarize_node(node)
            nodes_index[str(node.step_id)] = entry
            robustness = entry.get("result", {}).get("robustness")
            if robustness is None:
                continue
            if best_value is None or robustness < best_value:
                best_value = robustness
                best_step_id = node.step_id
        return nodes_index, (best_step_id, best_value)

    def _summarize_node(self, node) -> Dict[str, Any]:
        payload = dict(node.payload)
        payload.update(
            {
                "step_id": node.step_id,
                "display_step": format_react_step_label(node.step_id),
                "parent_step_id": node.parent_step_id,
            }
        )
        payload.pop("node_id", None)
        payload.pop("parent_id", None)
        return payload

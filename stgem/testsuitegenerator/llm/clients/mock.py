"""Deterministic mock client used by tests and offline runs."""

from __future__ import annotations

import copy
import json
import random
import uuid
from typing import Any, Dict, Mapping, Sequence, Tuple

from stgem.features import FeatureVector
from stgem.testsuitegenerator.llm.react_types import parse_react_step_id

from .base import ClientResult, ClientUsage, register_client


class MockReActClient:
    """Drop-in replacement for the legacy in-module mock client."""

    name = "mock"

    def __init__(self, parameters: Mapping[str, Any] | None = None) -> None:
        params = dict(parameters or {})
        seed = int(params.get("seed", 0))
        self._reason_rng = random.Random(seed)
        self._act_rng = random.Random(seed + 37)
        self.parameters: Dict[str, Any] = {
            "run_id": params.get("run_id") or uuid.uuid4().hex[:12],
            "log_jsonl_path": params.get("log_jsonl_path"),
        }
        self.parameters.update(params)
        self._driver: Any | None = None
        self._feature_bounds: Dict[Tuple[str, ...], Tuple[float, float]] = {}

    def attach_driver(self, driver: Any) -> None:
        self._driver = driver
        self._feature_bounds = self._extract_feature_bounds(driver)

    # ------------------------------------------------------------------
    # Public API (Reason→Act, Reason-only, Act-only)
    # ------------------------------------------------------------------
    def reason(self, context: Mapping[str, Any]) -> ClientResult:
        payload = self._reason_payload(context)
        return ClientResult(
            payload=payload,
            metadata={"provider": self.name, "mode": "reason"},
            usage=ClientUsage(calls=1),
        )

    def act(self, context: Mapping[str, Any]) -> ClientResult:
        payload = self._act_payload(context)
        return ClientResult(
            payload=payload,
            metadata={"provider": self.name, "mode": "act"},
            usage=ClientUsage(calls=1),
        )

    # ------------------------------------------------------------------
    # Original helper implementations (mostly untouched)
    # ------------------------------------------------------------------
    def _reason_payload(self, context: Mapping[str, Any]) -> Dict[str, Any]:
        tree_size = context.get("tree_size", 0)
        explore_bias = context.get("explore_bias", 0.2)
        nodes_index = context.get("nodes_index") or {}
        has_history = bool(nodes_index)
        explore = tree_size == 0 or not has_history or self._reason_rng.random() < explore_bias
        rationale: str
        if explore:
            rationale = "Tree sparse or exploration bias triggered."
            return {
                "Reasoning": {
                    "explore": True,
                    "rationale": rationale,
                    "step_id": None,
                    "step_id_reason": None,
                },
            }

        parent_id = self._select_parent_id(context)
        rationale = f"History indicates ReAct Loop Step {parent_id} is promising; refining it."
        return {
            "Reasoning": {
                "explore": False,
                "rationale": rationale,
                "step_id": parent_id,
                "step_id_reason": rationale,
            },
        }

    def _act_payload(self, node_context: Mapping[str, Any]) -> Dict[str, Any]:
        parent_id = self._select_parent_id(node_context)
        candidate = self._make_candidate(parent_id, node_context)
        return {"candidates": [candidate]}

    def _select_parent_id(self, context: Mapping[str, Any]) -> int | None:
        nodes_index: Dict[str, Any] = context.get("nodes_index", {})  # type: ignore[assignment]
        step_ids = [parse_react_step_id(token) for token in nodes_index.keys()]
        step_ids = [step for step in step_ids if step not in (None, 0)]
        if step_ids:
            return int(self._act_rng.choice(step_ids))
        fallback = parse_react_step_id(context.get("root_parent_id"))
        return fallback

    def _make_candidate(self, parent_id: int | None, context: Mapping[str, Any]) -> Dict[str, Any]:
        nodes_index: Dict[str, Any] = context.get("nodes_index", {})  # type: ignore[assignment]
        base_input = self._resolve_base_input(parent_id, nodes_index)
        tweaked_input = self._perturb_until_unique(base_input, nodes_index)
        return {
            "parent_id": parent_id,
            "input_candidates": tweaked_input,
            "comment": "Mock LLM refinement",
        }

    def _resolve_base_input(
        self,
        parent_id: int | None,
        nodes_index: Mapping[str, Any],
    ) -> Dict[str, Any]:
        payload = self._lookup_node_payload(nodes_index, parent_id)
        candidate = self._extract_input(payload)
        if candidate:
            return candidate
        for node_payload in nodes_index.values():
            extracted = self._extract_input(node_payload)
            if extracted:
                return extracted
        return {}

    def _lookup_node_payload(
        self,
        nodes_index: Mapping[str, Any],
        parent_id: int | None,
    ) -> Mapping[str, Any] | None:
        if parent_id is None:
            return None
        token = str(parent_id)
        payload = nodes_index.get(token)
        if payload is not None:
            return payload
        for entry in nodes_index.values():
            if not isinstance(entry, Mapping):
                continue
            step_token = entry.get("step_id")
            if parse_react_step_id(step_token) == parent_id:
                return entry
        return None

    def _extract_input(self, payload: Any) -> Dict[str, Any]:
        if not isinstance(payload, Mapping):
            return {}
        raw = payload.get("payload") if isinstance(payload.get("payload"), Mapping) else payload
        input_block = raw.get("input") if isinstance(raw, Mapping) else None
        if isinstance(input_block, Mapping) and input_block:
            return self._to_plain_dict(input_block)
        return {}

    def _perturb_until_unique(
        self,
        base_input: Dict[str, Any],
        nodes_index: Mapping[str, Any],
    ) -> Dict[str, Any]:
        signatures = self._input_signatures(nodes_index)
        if not signatures:
            return self._perturb_input(base_input)
        available_inputs = self._all_inputs(nodes_index)
        bounds = dict(self._feature_bounds)
        if not bounds:
            bounds = self._history_bounds(nodes_index)
        else:
            fallback_bounds = self._history_bounds(nodes_index)
            for path, limit in fallback_bounds.items():
                bounds.setdefault(path, limit)
        candidate = self._clamp_to_bounds(
            self._perturb_input(base_input or self._act_rng.choice(available_inputs), bounds),
            bounds,
        )
        attempt = 0
        while signatures and self._signature(candidate) in signatures and attempt < 5:
            new_base = self._act_rng.choice(available_inputs) if available_inputs else base_input
            candidate = self._clamp_to_bounds(self._perturb_input(new_base, bounds), bounds)
            attempt += 1
        if signatures and self._signature(candidate) in signatures and available_inputs:
            fallback_base = self._blend_inputs(available_inputs)
            candidate = self._clamp_to_bounds(self._perturb_input(fallback_base, bounds), bounds)
        return candidate

    def _perturb_input(
        self,
        input_dict: Dict[str, Any],
        bounds: Mapping[Tuple[str, ...], Tuple[float, float]] | None = None,
    ) -> Dict[str, Any]:
        if not input_dict:
            return {}
        tweaked = copy.deepcopy(input_dict)
        changed = False

        def _perturb(value: Any, path: Tuple[str, ...]) -> Any:
            nonlocal changed
            if isinstance(value, bool):
                return value
            if isinstance(value, int):
                return value
            if isinstance(value, float):
                span = 0.0002
                delta = (self._act_rng.random() - 0.5) * 2.0 * span
                if delta != 0.0:
                    changed = True
                adjusted = value + delta
                if bounds:
                    adjusted = self._respect_bounds(adjusted, path, bounds, delta, value)
                return adjusted
            if isinstance(value, list):
                return [_perturb(elem, path + (str(idx),)) for idx, elem in enumerate(value)]
            if isinstance(value, dict):
                return {k: _perturb(v, path + (str(k),)) for k, v in value.items()}
            return value

        for key, value in tweaked.items():
            tweaked[key] = _perturb(value, (str(key),))

        if not changed:
            for key, value in tweaked.items():
                if isinstance(value, (int, float)):
                    base_value = float(value)
                    direction = -1 if base_value >= 0 else 1
                    epsilon = max(self._act_rng.random() * 1e-4, 1e-6)
                    fallback_delta = direction * epsilon
                    candidate_value = base_value + fallback_delta
                    if bounds:
                        candidate_value = self._respect_bounds(
                            candidate_value,
                            (str(key),),
                            bounds,
                            fallback_delta,
                            base_value,
                        )
                    tweaked[key] = candidate_value
                    break
        return tweaked

    def _input_signatures(self, nodes_index: Mapping[str, Any]) -> set[str]:
        signatures: set[str] = set()
        for payload in nodes_index.values():
            extracted = self._extract_input(payload)
            if not extracted:
                continue
            signatures.add(self._signature(extracted))
        return signatures

    def _all_inputs(self, nodes_index: Mapping[str, Any]) -> Sequence[Dict[str, Any]]:
        inputs: list[Dict[str, Any]] = []
        for payload in nodes_index.values():
            extracted = self._extract_input(payload)
            if extracted:
                inputs.append(copy.deepcopy(extracted))
        if not inputs:
            inputs.append({})
        return inputs

    def _blend_inputs(self, inputs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not inputs:
            return {}
        first = copy.deepcopy(self._act_rng.choice(inputs))
        second = copy.deepcopy(self._act_rng.choice(inputs))

        def _blend(val_a: Any, val_b: Any) -> Any:
            if isinstance(val_a, (int, float)) and isinstance(val_b, (int, float)):
                weight = self._act_rng.random()
                return (val_a * weight) + (val_b * (1 - weight))
            if isinstance(val_a, list) and isinstance(val_b, list) and val_a and val_b:
                return [
                    _blend(val_a[min(i, len(val_a) - 1)], val_b[min(i, len(val_b) - 1)])
                    for i in range(max(len(val_a), len(val_b)))
                ]
            if isinstance(val_a, dict) and isinstance(val_b, dict):
                keys = set(val_a.keys()) | set(val_b.keys())
                blended: Dict[str, Any] = {}
                for key in keys:
                    blended[key] = _blend(val_a.get(key), val_b.get(key))
                return blended
            return val_a if val_a is not None else val_b

        return _blend(first, second)

    def _extract_feature_bounds(self, driver: Any | None) -> Dict[Tuple[str, ...], Tuple[float, float]]:
        if driver is None:
            return {}
        search_space = getattr(driver, "search_space", None)
        if search_space is None:
            return {}
        template = getattr(search_space, "input_vector", None)
        if not isinstance(template, FeatureVector):
            return {}
        bounds: Dict[Tuple[str, ...], Tuple[float, float]] = {}
        self._collect_feature_bounds(template, (), bounds)
        return bounds

    def _collect_feature_bounds(
        self,
        feature: FeatureVector | Any,
        path: Tuple[str, ...],
        bounds: Dict[Tuple[str, ...], Tuple[float, float]],
    ) -> None:
        if isinstance(feature, FeatureVector):
            for child in feature.features:
                self._collect_feature_bounds(child, path + (child.name,), bounds)
            return
        range_info = getattr(feature, "range", None)
        if isinstance(range_info, (list, tuple)) and len(range_info) == 2:
            try:
                lower = float(range_info[0])
                upper = float(range_info[1])
            except (TypeError, ValueError):
                return
            bounds[path] = (lower, upper)

    def _history_bounds(self, nodes_index: Mapping[str, Any]) -> Dict[Tuple[str, ...], Tuple[float, float]]:
        bounds: Dict[Tuple[str, ...], Tuple[float, float]] = {}
        for payload in nodes_index.values():
            extracted = self._extract_input(payload)
            if extracted:
                self._accumulate_bounds(extracted, (), bounds)
        return bounds

    def _accumulate_bounds(
        self,
        value: Any,
        path: Tuple[str, ...],
        bounds: Dict[Tuple[str, ...], Tuple[float, float]],
    ) -> None:
        if isinstance(value, bool):
            return
        if isinstance(value, (int, float)):
            numeric = float(value)
            current = bounds.get(path)
            if current is None:
                bounds[path] = (numeric, numeric)
            else:
                bounds[path] = (min(current[0], numeric), max(current[1], numeric))
            return
        if isinstance(value, Mapping):
            for key, child in value.items():
                self._accumulate_bounds(child, path + (str(key),), bounds)
            return
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for index, child in enumerate(value):
                self._accumulate_bounds(child, path + (str(index),), bounds)

    def _clamp_to_bounds(
        self,
        payload: Mapping[str, Any],
        bounds: Mapping[Tuple[str, ...], Tuple[float, float]],
    ) -> Dict[str, Any]:
        if not payload or not bounds:
            return dict(payload)

        def _clamp(value: Any, path: Tuple[str, ...]) -> Any:
            if isinstance(value, Mapping):
                return {key: _clamp(child, path + (str(key),)) for key, child in value.items()}
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                return [_clamp(child, path + (str(idx),)) for idx, child in enumerate(value)]
            if isinstance(value, bool) or isinstance(value, int):
                return value
            if isinstance(value, float):
                limit = bounds.get(path)
                if limit is None:
                    return value
                lower, upper = limit
                if lower > upper:
                    lower, upper = upper, lower
                if lower == upper:
                    return value
                return min(max(value, lower), upper)
            return value

        return _clamp(dict(payload), ())

    def _respect_bounds(
        self,
        value: float,
        path: Tuple[str, ...],
        bounds: Mapping[Tuple[str, ...], Tuple[float, float]],
        delta: float,
        original: float,
    ) -> float:
        limit = bounds.get(path)
        if limit is None:
            return value
        lower, upper = limit
        if lower > upper:
            lower, upper = upper, lower
        span = upper - lower
        if span <= 0:
            return value
        if lower <= value <= upper:
            return value
        inset = max(min(abs(delta), span * 0.05), span * 0.001, 1e-6)
        inset = min(inset, span / 2)
        if value < lower:
            return lower + inset
        if value > upper:
            return upper - inset
        return min(max(original, lower), upper)

    def _signature(self, payload: Mapping[str, Any]) -> str:
        try:
            return json.dumps(self._normalize_value(payload), sort_keys=True)
        except TypeError:
            return repr(payload)

    def _normalize_value(self, value: Any) -> Any:
        if hasattr(value, "tolist"):
            try:
                return self._normalize_value(value.tolist())
            except Exception:  # pragma: no cover - best effort
                pass
        if isinstance(value, dict):
            return {str(k): self._normalize_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._normalize_value(v) for v in value]
        return value

    def _to_plain_dict(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        plain: Dict[str, Any] = {}
        for key, value in payload.items():
            plain[key] = self._to_plain_value(value)
        return plain

    def _to_plain_value(self, value: Any) -> Any:
        if hasattr(value, "tolist"):
            try:
                return value.tolist()
            except Exception:  # pragma: no cover - best effort
                return value
        if isinstance(value, Mapping):
            return {k: self._to_plain_value(v) for k, v in value.items()}
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return [self._to_plain_value(v) for v in value]
        return value


register_client("mock", MockReActClient)
register_client("default", MockReActClient)

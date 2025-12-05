"""Mock LLM generator facade for ReAct."""

from __future__ import annotations

import copy
import json
import logging
import random
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

try:  # pragma: no cover - optional dependency but typically present
    import numpy as np
except ImportError:  # pragma: no cover - numpy always available in full setup
    np = None  # type: ignore

from stgem.features import FeatureVector
from .react_prompt_builder import ReactPromptBuilder, PromptBundle


LOGGER = logging.getLogger(__name__)


class MockLLMClient:
    """Deterministic mock that mimics JSON responses from an LLM."""

    def __init__(self, seed: int) -> None:
        self._reason_rng = random.Random(seed)
        self._act_rng = random.Random(seed + 37)
        self.parameters: Dict[str, Any] = {
            "run_id": uuid.uuid4().hex[:12],
            "log_jsonl_path": None,
        }
        self._driver: Any | None = None
        self._feature_bounds: Dict[Tuple[str, ...], Tuple[float, float]] = {}

    def attach_driver(self, driver: Any) -> None:
        self._driver = driver
        self._feature_bounds = self._extract_feature_bounds(driver)

    def reason_and_act(self, context: Dict[str, Any]) -> Dict[str, Any]:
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
                    "parent_node_id": None,
                    "parent_node_reason": None,
                },
                "Acting": {"candidates": []},
            }

        parent_id = self._select_parent_id(context)
        candidate = self._make_candidate(parent_id, context)
        rationale = f"History indicates node {parent_id} is promising; refining it."
        return {
            "Reasoning": {
                "explore": False,
                "rationale": rationale,
                "parent_node_id": parent_id,
                "parent_node_reason": rationale,
            },
            "Acting": {"candidates": [candidate]},
        }

    def act(self, node_context: Dict[str, Any]) -> List[Dict[str, Any]]:
        parent_id = self._select_parent_id(node_context)
        candidate = self._make_candidate(parent_id, node_context)
        return [candidate]

    def _select_parent_id(self, context: Mapping[str, Any]) -> str:
        nodes_index: Dict[str, Any] = context.get("nodes_index", {})  # type: ignore[assignment]
        node_ids = [node_id for node_id in nodes_index.keys() if isinstance(node_id, str)]
        if node_ids:
            return self._act_rng.choice(node_ids)
        return str(context.get("root_parent_id", "0"))

    def _make_candidate(self, parent_id: str, context: Mapping[str, Any]) -> Dict[str, Any]:
        nodes_index: Dict[str, Any] = context.get("nodes_index", {})  # type: ignore[assignment]
        base_input = self._resolve_base_input(parent_id, nodes_index)
        tweaked_input = self._perturb_until_unique(base_input, nodes_index)
        return {
            "parent_id": parent_id,
            "input_parameters": tweaked_input,
            "comment": "Mock LLM refinement",
        }

    def _resolve_base_input(
        self,
        parent_id: str,
        nodes_index: Mapping[str, Any],
    ) -> Dict[str, Any]:
        payload = nodes_index.get(parent_id)
        candidate = self._extract_input(payload)
        if candidate:
            return candidate
        for node_payload in nodes_index.values():
            extracted = self._extract_input(node_payload)
            if extracted:
                return extracted
        return {}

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

    def _all_inputs(self, nodes_index: Mapping[str, Any]) -> List[Dict[str, Any]]:
        inputs: List[Dict[str, Any]] = []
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
                return [_blend(val_a[min(i, len(val_a) - 1)], val_b[min(i, len(val_b) - 1)]) for i in range(max(len(val_a), len(val_b)))]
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
        # Value is NaN or unexpected; fall back to original within bounds.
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


@dataclass
class LLMG_React:
    """LLM-based exploitation tool (mock implementation)."""

    client_parameters: Dict[str, Any]
    prompt_parameters: Dict[str, Any] | None = None
    prompt_builder: ReactPromptBuilder | None = field(init=False, default=None)
    _interaction_counter: int = field(init=False, default=0)
    _log_path: Path | None = field(init=False, default=None)
    _transcript_dir: Path | None = field(init=False, default=None)
    _write_interaction_transcripts: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.client_parameters = self.client_parameters or {}
        self.prompt_parameters = self.prompt_parameters or {}
        seed = int(self.client_parameters.get("seed", 0))
        self.client = MockLLMClient(seed)
        if "run_id" in self.client_parameters:
            self.client.parameters["run_id"] = self.client_parameters["run_id"]
        if "log_jsonl_path" in self.client_parameters:
            self.client.parameters["log_jsonl_path"] = self.client_parameters["log_jsonl_path"]
        self.prompt_builder = ReactPromptBuilder(self.prompt_parameters)
        self._write_interaction_transcripts = bool(self.prompt_parameters.get("write_interaction_transcripts", False))
        self._log_path = self._ensure_log_path()

    def attach_driver(self, driver: Any) -> None:
        if self.prompt_builder is not None:
            self.prompt_builder.attach_driver(driver)
        if hasattr(self, "client") and hasattr(self.client, "attach_driver"):
            self.client.attach_driver(driver)

    def reason_and_act(self, context: Dict[str, Any]) -> Dict[str, Any]:
        enriched_context, bundle = self._prepare_reason_context(context)
        raw_response = self.client.reason_and_act(enriched_context)
        response = self._coerce_reason_and_act_payload(raw_response)
        self._log_interaction(
            "reason_and_act",
            bundle,
            response,
            enriched_context,
            raw_response=raw_response,
        )
        return response

    def reason(self, context: Dict[str, Any]) -> Dict[str, Any]:
        enriched_context, bundle = self._prepare_reason_context(context)
        raw_response = self.client.reason_and_act(enriched_context)
        response = self._coerce_reason_and_act_payload(raw_response)
        reasoning = response.get("Reasoning", {})
        self._log_interaction(
            "reason",
            bundle,
            reasoning,
            enriched_context,
            raw_response=raw_response,
        )
        return reasoning

    def act(self, node_context: Dict[str, Any]) -> List[Dict[str, Any]]:
        enriched_context, bundle = self._prepare_act_context(node_context)
        raw_response = self.client.act(enriched_context)
        response = self._coerce_act_payload(raw_response)
        self._log_interaction(
            "act",
            bundle,
            response,
            enriched_context,
            raw_response=raw_response,
        )
        return response

    # ------------------------------------------------------------------
    # Prompt prep helpers
    # ------------------------------------------------------------------
    def _prepare_reason_context(self, context: Dict[str, Any]) -> Tuple[Dict[str, Any], PromptBundle | None]:
        enriched = dict(context)
        enriched.setdefault("explore_bias", self.prompt_parameters.get("explore_bias", 0.2))
        if self.prompt_builder is None:
            return enriched, None
        bundle = self.prompt_builder.build_reason_prompt(enriched)
        self._embed_prompt(enriched, bundle)
        return enriched, bundle

    def _prepare_act_context(self, node_context: Dict[str, Any]) -> Tuple[Dict[str, Any], PromptBundle | None]:
        enriched = dict(node_context)
        if self.prompt_builder is None:
            return enriched, None
        bundle = self.prompt_builder.build_act_prompt(enriched)
        self._embed_prompt(enriched, bundle)
        return enriched, bundle

    @staticmethod
    def _embed_prompt(container: Dict[str, Any], bundle: PromptBundle | None) -> None:
        if bundle is None:
            return
        container["prompt_text"] = bundle.prompt
        container["prompt_instructions"] = bundle.instructions
        container["prompt_metadata"] = bundle.metadata

    # ------------------------------------------------------------------
    # Lightweight payload coercion helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _coerce_reason_and_act_payload(payload: Any) -> Dict[str, Any]:
        if not isinstance(payload, Mapping):
            return {"Reasoning": {}, "Acting": {"candidates": []}}
        reasoning = payload.get("Reasoning")
        acting = payload.get("Acting")
        if not isinstance(reasoning, Mapping):
            reasoning = {}
        if not isinstance(acting, Mapping):
            acting = {"candidates": []}
        candidates = acting.get("candidates") if isinstance(acting, Mapping) else None
        if not isinstance(candidates, list):
            acting = dict(acting)
            acting["candidates"] = []
        return {"Reasoning": dict(reasoning), "Acting": dict(acting)}

    @staticmethod
    def _coerce_act_payload(payload: Any) -> List[Dict[str, Any]]:
        if isinstance(payload, Mapping):
            candidates = payload.get("candidates")
        elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
            candidates = payload
        else:
            return []
        normalized: List[Dict[str, Any]] = []
        if isinstance(candidates, Sequence) and not isinstance(candidates, (str, bytes)):
            for entry in candidates:
                if isinstance(entry, Mapping):
                    normalized.append({key: value for key, value in entry.items()})
        return normalized

    # ------------------------------------------------------------------
    # Logging hooks (implemented next)
    # ------------------------------------------------------------------
    def _log_interaction(
        self,
        prompt_type: str,
        bundle: PromptBundle | None,
        response: Any,
        context: Dict[str, Any],
        *,
        raw_response: Any | None = None,
    ) -> None:
        log_path = self._log_path or self._ensure_log_path()
        if log_path is None:
            return
        self._interaction_counter += 1
        prompt_text = bundle.prompt if bundle else context.get("prompt_text")
        instructions = bundle.instructions if bundle else context.get("prompt_instructions")
        record = {
            "ts": time.time(),
            "run_id": self.client.parameters.get("run_id"),
            "id": self._interaction_counter,
            "step_index": context.get("step_index"),
            "prompt_type": prompt_type,
            "prompt_text": prompt_text,
            "prompt_instructions": instructions,
            "response": response,
            "context_snapshot": self._context_snapshot(context, bundle),
        }
        if raw_response is not None:
            record["raw_response"] = raw_response
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, default=_json_fallback))
                handle.write("\n")
        except Exception:  # pylint: disable=broad-except
            LOGGER.exception("Failed to persist LLM interaction (step=%s, prompt_type=%s)", record.get("step_index"), prompt_type)
            return
        self._write_transcript(record)

    def _context_snapshot(self, context: Dict[str, Any], bundle: PromptBundle | None) -> Dict[str, Any]:
        snapshot_keys = (
            "tree_size",
            "promising_node_id",
            "node_id",
            "parent_id",
            "explore_bias",
            "step_index",
        )
        snapshot = {key: context.get(key) for key in snapshot_keys if key in context}
        nodes_index = context.get("nodes_index")
        if isinstance(nodes_index, dict):
            snapshot["nodes_index_size"] = len(nodes_index)
        if bundle is not None:
            snapshot["prompt_metadata"] = bundle.metadata
        elif "prompt_metadata" in context:
            snapshot["prompt_metadata"] = context.get("prompt_metadata")
        return snapshot

    def _write_transcript(self, record: Dict[str, Any]) -> None:
        if not self._write_interaction_transcripts:
            return
        transcript_dir = self._transcript_dir
        log_path = self._log_path
        if transcript_dir is None:
            if log_path is None:
                return
            transcript_dir = log_path.parent / "parsed" / "llm_calls"
            self._transcript_dir = transcript_dir
        try:
            transcript_dir.mkdir(parents=True, exist_ok=True)
        except Exception:  # pylint: disable=broad-except
            return
        step_idx = record.get("step_index")
        step_stub = f"step_{int(step_idx):04d}_" if isinstance(step_idx, int) else ""
        filename = transcript_dir / f"{step_stub}interaction_{record['id']:04d}.txt"
        prompt_text = record.get("prompt_text") or ""
        instructions = record.get("prompt_instructions") or ""
        response_text = self._safe_json(record.get("response"))
        context_text = self._safe_json(record.get("context_snapshot"))
        lines = [
            f"timestamp: {record.get('ts')}",
            f"run_id: {record.get('run_id')}",
            f"interaction_id: {record.get('id')}",
            f"prompt_type: {record.get('prompt_type')}",
            "",
            "--- PROMPT INSTRUCTIONS ---",
            instructions,
            "",
            "--- PROMPT TEXT ---",
            prompt_text or "<none>",
            "",
            "--- RESPONSE ---",
            response_text,
            "",
            "--- CONTEXT SNAPSHOT ---",
            context_text,
        ]
        try:
            filename.write_text("\n".join(lines), encoding="utf-8")
        except Exception:  # pylint: disable=broad-except
            return

    @staticmethod
    def _safe_json(payload: Any) -> str:
        try:
            return json.dumps(payload, indent=2, ensure_ascii=False)
        except Exception:  # pylint: disable=broad-except
            return repr(payload)

    def _ensure_log_path(self) -> Path | None:
        path_value = self.client.parameters.get("log_jsonl_path")
        log_path = Path(path_value) if path_value else self._default_log_path()
        if log_path is None:
            return None
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception:  # pylint: disable=broad-except
            pass
        self.client.parameters["log_jsonl_path"] = str(log_path)
        self._log_path = log_path
        return log_path

    def _default_log_path(self) -> Path | None:
        run_id = self.client.parameters.get("run_id") or uuid.uuid4().hex[:12]
        base_dir_value = self.prompt_parameters.get("log_base_dir", "runs/react_llm_logs")
        base_dir = Path(base_dir_value)
        use_subdir = bool(self.prompt_parameters.get("use_uuid_subdir", True))
        filename_template = self.prompt_parameters.get("interaction_log_filename", "llm_interactions.jsonl")
        log_dir = base_dir / run_id if use_subdir else base_dir
        filename = filename_template
        if not use_subdir:
            try:
                filename = filename_template.format(run_id=run_id)
            except Exception:  # pylint: disable=broad-except
                filename = filename_template
        return log_dir / filename


def _json_fallback(value: Any) -> Any:
    if np is not None:
        if isinstance(value, np.ndarray):  # type: ignore[arg-type]
            return value.tolist()
        if isinstance(value, (np.generic,)):  # covers scalars such as np.float64
            return value.item()
    if isinstance(value, set):
        return list(value)
    if isinstance(value, Path):
        return str(value)
    return repr(value)

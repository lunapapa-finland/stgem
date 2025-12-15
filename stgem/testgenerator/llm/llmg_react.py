"""LLM generator facade for the ReAct loop."""

from __future__ import annotations

import json
import logging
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
from stgem.testsuitegenerator.llm.clients import ReActClientAdapter
from stgem.testsuitegenerator.llm.clients.base import ClientResult
from stgem.testsuitegenerator.llm.react_types import parse_react_step_id
from .react_prompt_builder import ReactPromptBuilder, PromptBundle


LOGGER = logging.getLogger(__name__)


@dataclass
class LLMG_React:
    """LLM-based exploitation tool with pluggable clients."""

    client_parameters: Dict[str, Any]
    prompt_parameters: Dict[str, Any] | None = None
    prompt_builder: ReactPromptBuilder | None = field(init=False, default=None)
    client: ReActClientAdapter | None = field(init=False, default=None)
    _interaction_counter: int = field(init=False, default=0)
    _log_path: Path | None = field(init=False, default=None)
    _transcript_dir: Path | None = field(init=False, default=None)
    _write_interaction_transcripts: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.client_parameters = dict(self.client_parameters or {})
        self.prompt_parameters = self.prompt_parameters or {}
        seed = int(self.client_parameters.get("seed", 0))
        self.client_parameters.setdefault("seed", seed)
        self.client_parameters.setdefault("run_id", uuid.uuid4().hex[:12])
        self.client = ReActClientAdapter(self.client_parameters)
        self.prompt_builder = ReactPromptBuilder(self.prompt_parameters)
        self._write_interaction_transcripts = bool(self.prompt_parameters.get("write_interaction_transcripts", False))
        self._log_path = self._ensure_log_path()

    def attach_driver(self, driver: Any) -> None:
        if self.prompt_builder is not None:
            self.prompt_builder.attach_driver(driver)
        if hasattr(self, "client") and hasattr(self.client, "attach_driver"):
            self.client.attach_driver(driver)

    def reason(self, context: Dict[str, Any]) -> Dict[str, Any]:
        enriched_context, bundle = self._prepare_reason_context(context)
        enriched_context.setdefault("stage", "reason")
        result = self.client.reason(enriched_context) if self.client else None
        payload = result.payload if result is not None else {}
        reasoning = self._coerce_reason_payload(payload)
        self._log_interaction(
            "reason",
            bundle,
            {"Reasoning": reasoning},
            enriched_context,
            client_result=result,
        )
        return reasoning

    def act(self, node_context: Dict[str, Any]) -> List[Dict[str, Any]]:
        enriched_context, bundle = self._prepare_act_context(node_context)
        enriched_context.setdefault("stage", "act")
        nodes_index = enriched_context.get("nodes_index")
        nodes_count = len(nodes_index) if isinstance(nodes_index, Mapping) else 0
        LOGGER.warning(
            "LLMG_React.act entering (step_index=%s, nodes_index_size=%s)",
            enriched_context.get("step_index"),
            nodes_count,
        )
        prompt_text = enriched_context.get("prompt_text")
        if bundle is None or not prompt_text:
            LOGGER.error(
                "LLMG_React.act missing prompt bundle (bundle=%s, prompt_present=%s); skipping LLM call",
                bool(bundle),
                bool(prompt_text),
            )
            self._log_interaction(
                "act",
                bundle,
                [],
                enriched_context,
                raw_response={"error": "act_prompt_missing", "nodes_index_size": nodes_count},
            )
            return []

        result = self.client.act(enriched_context) if self.client else None
        payload = result.payload if result is not None else []
        response = self._coerce_act_payload(payload)
        LOGGER.warning(
            "LLMG_React.act completed (candidates=%d, client_result=%s)",
            len(response),
            "yes" if result is not None else "no",
        )
        self._log_interaction(
            "act",
            bundle,
            response,
            enriched_context,
            client_result=result,
        )
        return response

    def drain_client_events(self) -> List[Dict[str, Any]]:
        if self.client is None:
            return []
        events = self.client.drain_events()
        return [event.to_dict() for event in events]

    def client_usage_totals(self) -> Dict[str, Any]:
        if self.client is None:
            return {}
        return self.client.usage_totals().to_dict()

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
        schema_snapshot = self.prompt_builder.last_input_schema()
        if schema_snapshot is not None:
            enriched["input_schema"] = schema_snapshot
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
    def _coerce_reason_payload(payload: Any) -> Dict[str, Any]:
        if not isinstance(payload, Mapping):
            return {}
        reasoning = payload.get("Reasoning") if "Reasoning" in payload else payload
        if isinstance(reasoning, Mapping):
            return {key: value for key, value in reasoning.items()}
        return {}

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
        client_result: ClientResult | None = None,
    ) -> None:
        log_path = self._log_path or self._ensure_log_path()
        if log_path is None:
            return
        self._interaction_counter += 1
        prompt_text = bundle.prompt if bundle else context.get("prompt_text")
        instructions = bundle.instructions if bundle else context.get("prompt_instructions")
        record = {
            "ts": time.time(),
            "run_id": self.client_parameters.get("run_id"),
            "id": self._interaction_counter,
            "step_index": context.get("step_index"),
            "prompt_type": prompt_type,
            "prompt_text": prompt_text,
            "prompt_instructions": instructions,
            "response": response,
            "context_snapshot": self._context_snapshot(context, bundle),
        }
        if client_result is not None:
            record["raw_response"] = self._client_result_snapshot(client_result)
        elif raw_response is not None:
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
            "promising_step_id",
            "step_id",
            "parent_step_id",
            "target_step_id",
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
        path_value = self.client_parameters.get("log_jsonl_path")
        log_path = Path(path_value) if path_value else self._default_log_path()
        if log_path is None:
            return None
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception:  # pylint: disable=broad-except
            pass
        self.client_parameters["log_jsonl_path"] = str(log_path)
        if self.client is not None:
            self.client.parameters["log_jsonl_path"] = str(log_path)
        self._log_path = log_path
        return log_path

    def _default_log_path(self) -> Path | None:
        run_id = self.client_parameters.get("run_id") or uuid.uuid4().hex[:12]
        self.client_parameters["run_id"] = run_id
        if self.client is not None:
            self.client.parameters["run_id"] = run_id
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

    @staticmethod
    def _client_result_snapshot(result: ClientResult) -> Dict[str, Any]:
        snapshot: Dict[str, Any] = {}
        if result.metadata:
            snapshot["metadata"] = dict(result.metadata)
        if result.payload is not None:
            snapshot["payload"] = result.payload
        usage = getattr(result, "usage", None)
        if usage is not None:
            snapshot["usage"] = usage.to_dict()
        return snapshot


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

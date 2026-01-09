"""Replay LLM client that reuses previously logged generations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stgem.testgenerator.llm.base_client import LLMClientBase


class ReplayLLMClient(LLMClientBase):
    """Client that replays responses from a ledger rather than calling a model."""

    def __init__(self, ledger_path: str, parameters: dict | None = None) -> None:
        # Avoid pulling default LLM parameters (which expect a specific identifier format) when replaying.
        safe_params = {
            "model_type": "replay",
            "model": "replay",
            "log_base_dir": "./",
            "use_uuid_subdir": False,
        }
        if parameters:
            safe_params.update(parameters)
        super().__init__(parameters=safe_params)

        self.ledger_path = Path(ledger_path)
        self.source_run_uuid = parameters.get("source_run_uuid") if parameters else None

        self._records = self._load()
        # If not provided, infer the source run UUID from the ledger header for lookup, while allowing
        # the caller to keep a distinct run UUID for the replay itself.
        if not self.source_run_uuid:
            hdr = next((r for r in self._records if isinstance(r, dict) and r.get("type") == "header"), {})
            self.source_run_uuid = hdr.get("run_uuid") or hdr.get("run_id")

        self._responses: list[list[dict[str, Any]]] = self._extract_candidate_batches()
        self._cursor = 0

    def _load(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            raise FileNotFoundError(f"Ledger not found: {self.ledger_path}")
        records: list[dict[str, Any]] = []
        with self.ledger_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records

    def _extract_candidate_batches(self) -> list[list[dict[str, Any]]]:
        batches: list[list[dict[str, Any]]] = []
        for rec in self._records:
            if not isinstance(rec, dict):
                continue
            if rec.get("type") != "iteration":
                continue
            # Only use LLM proposer iterations; stochastic steps do not emit llm_io.
            if rec.get("proposer") != "LLM":
                continue
            # Optional source_run_uuid filter (allows replaying from a different run_uuid).
            if self.source_run_uuid and rec.get("run_uuid") not in (None, self.source_run_uuid):
                continue
            for io in rec.get("llm_io") or []:
                raw = io.get("raw") if isinstance(io, dict) else None
                try:
                    parsed = json.loads(raw) if raw is not None else []
                except Exception:
                    parsed = []
                if isinstance(parsed, list):
                    batches.append(parsed)
                else:
                    batches.append([])
        return batches

    def send_request(self, prompt: str, context: dict[str, Any] | None = None) -> str:  # pragma: no cover - trivial
        context = context or {}
        prompt_type = "replay"

        if self._cursor < len(self._responses):
            candidates = self._responses[self._cursor]
            self._cursor += 1
            self._log_interaction(prompt_type, prompt, {"type": "candidates", "candidates": candidates}, context)
            return json.dumps(candidates, ensure_ascii=False)

        # If the ledger is shorter than the current replay run, surface an empty batch to trigger InteractionFailure upstream
        # instead of crashing the test harness.
        self._log_interaction(prompt_type, prompt, {"type": "candidates", "candidates": []}, context)
        return json.dumps([], ensure_ascii=False)

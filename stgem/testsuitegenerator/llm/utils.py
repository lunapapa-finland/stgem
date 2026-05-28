"""Shared helpers for the LLM stack."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Iterable

from stgem.testgenerator.llm.core.gating import (
    GATE_PASS,
    GATE_SCHEMA,
    GATE_CONSTRAINT,
    GATE_INBATCH,
    GATE_HISTORY,
    compute_batch_size,
    gate_candidate,
    stable_hash,
)
from stgem.testgenerator.llm.core.prompt_utils import (
    rough_token_length,
    truncate_prompt_to_budget,
    truncate_history_for_prompt,
)


class Ledger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.projection_path = self.path.with_name("history.csv")
        self.graph_path = self.path.with_name("history.dot")

    def _log(self, record: dict[str, Any]) -> None:
        stamped = {"ts": time.time(), **record}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(stamped, ensure_ascii=False))
            handle.write("\n")

    def log_header(
        self,
        run_uuid: str,
        run_label: str | None,
        parameters: dict[str, Any],
        constraint_schema: dict[str, Any],
        *,
        toolchain: dict[str, Any] | None = None,
        paths: dict[str, Any] | None = None,
        replay_hint: dict[str, Any] | None = None,
    ) -> None:
        record = {
            "type": "header",
            "run_uuid": run_uuid,
            "run_label": run_label,
            "parameters": parameters,
            "constraint_schema": constraint_schema,
        }
        if toolchain:
            record["toolchain"] = toolchain
        if paths:
            record["paths"] = paths
        if replay_hint:
            record["replay_hint"] = replay_hint
        self._log(record)

    def log_prompt(self, prompt_id: int, prompt: str, context: dict[str, Any]) -> None:
        self._log({"type": "prompt", "prompt_id": prompt_id, "prompt": prompt, "context": context})

    def log_llm_io(self, prompt_id: int, attempt: int, prompt: str, raw: Any, context: dict[str, Any]) -> None:
        self._log({"type": "llm_io", "prompt_id": prompt_id, "attempt": attempt, "prompt": prompt, "raw": raw, "context": context})

    def log_candidates(self, prompt_id: int, candidates: Iterable[dict[str, Any]]) -> None:
        self._log({"type": "candidates", "prompt_id": prompt_id, "candidates": list(candidates)})

    def log_iteration(self, iteration: dict[str, Any]) -> None:
        self._log({"type": "iteration", **iteration})

    def log_projection_row(self, record: dict[str, Any]) -> None:
        header = [
            "k",
            "batch_id",
            "prompt_id",
            "proposal_idx",
            "proposer",
            "lineage_step",
            "rho",
            "est_r",
            "reason",
            "input",
            "metadata",
            "status",
        ]
        new_file = not self.projection_path.exists()
        with self.projection_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if new_file:
                writer.writerow(header)
            writer.writerow(
                [
                    record.get("k"),
                    record.get("batch_id"),
                    record.get("prompt_id"),
                    record.get("proposal_idx"),
                    record.get("proposer"),
                    record.get("lineage_step"),
                    record.get("rho"),
                    record.get("est_r"),
                    record.get("reason"),
                    record.get("input"),
                    record.get("metadata"),
                    record.get("status"),
                ]
            )

__all__ = [
    "Ledger",
    "GATE_PASS",
    "GATE_SCHEMA",
    "GATE_CONSTRAINT",
    "GATE_INBATCH",
    "GATE_HISTORY",
    "stable_hash",
    "rough_token_length",
    "truncate_prompt_to_budget",
    "compute_batch_size",
    "gate_candidate",
    "truncate_history_for_prompt",
]

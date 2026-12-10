"""Shared helpers for the LLM stack."""

from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path
from typing import Any

from stgem.testgenerator.gllmpro.core.gating import (
    GATE_PASS,
    GATE_SCHEMA,
    GATE_CONSTRAINT,
    GATE_INBATCH,
    GATE_HISTORY,
    compute_batch_size,
    gate_candidate,
    stable_hash,
)
from stgem.testgenerator.gllmpro.core.prompt_utils import (
    rough_token_length,
    truncate_prompt_to_budget,
    truncate_history_for_prompt,
)


REDACTED = "<redacted>"

# Keys whose values are credentials, e.g. api_key, OPENAI_API_KEY, x-api-key,
# access_token, Authorization. Deliberately does not match max_tokens or
# env_api_key_var (the name of an environment variable, not its value).
_SECRET_KEY = re.compile(r"^(.*[_-])?(api[_-]?key|token|secret|password|authorization)$", re.IGNORECASE)


def is_secret_key(key: Any) -> bool:
    return isinstance(key, str) and bool(_SECRET_KEY.match(key))


def redact_secrets(value: Any) -> Any:
    """Return a deep copy of value with every credential replaced by REDACTED."""
    if isinstance(value, dict):
        return {
            k: (REDACTED if is_secret_key(k) and v is not None else redact_secrets(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return type(value)(redact_secrets(v) for v in value)
    return value


def restore_redacted(restored: Any, current: Any) -> Any:
    """Undo redact_secrets using the caller's in-memory values.

    Where restored holds REDACTED, take the value from current at the same
    place; if current has none, drop the key so the client falls back to its
    environment variable.
    """
    if not isinstance(restored, dict):
        return restored
    current = current if isinstance(current, dict) else {}
    out = {}
    for k, v in restored.items():
        if v == REDACTED:
            if current.get(k) is not None:
                out[k] = current[k]
        else:
            out[k] = restore_redacted(v, current.get(k))
    return out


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
            # Result folders get shared; never write credentials into them.
            "parameters": redact_secrets(parameters),
            "constraint_schema": constraint_schema,
        }
        if toolchain:
            record["toolchain"] = toolchain
        if paths:
            record["paths"] = paths
        if replay_hint:
            record["replay_hint"] = replay_hint
        self._log(record)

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

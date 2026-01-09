"""Small helpers for replaying a recorded in-loop ledger."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List

from stgem.testsuitegenerator.parameters_inloop import get_LLM_inloop_parameters


def load_ledger_records(path: str | Path) -> List[dict[str, Any]]:
    """Load JSONL ledger entries for offline inspection or tooling."""
    ledger_path = Path(path)
    records: List[dict[str, Any]] = []
    if not ledger_path.exists():
        raise FileNotFoundError(f"Ledger not found: {ledger_path}")
    with ledger_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def build_replay_parameters(ledger_path: str | Path, base_parameters: dict[str, Any] | None = None) -> dict[str, Any]:
    """Produce a parameter block that replays a recorded run via ReplayLLMClient."""
    params = get_LLM_inloop_parameters("default")
    if base_parameters:
        params.update(base_parameters)

    params.setdefault("client_parameters", {})
    params["client_parameters"].update({"model_type": "replay", "ledger_path": str(ledger_path)})

    run_id = f"replay-{Path(ledger_path).stem}"
    params["run_id"] = run_id
    params["run_uuid"] = run_id
    params.setdefault("log_base_dir", str(Path(ledger_path).parent))
    return params


__all__ = ["load_ledger_records", "build_replay_parameters"]

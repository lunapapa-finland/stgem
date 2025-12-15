#!/usr/bin/env python3
"""Standalone helper to parse ReAct telemetry logs.

This script wraps ``stgem.testsuitegenerator.llm.reporting_react.parse_react_run``
so runs can be parsed locally even if the orchestration server is offline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from stgem.testsuitegenerator.llm.reporting_react import parse_react_run


def _load_metadata(path: str | Path | None) -> Dict[str, Any] | None:
    if path is None:
        return None
    metadata_path = Path(path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file '{metadata_path}' does not exist")
    with metadata_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("Metadata JSON must be an object")
        return payload


def _describe_result(result) -> str:
    entries = []
    entries.append(f"observations_csv: {result.observations_csv}")
    entries.append(f"tree_csv: {result.tree_csv}")
    entries.append(f"stl_hints_csv: {result.stl_hints_csv}")
    entries.append(f"exp3_csv: {result.exp3_csv}")
    entries.append(f"best_curve_plot: {result.best_curve_plot}")
    entries.append(f"tree_plot: {result.tree_plot}")
    entries.append(f"per_step_plot: {result.per_step_plot}")
    entries.append(f"per_step_csv: {result.per_step_csv}")
    return "\n".join(entries)


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse ReAct telemetry logs into CSVs and plots.")
    parser.add_argument("run_dir", help="Path to the telemetry run directory (contains steps.jsonl, summary.json, etc.)")
    parser.add_argument(
        "-o",
        "--output-dir",
        help="Destination for parsed artifacts (defaults to <run_dir>/parsed)",
        default=None,
    )
    parser.add_argument(
        "--metadata-json",
        help="Optional JSON file whose contents are attached to the parsed output",
        default=None,
    )
    parser.add_argument(
        "--no-copy-logs",
        help="Skip copying raw JSONL logs into the output directory",
        action="store_true",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory '{run_dir}' does not exist")

    metadata = _load_metadata(args.metadata_json)

    result = parse_react_run(
        run_dir,
        output_dir=args.output_dir,
        metadata=metadata,
        copy_logs=not args.no_copy_logs,
    )
    print(_describe_result(result))


if __name__ == "__main__":
    main()

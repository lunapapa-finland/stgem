"""Telemetry helpers for the ReAct refactor (Phase 6).

This module centralizes all structured logging and post-run analysis utilities
required by Phase 6 of the refactor plan. It exposes lightweight JSONL writers
for Reasoning/Acting traces, tree insertions, STL observation data, and EXP3
arm statistics. It also provides helper functions to reconstruct trees and
compute coarse-grained success metrics once a run finishes.
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
import json
from pathlib import Path
from statistics import median
import time
from typing import Any, Dict, Iterable, Mapping


@dataclass
class ReActTelemetryPaths:
    """Container describing the unified telemetry file destinations."""

    run_dir: Path
    step_sections_log: Path
    validation_log: Path
    summary_path: Path
    run_stats_csv: Path


class ReActTelemetry:
    """Structured JSONL logger plus analysis utilities for the ReAct loop."""

    def __init__(self, logging_config: Mapping[str, Any] | None) -> None:
        cfg = dict(logging_config or {})
        run_dir = Path(cfg.get("run_dir") or cfg.get("method_root") or "./Experiments")
        self.paths = ReActTelemetryPaths(
            run_dir=run_dir,
            step_sections_log=Path(cfg.get("step_sections_log_path") or run_dir / "steps.jsonl"),
            validation_log=Path(cfg.get("validation_log_path") or run_dir / "validation.jsonl"),
            summary_path=Path(cfg.get("summary_path") or run_dir / "summary.json"),
            run_stats_csv=Path(cfg.get("run_stats_csv_path") or run_dir / "run_stats.csv"),
        )
        self.paths.run_dir.mkdir(parents=True, exist_ok=True)
        for path in (
            self.paths.step_sections_log,
            self.paths.validation_log,
            self.paths.summary_path,
            self.paths.run_stats_csv,
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
        self._reset_log_files()
        self._summary_history: list[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Write-side helpers
    # ------------------------------------------------------------------

    def log_step_sections(self, record: Mapping[str, Any]) -> None:
        self._append_jsonl(self.paths.step_sections_log, record)

    def log_validation_event(self, event: Mapping[str, Any]) -> None:
        payload = dict(event)
        payload.setdefault("ts", time.time())
        self._append_jsonl(self.paths.validation_log, payload)

    def write_step_summary(
        self,
        *,
        step_index: int,
        executions: int,
        best_robustness: float | None,
        reward: float,
        budget: int | None,
    ) -> None:
        entry = {
            "step_index": step_index,
            "executions": executions,
            "best_robustness": best_robustness,
            "reward": reward,
        }
        if budget and budget > 0:
            entry["budget_usage"] = min(1.0, executions / budget)
        self._summary_history.append(entry)
        self._persist_summary()

    @property
    def run_id(self) -> str:
        return self.paths.run_dir.name

    def write_run_statistics(self, row: Mapping[str, Any]) -> None:
        fieldnames = list(row.keys())
        with self.paths.run_stats_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow({key: self._csv_safe(row.get(key)) for key in fieldnames})

    # ------------------------------------------------------------------
    # Public analysis helpers
    # ------------------------------------------------------------------

    @staticmethod
    def reconstruct_tree_from_log(step_sections_log_path: str | Path) -> Dict[str, Dict[str, Any]]:
        """Rebuild the tree snapshot directly from the unified step log."""

        nodes: Dict[str, Dict[str, Any]] = {}
        for record in _iter_jsonl(step_sections_log_path):
            acting_outputs = record.get("acting", {}).get("outputs", {})
            for node in acting_outputs.get("tree_nodes", []) or []:
                step_id = node.get("step_id")
                if step_id is None:
                    continue
                payload = dict(node)
                payload.setdefault("step_index", record.get("step_index"))
                nodes[int(step_id) if isinstance(step_id, (int, float)) else step_id] = payload
        return nodes

    @staticmethod
    def compute_success_metrics(
        step_sections_log_path: str | Path,
        *,
        robustness_threshold: float = 0.0,
        budget: int | None = None,
    ) -> Dict[str, Any]:
        total = 0
        success_steps: list[int] = []
        best = None
        for record in _iter_jsonl(step_sections_log_path):
            observing_outputs = record.get("observing", {}).get("outputs", {})
            for observation in observing_outputs.get("observation_records", []) or []:
                total += 1
                robustness = observation.get("robustness")
                if robustness is None:
                    continue
                best = robustness if best is None else min(best, robustness)
                if robustness <= robustness_threshold:
                    step_marker = observation.get("step_index", record.get("step_index", total - 1))
                    try:
                        success_steps.append(int(step_marker) + 1)
                    except Exception:
                        success_steps.append(total)
        success_count = len(success_steps)
        success_rate = (success_count / total) if total else 0.0
        median_execs = median(success_steps) if success_steps else None
        metrics = {
            "total_executions": total,
            "success_rate": success_rate,
            "median_executions_to_success": median_execs,
            "best_robustness": best,
        }
        if budget and budget > 0:
            metrics["budget_usage"] = min(1.0, total / budget)
        return metrics

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _append_jsonl(self, path: Path, record: Mapping[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    def _persist_summary(self) -> None:
        summary_payload = {"steps": self._summary_history}
        with self.paths.summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary_payload, handle, ensure_ascii=True, indent=2)

    def _reset_log_files(self) -> None:
        """Ensure a fresh set of telemetry logs for each run."""

        for target in (
            self.paths.step_sections_log,
            self.paths.validation_log,
            self.paths.summary_path,
            self.paths.run_stats_csv,
        ):
            if target.exists():
                target.unlink()

    @staticmethod
    def _csv_safe(value: Any) -> Any:
        if value is None:
            return ""
        return value


def _iter_jsonl(path: str | Path) -> Iterable[Dict[str, Any]]:
    resolved = Path(path)
    if not resolved.exists():
        return []
    with resolved.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue
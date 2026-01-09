"""Append-only ledger with projection and lineage artifacts."""

from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable, List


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

    def write_lineage_graph(self, history: List[dict[str, Any]]) -> None:
        if not history:
            return

        k_to_parent = {int(item.get("k")): int(item.get("lineage_step", 0)) for item in history if "k" in item}
        k_star = min(history, key=lambda item: (float(item.get("rho", float("inf"))), int(item.get("k", 0))))
        critical: set[int] = set()
        cursor = int(k_star.get("k", 0))
        while cursor in k_to_parent and cursor not in critical:
            critical.add(cursor)
            parent = k_to_parent.get(cursor, 0)
            if parent <= 0:
                break
            cursor = parent

        with self.graph_path.open("w", encoding="utf-8") as handle:
            handle.write("digraph lineage {\n  rankdir=LR;\n")
            for item in history:
                k = int(item.get("k", 0))
                label = f"k={k} rho={item.get('rho')} proposer={item.get('proposer', '')}"
                attrs = [f'label="{label}"']
                if k in critical:
                    attrs.append("color=red")
                    attrs.append("penwidth=2")
                handle.write(f"  n{k} [{', '.join(attrs)}];\n")

            for item in history:
                k = int(item.get("k", 0))
                parent = int(item.get("lineage_step", 0))
                if parent > 0:
                    attrs = " [color=red, penwidth=2]" if k in critical and parent in critical else ""
                    handle.write(f"  n{parent} -> n{k}{attrs};\n")
            handle.write("}\n")

    def render_lineage_plot(self) -> Path | None:
        """Render the lineage DOT to a PNG if graphviz is available."""
        if not self.graph_path.exists():
            return None
        png_path = self.graph_path.with_suffix(".png")
        try:
            subprocess.run(
                ["dot", "-Tpng", str(self.graph_path), "-o", str(png_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            return None
        except subprocess.CalledProcessError:
            return None
        return png_path

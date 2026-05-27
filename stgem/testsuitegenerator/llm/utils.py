"""Shared helpers for the LLM in-loop stack."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple, Set

import matplotlib

# Use a non-interactive backend to avoid Tk/Pillow warnings in headless/CI runs.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

GATE_PASS = "Pass"
GATE_SCHEMA = "SchemaViolation"
GATE_CONSTRAINT = "ConstraintViolation"
GATE_INBATCH = "InBatchNoveltyViolation"
GATE_HISTORY = "HistoryNoveltyViolation"

REQUIRED_COLUMNS = {"k", "lineage_step", "rho", "proposer"}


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
                attrs = [f'label=\"{label}\"']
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


def stable_hash(payload: object) -> str:
    normalized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def rough_token_length(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text.split()))


def truncate_prompt_to_budget(prompt: str, max_tokens: int) -> str:
    tokens = prompt.split()
    if len(tokens) <= max_tokens:
        return prompt
    return " ".join(tokens[:max_tokens]) + " ..."


def compute_batch_size(
    history_len: int,
    budget_remaining: int,
    max_candidates: int,
    prompt_id: int | None = None,
) -> int:
    max_c = max(1, int(max_candidates))
    budget = max(1, int(budget_remaining))

    if prompt_id is not None:
        # Provider-invariant schedule by request round: 1, 2, 4, 8, ... (capped).
        round_index = max(0, int(prompt_id))
        target = 1 << round_index
        return max(1, min(max_c, target, budget))

    # Backward-compatible fallback when prompt round is unavailable.
    return max(1, min(max_c, history_len + 1, budget))


def _validate_input(candidate_input: Dict[str, Any], input_features: Dict[str, Dict[str, Any]], allow_features: Sequence[str]) -> str | None:
    allow = set(allow_features or []) or set(input_features.keys())
    if not isinstance(candidate_input, dict):
        return "SchemaViolation: input is not a dict"

    for name in allow:
        if name not in input_features:
            return f"SchemaViolation: unknown input '{name}'"
    missing = [name for name in input_features if name in allow and name not in candidate_input]
    if missing:
        return f"SchemaViolation: missing inputs {missing}"

    for name, meta in input_features.items():
        if name not in allow:
            continue
        vals = candidate_input.get(name)
        cp = int(meta.get("control_point", 1))
        if isinstance(vals, (int, float)):
            vals_iter = [float(vals)]
        elif isinstance(vals, list):
            vals_iter = vals
        else:
            return f"SchemaViolation: {name} type"

        if len(vals_iter) != cp:
            return f"ConstraintViolation: {name} shape"

        lo, hi = float(meta.get("min", -math.inf)), float(meta.get("max", math.inf))
        for v in vals_iter:
            if not isinstance(v, (int, float)) or math.isnan(v) or math.isinf(v):
                return f"ConstraintViolation: {name} non-finite"
            if v < lo or v > hi:
                return f"ConstraintViolation: {name} bounds"
    return None


def gate_candidate(
    candidate: Dict[str, Any],
    *,
    input_features: Dict[str, Dict[str, Any]],
    allow_features: Sequence[str],
    allow_lineage: Sequence[int],
    history_hashes: set[str],
    history_inputs: Sequence[Dict[str, Any]],
    seen_batch: set[str],
    proposer_label: str,
    tol: float = 0.0,
) -> Tuple[Dict[str, Any] | None, str]:
    if not isinstance(candidate, dict):
        return None, GATE_SCHEMA

    lineage = candidate.get("lineage_step", candidate.get("lineage", None))
    reason = candidate.get("reason") or candidate.get("alpha") or ""
    meta = candidate.get("metadata", {}) if isinstance(candidate.get("metadata"), dict) else {}
    cand_input = candidate.get("input")
    est_r = candidate.get("est_r", candidate.get("rho"))

    if not isinstance(lineage, int) or lineage < 0:
        return None, GATE_SCHEMA
    if not isinstance(reason, str):
        return None, GATE_SCHEMA

    lineage_allow = set(allow_lineage or [])
    if proposer_label.lower() == "stochastic":
        if lineage != 0:
            return None, GATE_CONSTRAINT
    else:
        if lineage_allow and lineage not in lineage_allow:
            return None, GATE_CONSTRAINT

    shape_issue = _validate_input(cand_input or {}, input_features, allow_features)
    if shape_issue:
        if shape_issue.startswith("SchemaViolation"):
            return None, GATE_SCHEMA
        return None, GATE_CONSTRAINT

    if not reason.strip():
        return None, GATE_CONSTRAINT

    normalized_input: Dict[str, List[float]] = {}
    for name, vals in (cand_input or {}).items():
        if name not in input_features:
            continue
        if isinstance(vals, (int, float)):
            normalized_input[name] = [float(vals)]
        elif isinstance(vals, list):
            normalized_input[name] = [float(x) for x in vals]
        else:
            continue

    hashed = stable_hash(normalized_input)
    if hashed in seen_batch:
        return None, GATE_INBATCH
    if hashed in history_hashes:
        return None, GATE_HISTORY
    if tol > 0 and history_inputs:
        for prev in history_inputs:
            prev_inputs = prev.get("input") or {}
            close_all = True
            for name, vals in normalized_input.items():
                if name not in prev_inputs:
                    continue
                other = [float(x) for x in prev_inputs.get(name, [])]
                if len(other) != len(vals):
                    close_all = False
                    break
                if any(abs(float(a) - float(b)) > tol for a, b in zip(vals, other)):
                    close_all = False
                    break
            if close_all:
                return None, GATE_HISTORY

    normalized = {
        "input": normalized_input,
        "est_r": float(est_r) if isinstance(est_r, (int, float)) else None,
        "reason": reason.strip(),
        "lineage_step": lineage,
        "metadata": meta,
        "proposer": proposer_label,
    }
    return normalized, GATE_PASS


def truncate_history_for_prompt(
    history: List[Dict[str, Any]],
    *,
    max_tokens: int,
    k: int,
    k_prime: int,
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], List[int]]:
    if not history:
        return [], [0]

    def _rho_key(item: Dict[str, Any]) -> tuple[float, int]:
        try:
            rho_val = float(item.get("rho", float("inf")))
        except Exception:
            rho_val = float("inf")
        try:
            kid = int(item.get("k", 0))
        except Exception:
            kid = 0
        return (rho_val, kid)

    sorted_by_k = sorted(history, key=lambda r: r.get("k", 0))
    trimmed = [{**item} for item in sorted_by_k]

    blob = json.dumps(trimmed, ensure_ascii=False)
    if rough_token_length(blob) > max_tokens:
        for item in trimmed:
            item.pop("reason", None)
        blob = json.dumps(trimmed, ensure_ascii=False)

    if rough_token_length(blob) > max_tokens:
        ranked = sorted(trimmed, key=_rho_key)
        base = ranked[: max(1, k)]
        remainder = ranked[max(1, k) :]
        if remainder and k_prime > 0:
            sample = rng.sample(remainder, k=min(len(remainder), k_prime))
            base.extend(sample)
        # Keep deterministic display order by sorting by (rho, k) after sampling.
        trimmed = sorted(base, key=_rho_key)

    allow_lineage = [0] + [int(item.get("k", 0)) for item in trimmed]
    return trimmed, sorted(set(allow_lineage))


def load_history(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"history.csv missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("history.csv has no rows")

    df = df.copy()
    df["k"] = pd.to_numeric(df["k"], errors="coerce").astype("Int64")
    df["lineage_step"] = pd.to_numeric(df["lineage_step"], errors="coerce").fillna(0).astype("Int64")
    df["rho"] = pd.to_numeric(df["rho"], errors="coerce")
    df = df.dropna(subset=["k", "lineage_step"])
    return df


def build_parent_map(df: pd.DataFrame) -> Dict[int, int]:
    parent_map: Dict[int, int] = {}
    for row in df.itertuples(index=False):
        k = int(row.k)
        parent = int(row.lineage_step) if row.lineage_step is not None else 0
        parent_map[k] = parent
    return parent_map


def compute_depths(parent_map: Dict[int, int]) -> Dict[int, int]:
    depth_cache: Dict[int, int] = {}

    def depth(k: int) -> int:
        if k in depth_cache:
            return depth_cache[k]
        parent = parent_map.get(k, 0)
        if parent <= 0 or parent == k:
            depth_cache[k] = 0
        else:
            depth_cache[k] = depth(parent) + 1
        return depth_cache[k]

    for node in parent_map:
        depth(node)
    return depth_cache


def critical_path(df: pd.DataFrame, parent_map: Dict[int, int]) -> Set[int]:
    if df.empty:
        return set()
    best = df.loc[df["rho"].idxmin()] if df["rho"].notna().any() else df.iloc[0]
    path: Set[int] = set()
    cursor = int(best.k)
    while cursor not in path:
        path.add(cursor)
        parent = parent_map.get(cursor, 0)
        if parent <= 0:
            break
        cursor = parent
    return path


def plot_lineage(
    df: pd.DataFrame,
    parent_map: Dict[int, int],
    depths: Dict[int, int],
    critical: Set[int],
    *,
    out_path: Path | None = None,
    dpi: int = 150,
    show: bool = False,
) -> Path | None:
    graph = nx.DiGraph()
    for row in df.itertuples(index=False):
        k = int(row.k)
        graph.add_node(k, proposer=getattr(row, "proposer", None), rho=getattr(row, "rho", None))
    for child, parent in parent_map.items():
        if parent > 0 and child in graph and parent in graph:
            graph.add_edge(parent, child)

    positions = _hierarchy_layout(graph)
    fig, ax = plt.subplots(figsize=(12, 7))

    proposer_order = list(dict.fromkeys(df["proposer"].dropna().tolist()))
    base_cmap = plt.colormaps.get_cmap("tab10") if hasattr(plt, "colormaps") else plt.cm.get_cmap("tab10")
    try:
        palette = base_cmap.resampled(max(len(proposer_order), 1))
    except Exception:
        palette = base_cmap
    proposer_colors = {name: palette(idx % getattr(palette, "N", len(proposer_order) or 1)) for idx, name in enumerate(proposer_order)}

    base_node_size = 42
    drawn_labels: set[str] = set()
    for proposer in proposer_order:
        nodes = [n for n, data in graph.nodes(data=True) if data.get("proposer") == proposer]
        if not nodes:
            continue
        label = proposer if proposer not in drawn_labels else None
        nx.draw_networkx_nodes(
            graph,
            positions,
            nodelist=nodes,
            node_size=base_node_size,
            node_color=[proposer_colors[proposer]],
            edgecolors="#f0f3f6",
            linewidths=0.6,
            label=label,
            ax=ax,
        )
        drawn_labels.add(proposer)

    unlabeled_nodes = [n for n, data in graph.nodes(data=True) if not data.get("proposer")]
    if unlabeled_nodes:
        nx.draw_networkx_nodes(
            graph,
            positions,
            nodelist=unlabeled_nodes,
            node_size=base_node_size,
            node_color="#cbd3d9",
            edgecolors="#f0f3f6",
            linewidths=0.6,
            label="unknown",
            ax=ax,
        )

    critical_edges = {(parent_map[c], c) for c in critical if parent_map.get(c, 0) in critical}
    other_edges = [e for e in graph.edges if e not in critical_edges]
    if other_edges:
        nx.draw_networkx_edges(
            graph,
            positions,
            edgelist=other_edges,
            arrows=True,
            arrowstyle="->",
            alpha=0.25,
            width=0.6,
            ax=ax,
        )
    if critical_edges:
        nx.draw_networkx_edges(
            graph,
            positions,
            edgelist=list(critical_edges),
            arrows=True,
            arrowstyle="->",
            alpha=0.9,
            width=3.0,
            edge_color="#d62728",
            ax=ax,
        )

    if critical:
        nx.draw_networkx_nodes(
            graph,
            positions,
            nodelist=list(critical),
            node_size=72,
            node_color="#d62728",
            edgecolors="#f0f3f6",
            linewidths=0.8,
            node_shape="s",
            label="critical path",
            ax=ax,
        )

    xs = [x for x, _ in positions.values()] if positions else [0.0]
    ys = [y for _, y in positions.values()] if positions else [0.0]
    ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6)
    ax.set_ylim(min(ys) - 0.8, max(ys) + 0.8)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper right", title="proposer")
    ax.set_title("Lineage relationships (critical path highlighted)")
    ax.axis("off")

    saved_path: Path | None = None
    if out_path:
        out_path = out_path.resolve()
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi)
        saved_path = out_path
    if show:
        plt.show()
    plt.close(fig)
    return saved_path


def _hierarchy_layout(graph: nx.DiGraph) -> Dict[int, tuple[float, float]]:
    """Rudimentary hierarchical layout, mirroring legacy plotting."""
    if graph.number_of_nodes() == 0:
        return {}

    roots = [node for node, indeg in graph.in_degree() if indeg == 0] or list(graph.nodes)
    visited: set[int] = set()
    levels: Dict[int, list[int]] = {}
    queue: list[tuple[int, int]] = [(root, 0) for root in sorted(roots)]

    while queue:
        node, depth = queue.pop(0)
        if node in visited:
            continue
        visited.add(node)
        levels.setdefault(depth, []).append(node)
        for child in graph.successors(node):
            queue.append((child, depth + 1))

    for node in graph.nodes:
        if node not in visited:
            levels.setdefault(0, []).append(node)

    positions: Dict[int, tuple[float, float]] = {}
    max_span = 8.0
    for depth in sorted(levels):
        nodes_at_depth = list(dict.fromkeys(sorted(levels[depth])))
        count = len(nodes_at_depth)
        if count == 0:
            continue
        if count == 1:
            offsets = [0.0]
        else:
            step = max_span / max(count - 1, 1)
            spacing = min(1.6, step)
            offsets = [spacing * (idx - (count - 1) / 2) for idx in range(count)]
        for node, x in zip(nodes_at_depth, offsets):
            positions[node] = (x, -float(depth) * 0.6)
    return positions


def summarize(df: pd.DataFrame, critical: Iterable[int]) -> str:
    rho_min = df["rho"].min(skipna=True)
    rho_mean = df["rho"].mean(skipna=True)
    size = len(df)
    return f"rows={size} rho_min={rho_min} rho_mean={rho_mean} critical_len={len(list(critical))}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot lineage/critical path from history.csv")
    parser.add_argument("history", type=Path, help="Path to history.csv")
    parser.add_argument("--out", type=Path, default=None, help="Optional output image path (PNG)")
    parser.add_argument("--dpi", type=int, default=150, help="Output resolution")
    parser.add_argument("--show", action="store_true", help="Display the plot interactively")
    args = parser.parse_args()

    df = load_history(args.history)
    parent_map = build_parent_map(df)
    depths = compute_depths(parent_map)
    crit = critical_path(df, parent_map)
    saved = plot_lineage(df, parent_map, depths, crit, out_path=args.out, dpi=args.dpi, show=args.show)
    print(summarize(df, crit))
    if saved:
        print(f"saved: {saved}")


if __name__ == "__main__":
    main()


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
    "load_history",
    "build_parent_map",
    "compute_depths",
    "critical_path",
    "plot_lineage",
    "summarize",
]

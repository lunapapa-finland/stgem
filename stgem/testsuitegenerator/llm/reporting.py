"""Reporting helpers for LLM runs (history loading and lineage plotting)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Set

import matplotlib

# Use a non-interactive backend to avoid Tk/Pillow warnings in headless/CI runs.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

REQUIRED_COLUMNS = {"k", "lineage_step", "rho", "proposer"}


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
    "build_parent_map",
    "compute_depths",
    "critical_path",
    "load_history",
    "plot_lineage",
    "summarize",
]

#!/usr/bin/env python3
"""
Parse LLM JSONL files from a folder.

Usage:
    python parse_llm_json.py [folder_path]

Rules:
1) The folder may contain only these .jsonl files (any others cause an error):
   - llm_interactions.jsonl
   - llm_policy_versions.jsonl
    - llm_strategy_versions.jsonl
    - exp3_suggestions.jsonl

2) Each allowed file is parsed with its specific logic:
   - interactions: emit core fields + blocks for prompt/response/context.
   - policy & strategy: emit ALL keys (strings as plain text; objects/arrays as pretty JSON).

3) Parsed output is written into <folder>/parsed/ subdirectories, with one
    text file per record. Interaction files are named with their step id when
    available to make screening simpler.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from datetime import datetime
import re
import sys
from typing import Any, Dict, Iterable, List, Tuple
from datetime import timezone
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import os
import math
import csv

ALLOWED = {
    "llm_interactions.jsonl": "interactions",
    "llm_policy_versions.jsonl": "policy_full",
    "llm_strategy_versions.jsonl": "strategy_full",
    "exp3_suggestions.jsonl": "exp3_suggestions",
}

CONTROL_CHARS_RE = re.compile('[\u0000-\u0008\u000b-\u000c\u000e-\u001f]')

from stgem.testsuitegenerator.llm.constants import is_llm_arm_label, is_random_arm_label

def _hierarchy_layout(graph: nx.DiGraph) -> Dict[Any, tuple[float, float]]:
    if graph.number_of_nodes() == 0:
        return {}

    roots = [node for node, indeg in graph.in_degree() if indeg == 0]
    if not roots:
        roots = list(graph.nodes)

    visited: set[Any] = set()
    levels: Dict[int, List[Any]] = {}
    queue: List[tuple[Any, int]] = [(root, 0) for root in sorted(roots)]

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

    positions: Dict[Any, tuple[float, float]] = {}
    max_row_span = 8.0
    for depth in sorted(levels.keys()):
        nodes_at_depth = list(dict.fromkeys(sorted(levels[depth])))
        count = len(nodes_at_depth)
        if count == 0:
            continue
        if count == 1:
            offsets = [0.0]
        else:
            step = max_row_span / max(count - 1, 1)
            spacing = min(1.6, step)
            offsets = [spacing * (idx - (count - 1) / 2) for idx in range(count)]
        for node, x in zip(nodes_at_depth, offsets):
            positions[node] = (x, -float(depth))
    return positions


def _format_robustness(value: Any) -> str | None:
    num = _numeric_robustness(value)
    if num is None:
        return None
    return f"{num:.3f}"


def _numeric_robustness(value: Any) -> float | None:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _normalize_chain(chain: Any) -> str | None:
    if not isinstance(chain, str):
        return None
    chain_text = chain.strip()
    if not chain_text:
        return None
    return chain_text


def _coerce_node_level(raw_level: Any, chain: Any) -> int | None:
    if raw_level is not None and not pd.isna(raw_level):
        try:
            level_val = int(float(raw_level))
            if level_val >= 0:
                return level_val
        except (TypeError, ValueError):
            pass
    chain_text = _normalize_chain(chain)
    if chain_text:
        segments = [segment.strip() for segment in chain_text.split("->") if segment.strip()]
        if segments:
            level_val = len(segments)
            if segments[0] == "0":
                level_val -= 1
            if level_val <= 0:
                level_val = 1
            return level_val
    return None


def _compute_cycle_summary(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = {"escape_cycle_id", "step", "robustness", "generator", "choosing_reason"}
    if not required_cols.issubset(df.columns):
        return pd.DataFrame()

    work = df.sort_values("step").reset_index(drop=True).copy()
    work["best_so_far"] = work["robustness"].cummin()
    work["best_prior"] = work["best_so_far"].shift(1)
    if not work.empty:
        work.loc[0, "best_prior"] = work.loc[0, "best_so_far"]

    rows: List[Dict[str, Any]] = []
    for cycle_id, group in work.groupby("escape_cycle_id"):
        group = group.reset_index(drop=True)
        start_step = group.loc[0, "step"]
        end_step = group.loc[group.index[-1], "step"]
        steps = int(group["step"].nunique())
        llm_count = int(group["generator"].map(is_llm_arm_label).sum())
        random_count = int(group["generator"].map(is_random_arm_label).sum())
        prompt_count = int((group["choosing_reason"] == "escape_cycle_prompt").sum())
        prompt_needed = bool(group.get("escape_cycle_needs_prompt", pd.Series(dtype=bool)).any())

        start_best_prior = float(group.loc[0, "best_prior"])
        end_best = float(group.loc[group.index[-1], "best_so_far"])
        delta_best = max(start_best_prior - end_best, 0.0)
        delta_per_step = delta_best / steps if steps else 0.0
        delta_per_prompt = delta_best / prompt_count if prompt_count else 0.0

        improvements = int((group["robustness"] == group["best_so_far"]).sum())
        first_improvement_idx = (
            group["robustness"].eq(group["best_so_far"]) & (group["best_so_far"] < start_best_prior)
        )
        if first_improvement_idx.any():
            first_improvement_step = int(group.loc[first_improvement_idx.idxmax(), "step"])
            steps_to_first_improvement = first_improvement_step - start_step
        else:
            first_improvement_step = None
            steps_to_first_improvement = None

        rows.append(
            {
                "cycle": int(cycle_id),
                "start_step": int(start_step),
                "end_step": int(end_step),
                "steps": steps,
                "llm_calls": llm_count,
                "random_calls": random_count,
                "prompt_count": prompt_count,
                "prompt_needed": prompt_needed,
                "improvements": improvements,
                "start_best_prior": start_best_prior,
                "end_best": end_best,
                "delta_best": delta_best,
                "delta_best_per_step": delta_per_step,
                "delta_best_per_prompt": delta_per_prompt,
                "first_improvement_step": first_improvement_step,
                "steps_to_first_improvement": steps_to_first_improvement,
            }
        )

    return pd.DataFrame(rows).sort_values("cycle").reset_index(drop=True)


def _write_efficiency_reports(folder: Path, stem: str, df: pd.DataFrame) -> None:
    if df.empty:
        return

    cycle_summary = _compute_cycle_summary(df)
    if not cycle_summary.empty:
        cycle_path = folder / f"{stem}_cycle_summary.csv"
        cycle_summary.to_csv(cycle_path, index=False)

    work = df.sort_values("step").reset_index(drop=True).copy()
    work["best_so_far"] = work["robustness"].cummin()
    auc = float(work["best_so_far"].sum())
    improvements = work[work["robustness"].eq(work["best_so_far"])]
    improvements_by_generator = (
        improvements.groupby("generator")["step"].count().rename("count").to_dict()
    )
    last_best = float(work["best_so_far"].iloc[-1]) if not work.empty else float("nan")

    top_cycles = cycle_summary.nlargest(5, "delta_best")[
        ["cycle", "delta_best", "steps", "prompt_count"]
    ] if not cycle_summary.empty else pd.DataFrame()

    report_lines = [
        f"total_steps: {len(work)}",
        f"final_best: {last_best:.6g}",
        f"area_under_best_curve: {auc:.6g}",
        "improvements_by_generator:",
    ]
    for generator, count in sorted(improvements_by_generator.items()):
        report_lines.append(f"  - {generator}: {count}")

    if not cycle_summary.empty:
        total_prompts = int(cycle_summary["prompt_count"].sum())
        total_delta = float(cycle_summary["delta_best"].sum())
        report_lines.append(f"total_escape_prompts: {total_prompts}")
        report_lines.append(f"total_delta_from_escapes: {total_delta:.6g}")
        report_lines.append("top_cycles_by_delta:")
        for _, row in top_cycles.iterrows():
            report_lines.append(
                f"  - cycle {int(row['cycle'])}: Δ {row['delta_best']:.6g} over {int(row['steps'])} steps (prompts {int(row['prompt_count'])})"
            )

    report_path = folder / f"{stem}_efficiency.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")


def _plot_best_curve(folder: Path, stem: str, df: pd.DataFrame) -> None:
    required = {"step", "robustness", "generator", "choosing_reason"}
    if not required.issubset(df.columns):
        return

    work = df.sort_values("step").reset_index(drop=True).copy()
    work["best_so_far"] = work["robustness"].cummin()

    if work.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.step(work["step"], work["best_so_far"], where="post", label="best_so_far", linewidth=1.4, color="#1f77b4")

    improvements = work[work["robustness"].eq(work["best_so_far"])]
    random_hits = improvements[improvements["generator"] == "Random"]
    llm_hits = improvements[improvements["generator"].map(is_llm_arm_label)]
    prompts = work[work["choosing_reason"] == "escape_cycle_prompt"]

    if not llm_hits.empty:
        ax.scatter(llm_hits["step"], llm_hits["best_so_far"], s=24, marker="o", color="#ff7f0e", label="LLM improvement")
    if not random_hits.empty:
        ax.scatter(random_hits["step"], random_hits["best_so_far"], s=36, marker="x", color="#d62728", label="Random improvement")
    if not prompts.empty:
        ax.scatter(prompts["step"], prompts["best_so_far"], s=60, marker="^", color="#2ca02c", label="Escape prompt")

    ax.set_xlabel("step")
    ax.set_ylabel("best_so_far robustness")
    ax.set_yscale("log")
    ax.set_title("Best robustness over time")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right")
    fig.tight_layout()
    plot_path = folder / f"{stem}_best_curve.png"
    fig.savefig(plot_path)
    plt.close(fig)


def normalize_plain_text(s: str) -> str:
    if s is None:
        return ''
    s = s.replace('\r\n', '\n').replace('\r', '\n')
    s = CONTROL_CHARS_RE.sub('', s)
    return s

def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open('r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, start=1):
            line_stripped = line.strip()
            if not line_stripped:
                continue
            try:
                obj = json.loads(line_stripped)
                obj['_line_no'] = line_no
                yield obj
            except Exception as e:
                yield {'_line_no': line_no, '_parse_error': str(e), '_raw': line_stripped[:500]}

def ts_to_iso_utc(ts_val) -> str:
    try:
        return datetime.fromtimestamp(float(ts_val), tz=timezone.utc).isoformat().replace("+00:00", "Z")
    except Exception:
        return ""

# ---------- interactions logic (structured with prompt/response/context) ----------

def record_to_plain_text_interactions(rec: Dict[str, Any], file_path: Path) -> str:
    rid = rec.get('id', '')
    ts = rec.get('ts', '')
    ts_human = ''
    if isinstance(ts, (int, float)) and ts:
        try:
            ts_human = ts_to_iso_utc(ts)
        except Exception:
            ts_human = ''

    parts: List[str] = []
    parts.append('===')
    parts.append(f'file_path: {str(file_path)}')
    parts.append(f'id: {rid}')
    if ts:
        parts.append(f'ts: {ts}')
    if ts_human:
        parts.append(f'ts_iso_utc: {ts_human}')
    if '_line_no' in rec:
        parts.append(f"jsonl_line: {rec['_line_no']}")
    if 'run_id' in rec:
        parts.append(f"run_id: {rec.get('run_id','')}")
    if 'model_type' in rec:
        parts.append(f"model_type: {rec.get('model_type','')}")
    if 'model' in rec:
        parts.append(f"model: {rec.get('model','')}")
    if 'effort' in rec:
        parts.append(f"effort: {rec.get('effort','')}")
    if 'prompt_type' in rec:
        parts.append(f"prompt_type: {rec.get('prompt_type','')}")

    for key in ('prompt', 'response', 'context'):
        if key in rec and rec[key] is not None:
            val = rec[key]
            if not isinstance(val, str):
                try:
                    val = json.dumps(val, ensure_ascii=False, indent=2, sort_keys=True)
                except Exception:
                    val = str(val)
            val = normalize_plain_text(val)
            parts.append(f'{key}:\n---\n{val}\n---')

    if '_parse_error' in rec:
        parts.append(f"parse_error: {rec['_parse_error']}")
        if '_raw' in rec:
            parts.append(f"raw:\n---\n{rec['_raw']}\n---")

    return '\n'.join(parts)

def _sanitize_component(value: Any, fallback: str, prefix: str) -> str:
    if value in (None, ""):
        value = fallback
    text = str(value)
    text = text.strip()
    if not text:
        text = fallback
    text = re.sub(r"[^0-9A-Za-z_.-]", "_", text)
    if not text or text.startswith("."):
        text = f"{prefix}{text}"
    return text


def parse_interactions(in_path: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)

    def emit_record(record: Dict[str, Any], idx_hint: int) -> None:
        ctx = record.get("context") or {}
        step_val = record.get("step")
        derived_step = _derive_step_from_context(ctx)
        if step_val is None and derived_step is not None:
            step_val = derived_step
            record["step"] = step_val
        local_count = idx_hint
        component: str
        step_component = None
        try:
            if step_val is not None and step_val != "":
                step_int = int(step_val)
                step_component = f"step_{step_int:03d}"
        except (TypeError, ValueError):
            step_component = None

        base_value = step_component if step_component is not None else step_val
        if base_value is None:
            base_value = record.get("id")
        component = _sanitize_component(base_value, f"line{record.get('_line_no', local_count)}", "step_")
        filename = f"{in_path.stem}_{component}.txt"
        target_path = out_dir / filename
        suffix = 1
        while target_path.exists():
            target_path = out_dir / f"{in_path.stem}_{component}_{suffix}.txt"
            suffix += 1
        text_block = record_to_plain_text_interactions(record, in_path)
        target_path.write_text(text_block + '\n', encoding='utf-8')

    pending_key: Any | None = None
    pending_record: Dict[str, Any] | None = None
    pending_rank: tuple[int, int] = (-1, -1)
    parsed_count = 0
    raw_total = 0

    def flush_pending() -> None:
        nonlocal pending_key, pending_record, pending_rank, parsed_count
        if pending_record is None:
            return
        parsed_count += 1
        emit_record(pending_record, parsed_count)
        pending_key = None
        pending_record = None
        pending_rank = (-1, -1)

    def _score_record(record: Dict[str, Any]) -> tuple[int, int]:
        ctx = record.get("context") or {}
        fallback_count = ctx.get("fallback_attempt_count")
        try:
            fallback_int = int(fallback_count)
        except (TypeError, ValueError):
            fallback_int = -1
        line_no = record.get('_line_no', 0)
        return (fallback_int, line_no)

    for rec in iter_jsonl(in_path):
        raw_total += 1
        ctx = rec.get("context") or {}
        if ctx.get("is_training"):
            flush_pending()
            parsed_count += 1
            emit_record(rec, parsed_count)
            continue

        max_step = ctx.get("max_step")
        if max_step is None:
            flush_pending()
            parsed_count += 1
            emit_record(rec, parsed_count)
            continue

        if pending_key is None:
            pending_key = max_step
            pending_record = rec
            pending_rank = _score_record(rec)
            continue

        if max_step == pending_key:
            record_rank = _score_record(rec)
            if record_rank >= pending_rank:
                pending_record = rec
                pending_rank = record_rank
            continue

        # Encountered a new max_step, so the last record from the previous block was the accepted one.
        flush_pending()
        pending_key = max_step
        pending_record = rec
        pending_rank = _score_record(rec)

    flush_pending()
    skipped = raw_total - parsed_count
    if skipped > 0:
        print(
            f"Filtered {skipped} intermediate interaction attempts (kept {parsed_count}).",
            file=sys.stderr,
        )
    return parsed_count


def _derive_step_from_context(ctx: Dict[str, Any]) -> int | None:
    if not ctx or ctx.get("is_training"):
        return None
    max_step = ctx.get("max_step")
    try:
        max_step_int = int(max_step)
    except (TypeError, ValueError):
        return None
    return max_step_int + 1 if max_step_int >= 0 else None

# ---------- full logic for policy & strategy (dump ALL keys) ----------

PRIORITY_KEYS = [
    'id','version_id','policy_id','strategy_id','uuid',
    'ts','run_id','model','model_type','prompt_type','file','name','title','version','author'
]
META_KEYS = {'_line_no','_parse_error','_raw'}

def guess_id(rec: Dict[str, Any]) -> Any:
    for k in ('id','version_id','policy_id','strategy_id','uuid','_id','pk','key'):
        if k in rec and rec[k] not in (None, ''):
            return rec[k]
    return ''

def render_value(val: Any) -> str:
    if isinstance(val, str):
        return normalize_plain_text(val)
    try:
        return json.dumps(val, ensure_ascii=False, indent=2, sort_keys=True)
    except Exception:
        return normalize_plain_text(str(val))

def record_to_plain_text_full(rec: Dict[str, Any], file_path: Path) -> str:
    rid = guess_id(rec)
    ts = rec.get('ts', '')
    ts_human = ''
    if isinstance(ts, (int, float)) and ts:
        try:
            ts_human = ts_to_iso_utc(ts)
        except Exception:
            ts_human = ''

    parts: List[str] = []
    parts.append('===')
    parts.append(f'file_path: {str(file_path)}')
    parts.append(f'id: {rid}')
    if 'ts' in rec:
        parts.append(f'ts: {rec["ts"]}')
    if ts_human:
        parts.append(f'ts_iso_utc: {ts_human}')
    if '_line_no' in rec:
        parts.append(f"jsonl_line: {rec['_line_no']}")

    already = {'ts'} if 'ts' in rec else set()

    # Priority keys first (except id/ts printed already)
    for k in PRIORITY_KEYS:
        if k in ('id','ts'):
            continue
        if k in rec and k not in META_KEYS:
            val = render_value(rec[k])
            parts.append(f'{k}:\n---\n{val}\n---')
            already.add(k)

    # Remaining keys sorted
    for k in sorted(k for k in rec.keys() if k not in META_KEYS and k not in already and k not in ('id','ts')):
        val = render_value(rec[k])
        parts.append(f'{k}:\n---\n{val}\n---')

    if '_parse_error' in rec:
        parts.append(f"parse_error: {rec['_parse_error']}")
        if '_raw' in rec:
            parts.append(f"raw:\n---\n{rec['_raw']}\n---")

    return '\n'.join(parts)

def parse_full(in_path: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for rec in iter_jsonl(in_path):
        text_block = record_to_plain_text_full(rec, in_path)
        identifier = guess_id(rec)
        if not identifier:
            identifier = rec.get('_line_no', count + 1)
        component = _sanitize_component(identifier, f"line{rec.get('_line_no', count + 1)}", "entry_")
        filename = f"{in_path.stem}_{component}.txt"
        target_path = out_dir / filename
        suffix = 1
        while target_path.exists():
            target_path = out_dir / f"{in_path.stem}_{component}_{suffix}.txt"
            suffix += 1
        target_path.write_text(text_block + '\n', encoding='utf-8')
        count += 1
    return count

# ---------- EXP3 suggestions logic ----------

def record_to_plain_text_exp3(rec: Dict[str, Any], file_path: Path, *, diff_text: str | None = None) -> str:
    parts: List[str] = []
    parts.append('===')
    parts.append(f'file_path: {str(file_path)}')

    if '_line_no' in rec:
        parts.append(f"jsonl_line: {rec['_line_no']}")

    step = rec.get('step')
    if step is not None:
        parts.append(f'step: {step}')

    metrics = rec.get('metrics')
    if metrics is not None:
        try:
            metrics_rendered = json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True)
        except Exception:
            metrics_rendered = normalize_plain_text(str(metrics))
        parts.append('metrics:\n---\n' + metrics_rendered + '\n---')

    suggestions = rec.get('suggestions')
    if suggestions is not None:
        try:
            suggestions_rendered = json.dumps(suggestions, ensure_ascii=False, indent=2, sort_keys=True)
        except Exception:
            suggestions_rendered = normalize_plain_text(str(suggestions))
        parts.append('suggestions:\n---\n' + suggestions_rendered + '\n---')

    if diff_text:
        parts.append('Δ from previous:\n---\n' + diff_text + '\n---')

    extra_keys = sorted(k for k in rec.keys() if k not in {'step', 'metrics', 'suggestions', '_line_no'})
    for key in extra_keys:
        val = rec[key]
        try:
            rendered = json.dumps(val, ensure_ascii=False, indent=2, sort_keys=True)
        except Exception:
            rendered = normalize_plain_text(str(val))
        parts.append(f'{key}:\n---\n{rendered}\n---')

    if '_parse_error' in rec:
        parts.append(f"parse_error: {rec['_parse_error']}")
        if '_raw' in rec:
            parts.append('raw:\n---\n' + rec['_raw'] + '\n---')

    return '\n'.join(parts)


def parse_exp3_suggestions(in_path: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    previous: Dict[str, Any] | None = None

    for rec in iter_jsonl(in_path):
        diff_text = None
        if previous is not None:
            diff_text = render_exp3_diff(previous, rec)
        text_block = record_to_plain_text_exp3(rec, in_path, diff_text=diff_text)
        step_val = rec.get("step")
        kind_val = rec.get("kind")
        if kind_val:
            if step_val is None or step_val == "":
                base_identifier = str(kind_val)
            else:
                base_identifier = f"{step_val}_{kind_val}"
        else:
            base_identifier = step_val
        component = _sanitize_component(base_identifier, f"line{rec.get('_line_no', count + 1)}", "step_")
        filename = f"{in_path.stem}_{component}.txt"
        target_path = out_dir / filename
        suffix = 1
        while target_path.exists():
            target_path = out_dir / f"{in_path.stem}_{component}_{suffix}.txt"
            suffix += 1
        target_path.write_text(text_block + '\n', encoding='utf-8')
        count += 1
        previous = rec

    return count


def render_exp3_diff(prev_rec: Dict[str, Any], curr_rec: Dict[str, Any]) -> str | None:
    lines: List[str] = []
    prev_metrics = prev_rec.get('metrics') or {}
    curr_metrics = curr_rec.get('metrics') or {}

    metric_specs = [
        ('distance.median_full', ['distance', 'median_full']),
        ('distance.iqr_full', ['distance', 'iqr_full']),
        ('distance.median_recent', ['distance', 'median_recent']),
        ('global_best_distance', ['global_best_distance']),
        ('weights.probabilities.RandomGenerator', ['weights', 'probabilities', 'RandomGenerator']),
        ('weights.probabilities.LLM_as_Generator', ['weights', 'probabilities', 'LLM_as_Generator']),
        ('weights.probabilities.LLM_as_Generator_Lineage', ['weights', 'probabilities', 'LLM_as_Generator_Lineage']),
        ('weights.probabilities.LLM_as_Generator_Semantics', ['weights', 'probabilities', 'LLM_as_Generator_Semantics']),
        ('stagnation.steps', ['stagnation', 'steps']),
    ]

    for label, path in metric_specs:
        prev_val = _safe_get(prev_metrics, path)
        curr_val = _safe_get(curr_metrics, path)
        if prev_val is None or curr_val is None:
            continue
        if isinstance(prev_val, (int, float)) and isinstance(curr_val, (int, float)):
            delta = curr_val - prev_val
            if delta != 0:
                lines.append(f"{label}: {curr_val:.6g} (Δ {delta:+.6g})")
        elif prev_val != curr_val:
            lines.append(f"{label}: {curr_val} (prev {prev_val})")

    prev_suggestions = {s.get('parameter'): s.get('suggested') for s in prev_rec.get('suggestions') or [] if isinstance(s, dict)}
    curr_suggestions = {s.get('parameter'): s.get('suggested') for s in curr_rec.get('suggestions') or [] if isinstance(s, dict)}

    all_params = sorted(set(prev_suggestions) | set(curr_suggestions))
    suggestion_lines: List[str] = []
    for param in all_params:
        prev_val = prev_suggestions.get(param)
        curr_val = curr_suggestions.get(param)
        if prev_val is None or curr_val is None:
            suggestion_lines.append(f"{param}: {curr_val} (prev {prev_val})")
            continue
        if isinstance(prev_val, (int, float)) and isinstance(curr_val, (int, float)):
            delta = curr_val - prev_val
            if delta != 0:
                suggestion_lines.append(f"{param}: {curr_val:.6g} (Δ {delta:+.6g})")
        elif prev_val != curr_val:
            suggestion_lines.append(f"{param}: {curr_val} (prev {prev_val})")

    if suggestion_lines:
        lines.append('suggestions:')
        lines.extend(f"  - {entry}" for entry in suggestion_lines)

    if not lines:
        return None
    return '\n'.join(lines)


def _safe_get(mapping: Dict[str, Any], path: List[str]) -> Any:
    current: Any = mapping
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current

# ---------- CLI orchestration ----------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Parse LLM JSONL files in a folder.")
    parser.add_argument("folder", help="Path to the folder containing JSONL file(s).")
    args = parser.parse_args(argv)

    folder = Path(args.folder).expanduser().resolve()
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Folder not found or not a directory: {folder}")
    
    csv_files = list(folder.glob("*.csv"))

    if not csv_files:
        pass
    else:
        for p in csv_files:
            if p.stem.endswith("_internal"):
                df = pd.read_csv(p)
                plt.figure(figsize=(10,5))
                for name, sub in df.groupby("generator"):
                    plt.scatter(sub["step"], sub["robustness"], s=18, label=name)
                
                plt.yscale("log")  # <-- log scale for robustness

                plt.xlabel("Index")
                plt.ylabel("robustness")
                plt.title("Robustness vs. Index by Generator")
                plt.legend(title="generator")
                plt.grid(True, linestyle="--", alpha=0.4)
                plt.tight_layout()
                plt.savefig(os.path.join(folder, f"{p.stem}.png"))
                plt.close()

                # Render lineage relationships as a NetworkX plot when lineage data is available.
                if "step" in df.columns and "lineage_step" in df.columns:
                    graph = nx.DiGraph()
                    parent_map: Dict[int, int] = {}

                    # ---- build graph ----
                    for _, row in df.iterrows():
                        step_val = row.get("step")
                        lineage_val = row.get("lineage_step")

                        if pd.isna(step_val):
                            continue

                        try:
                            step_int = int(step_val)
                        except (TypeError, ValueError):
                            continue

                        chain_text = _normalize_chain(row.get("lineage_chain"))
                        node_level = _coerce_node_level(row.get("node_level"), chain_text)

                        generator_label = row.get("generator")
                        if isinstance(generator_label, str):
                            generator_label = generator_label.strip()

                        graph.add_node(
                            step_int,
                            robustness=row.get("robustness"),
                            node_level=node_level,
                            lineage_chain=chain_text,
                            generator=generator_label,
                        )

                        if pd.isna(lineage_val):
                            continue

                        try:
                            lineage_int = int(lineage_val)
                        except (TypeError, ValueError):
                            continue

                        if lineage_int <= 0:
                            continue

                        parent_map.setdefault(step_int, lineage_int)
                        graph.add_edge(lineage_int, step_int)

                    if graph.number_of_nodes() > 0:
                        depth_cache: Dict[int, int] = {}

                        def _node_depth(node: int) -> int:
                            if node in depth_cache:
                                return depth_cache[node]
                            parent = parent_map.get(node)
                            if parent is None or parent == node:
                                depth_cache[node] = 0
                            else:
                                depth_cache[node] = _node_depth(int(parent)) + 1
                            return depth_cache[node]

                        # helper: sample at most max_labels nodes but keep order
                        def _sample_nodes_ordered(nodes: list[int], max_labels: int) -> list[int]:
                            n = len(nodes)
                            if n <= max_labels:
                                return list(nodes)
                            step = float(n) / float(max_labels)
                            indices: list[int] = []
                            pos = 0.0
                            for _ in range(max_labels):
                                idx = int(pos)
                                if idx >= n:
                                    idx = n - 1
                                if not indices or idx != indices[-1]:
                                    indices.append(idx)
                                pos += step
                            return [nodes[i] for i in indices]

                        # ---- compute critical path (best robustness) ----
                        critical_nodes: set[int] = set()
                        best_node = None
                        best_val = None

                        for node, data in graph.nodes(data=True):
                            numeric_val = _numeric_robustness(data.get("robustness"))
                            if numeric_val is None:
                                continue
                            if best_val is None or numeric_val < best_val:
                                best_val = numeric_val
                                best_node = node

                        current = best_node
                        while current is not None and current not in critical_nodes:
                            critical_nodes.add(current)
                            current = parent_map.get(current)

                        path_edges = {
                            (parent_map[child], child)
                            for child in critical_nodes
                            if child in parent_map
                        }

                        # =====================================================================
                        # PLOT 1: full tree as points + critical path + right-hand columns
                        # =====================================================================
                        pos_full = _hierarchy_layout(graph)

                        # mild vertical compression
                        for n, (x, y) in pos_full.items():
                            pos_full[n] = (x, y * 0.6)

                        fig, ax = plt.subplots(figsize=(15, 8))

                        base_node_size = 42
                        generator_order = list(
                            dict.fromkeys(
                                data.get("generator")
                                for _, data in graph.nodes(data=True)
                                if data.get("generator")
                            )
                        )
                        palette_name = "tab10" if len(generator_order) <= 10 else "tab20"
                        cmap_size = max(len(generator_order), 1)
                        try:
                            palette = plt.colormaps[palette_name].resampled(cmap_size)
                        except AttributeError:
                            palette = plt.cm.get_cmap(palette_name, cmap_size)
                        generator_colors = {
                            label: palette(idx)
                            for idx, label in enumerate(generator_order)
                        }

                        drawn_labels: set[str] = set()
                        for label in generator_order:
                            nodes_for_label = [
                                node
                                for node, data in graph.nodes(data=True)
                                if data.get("generator") == label
                            ]
                            if not nodes_for_label:
                                continue
                            legend_label = label if label not in drawn_labels else None
                            nx.draw_networkx_nodes(
                                graph,
                                pos_full,
                                nodelist=nodes_for_label,
                                node_size=base_node_size,
                                node_color=[generator_colors[label]],
                                edgecolors="#f0f3f6",
                                linewidths=0.6,
                                label=legend_label,
                                ax=ax,
                            )
                            drawn_labels.add(label)

                        unknown_nodes = [
                            node for node, data in graph.nodes(data=True) if not data.get("generator")
                        ]
                        if unknown_nodes:
                            nx.draw_networkx_nodes(
                                graph,
                                pos_full,
                                nodelist=unknown_nodes,
                                node_size=base_node_size,
                                node_color="#cbd3d9",
                                edgecolors="#f0f3f6",
                                linewidths=0.6,
                                label="Unknown",
                                ax=ax,
                            )

                        other_edges = [edge for edge in graph.edges if edge not in path_edges]
                        if other_edges:
                            nx.draw_networkx_edges(
                                graph,
                                pos_full,
                                edgelist=other_edges,
                                arrows=True,
                                arrowstyle="->",
                                alpha=0.2,
                                width=0.6,
                                ax=ax,
                            )
                        if path_edges:
                            # Emphasize the critical path so it stands out visually.
                            nx.draw_networkx_edges(
                                graph,
                                pos_full,
                                edgelist=list(path_edges),
                                arrows=True,
                                arrowstyle="->",
                                alpha=1.0,
                                width=3.0,
                                edge_color="#d62728",
                                ax=ax,
                            )

                        # Gather per-depth statistics for CSV export
                        xs = [x for x, _ in pos_full.values()]
                        if xs:
                            min_x = min(xs)
                            max_x = max(xs)
                        else:
                            min_x = max_x = 0.0

                        depth_stats: Dict[int, Dict[str, Any]] = {}
                        for node in graph.nodes:
                            depth = _node_depth(int(node))
                            info = depth_stats.setdefault(depth, {"nodes": [], "critical": None, "siblings": set()})
                            info["nodes"].append(node)
                            if node in critical_nodes:
                                info["critical"] = node

                        for node in critical_nodes:
                            parent = parent_map.get(node)
                            if parent is None:
                                continue
                            depth = _node_depth(int(node))
                            siblings_local = [succ for succ in graph.successors(parent) if succ != node]
                            depth_stats.setdefault(
                                depth,
                                {"nodes": [], "critical": None, "siblings": set()},
                            )["siblings"].update(siblings_local)

                        sorted_depths = sorted(depth_stats.keys())
                        depth_rows: List[Dict[str, Any]] = []
                        for depth in sorted_depths:
                            info = depth_stats[depth]
                            nodes_at_depth = info.get("nodes", [])
                            critical_node = info.get("critical")
                            robustness_val = None
                            if critical_node is not None:
                                robustness_val = _numeric_robustness(
                                    graph.nodes[int(critical_node)].get("robustness")
                                )
                            siblings_set = {int(sib) for sib in info.get("siblings", set())}
                            siblings_count = len(siblings_set)
                            depth_count = len(nodes_at_depth)
                            if depth_count > 0 and critical_node is not None:
                                coverage_val = (1 + siblings_count) / depth_count
                            else:
                                coverage_val = 0.0
                            depth_rows.append(
                                {
                                    "depth": depth,
                                    "depth_node_count": depth_count,
                                    "critical_node": int(critical_node) if critical_node is not None else None,
                                    "critical_robustness": robustness_val,
                                    "sibling_count": siblings_count,
                                    "coverage_ratio": round(coverage_val, 4),
                                }
                            )

                        if depth_rows:
                            csv_path = os.path.join(folder, f"{p.stem}_depth_stats.csv")
                            with open(csv_path, "w", newline="") as csvfile:
                                fieldnames = [
                                    "depth",
                                    "depth_node_count",
                                    "critical_node",
                                    "critical_robustness",
                                    "sibling_count",
                                    "coverage_ratio",
                                ]
                                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                                writer.writeheader()
                                writer.writerows(depth_rows)

                        ys = [y for _, y in pos_full.values()]
                        if ys:
                            min_y = min(ys) - 0.5
                            max_y = max(ys) + 0.5
                        else:
                            min_y = -1.0
                            max_y = 1.0

                        ax.set_xlim(min_x - 0.5, max_x + 0.5)
                        ax.set_ylim(min_y, max_y)

                        handles, labels = ax.get_legend_handles_labels()
                        if handles:
                            ax.legend(loc="upper right", title="Generator")

                        ax.set_title(
                            "Lineage relationships (full tree, critical path highlighted)"
                        )
                        ax.axis("off")
                        fig.tight_layout()
                        fig.savefig(os.path.join(folder, f"{p.stem}_lineage.png"))
                        plt.close(fig)

                _write_efficiency_reports(folder, p.stem, df)
                _plot_best_curve(folder, p.stem, df)


    jsonl_files = list(folder.glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError("No .jsonl files found in the provided folder.")

    # Enforce filename rule: only allowed names may appear.
    # disallowed = [p.name for p in jsonl_files if p.name not in ALLOWED]
    # if disallowed:
    #     raise ValueError(
    #         "Found disallowed .jsonl files: "
    #         + ", ".join(disallowed)
    #         + ". Allowed names are: "
    #         + ", ".join(ALLOWED.keys())
    #     )

    total_records = 0
    parsed_root = folder / "parsed"
    parsed_root.mkdir(parents=True, exist_ok=True)

    for p in jsonl_files:
        kind = ALLOWED[p.name]
        if kind == "interactions":
            out_dir = parsed_root / "interactions"
            n = parse_interactions(p, out_dir)
            print(f"Parsed {n} records → {out_dir}")
            total_records += n
        elif kind in ("policy_full", "strategy_full"):
            suffix = "policy" if kind == "policy_full" else "strategy"
            out_dir = parsed_root / f"{suffix}_versions"
            n = parse_full(p, out_dir)
            print(f"Parsed {n} records → {out_dir}")
            total_records += n
        elif kind == "exp3_suggestions":
            out_dir = parsed_root / "exp3_suggestions"
            n = parse_exp3_suggestions(p, out_dir)
            print(f"Parsed {n} records → {out_dir}")
            total_records += n
        else:
            raise RuntimeError(f"Unhandled file kind: {kind}")

    if total_records == 0:
        print("No records were parsed.", file=sys.stderr)
        return 1

    return 0

if __name__ == "__main__":
    raise SystemExit(main())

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

2) Each allowed file is parsed with its specific logic:
   - interactions: emit core fields + blocks for prompt/response/context.
   - policy & strategy: emit ALL keys (strings as plain text; objects/arrays as pretty JSON).

3) Outputs are written to the SAME folder:
   - llm_interactions_parsed.txt
   - llm_policy_versions_parsed_full.txt
   - llm_strategy_versions_parsed_full.txt
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from datetime import datetime
import re
import sys
from typing import Iterable, Dict, Any, List
from datetime import timezone
import pandas as pd
import matplotlib.pyplot as plt
import os

ALLOWED = {
    "llm_interactions.jsonl": "interactions",
    "llm_policy_versions.jsonl": "policy_full",
    "llm_strategy_versions.jsonl": "strategy_full",
}

CONTROL_CHARS_RE = re.compile('[\u0000-\u0008\u000b-\u000c\u000e-\u001f]')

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

def parse_interactions(in_path: Path, out_path: Path) -> int:
    lines_out = [record_to_plain_text_interactions(rec, in_path) for rec in iter_jsonl(in_path)]
    out_path.write_text('\n'.join(lines_out) + '\n', encoding='utf-8')
    return len(lines_out)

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

def parse_full(in_path: Path, out_path: Path) -> int:
    lines_out = [record_to_plain_text_full(rec, in_path) for rec in iter_jsonl(in_path)]
    out_path.write_text('\n'.join(lines_out) + '\n', encoding='utf-8')
    return len(lines_out)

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
                continue
            df = pd.read_csv(p)
            plt.figure(figsize=(10,5))
            for name, sub in df.groupby("generator"):
                plt.scatter(sub["idx"], sub["robustness"], s=18, label=name)

            plt.xlabel("Index")
            plt.ylabel("robustness")
            plt.title("Robustness vs. Index by Generator")
            plt.legend(title="generator")
            plt.grid(True, linestyle="--", alpha=0.4)
            plt.tight_layout()
            plt.savefig(os.path.join(folder, f"{p.stem}.png"))

    jsonl_files = list(folder.glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError("No .jsonl files found in the provided folder.")

    # Enforce filename rule: only allowed names may appear.
    disallowed = [p.name for p in jsonl_files if p.name not in ALLOWED]
    if disallowed:
        raise ValueError(
            "Found disallowed .jsonl files: "
            + ", ".join(disallowed)
            + ". Allowed names are: "
            + ", ".join(ALLOWED.keys())
        )

    total_records = 0
    for p in jsonl_files:
        kind = ALLOWED[p.name]
        if kind == "interactions":
            out_path = folder / "llm_interactions_parsed.txt"
            n = parse_interactions(p, out_path)
            print(f"Parsed {n} records → {out_path}")
            total_records += n
        elif kind in ("policy_full", "strategy_full"):
            suffix = "policy" if kind == "policy_full" else "strategy"
            out_name = f"llm_{suffix}_versions_parsed_full.txt"
            out_path = folder / out_name
            n = parse_full(p, out_path)
            print(f"Parsed {n} records → {out_path}")
            total_records += n
        else:
            raise RuntimeError(f"Unhandled file kind: {kind}")

    if total_records == 0:
        print("No records were parsed.", file=sys.stderr)
        return 1

    return 0

if __name__ == "__main__":
    raise SystemExit(main())

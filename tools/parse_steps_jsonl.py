#!/usr/bin/env python3
"""Stream parser for bulky ReAct steps.jsonl experiment logs.

The raw `steps.jsonl` emitted by CTRLR experiments stores one gigantic JSON object per
line (often >4 MB).  This helper rewrites that stream into bite-sized JSON entries
so you can grep or import them without specialized tooling or diffing the raw log.

Usage
-----
python tools/parse_steps_jsonl.py \
    --input Experiments/.../steps.jsonl \
    --output ~/tmp/steps.jsonl          # optional: append-only consolidated file
    --output-dir Experiments/.../parsed # optional: emit per-record JSON snapshots
    --state-file Experiments/.../parsed/state.json # optional: resume from last line
    --inputs REF THR                    # optional: only keep specific input signals

Each emitted line (and JSON snapshot on disk) contains:
- step_index: high-level orchestrator step counter
- record_step_id / parent_step_id: identifiers from the search tree
- arm_label/source: controller metadata
- robustness: robustness scalar reported for the record
- reward: controller reward recorded for the enclosing step
- inputs: filtered copy of the observation inputs (defaults to all signals)
- outputs: lightweight summary (currently only `metrics` if available)

`--output-dir` creates `index.jsonl` plus one JSON file per record under
`<output-dir>/records/`, making it easy to inspect incremental progress mid-run.
Pair it with `--state-file` to resume parsing only the newly appended part of
`steps.jsonl` between calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Iterator, Mapping, MutableMapping, Sequence, TextIO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to the giant steps.jsonl file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output file; defaults to stdout",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for parsed artifacts (index.jsonl + per-record JSON snapshots)",
    )
    parser.add_argument(
        "--inputs",
        nargs="*",
        default=None,
        help="Names of input signals to keep (default: keep every signal)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional limit on number of rows to emit",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        help="Optional JSON file storing the last processed line for incremental runs",
    )
    return parser.parse_args()


def iter_lines(path: Path, start_from: int = 1) -> Iterator[tuple[int, str]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if line_no < start_from:
                continue
            stripped = line.strip()
            if not stripped:
                continue
            yield line_no, stripped


def filter_inputs(inputs: Mapping[str, object] | None, keep: Sequence[str] | None) -> Mapping[str, object]:
    if inputs is None:
        return {}
    if not keep:
        return inputs
    return {name: inputs[name] for name in keep if name in inputs}


def summarize_outputs(outputs: Mapping[str, object] | None) -> Mapping[str, object]:
    if not outputs:
        return {}
    summary: MutableMapping[str, object] = {}
    metrics = outputs.get("metrics")
    if metrics is not None:
        summary["metrics"] = metrics
    return summary


def flatten_records(
    blob: Mapping[str, object],
    keep_inputs: Sequence[str] | None,
) -> Iterable[Mapping[str, object]]:
    observing = blob.get("observing") or {}
    obs_outputs = observing.get("outputs") or {}
    reward = obs_outputs.get("reward")
    records = obs_outputs.get("observation_records") or []
    for record in records:
        inputs = filter_inputs(record.get("inputs"), keep_inputs)
        outputs = summarize_outputs(record.get("outputs"))
        yield {
            "step_index": blob.get("step_index"),
            "record_step_id": record.get("step_id"),
            "parent_step_id": record.get("parent_step_id"),
            "arm_label": record.get("arm_label"),
            "source": record.get("source"),
            "robustness": record.get("robustness"),
            "reward": reward,
            "inputs": inputs,
            "outputs": outputs,
        }


def load_state(path: Path | None) -> int:
    if path is None or not path.exists():
        return 0
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        return int(state.get("last_line", 0))
    except (ValueError, OSError):
        return 0


def save_state(path: Path | None, line_no: int) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"last_line": int(line_no)}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def ensure_output_dir(base: Path | None) -> tuple[Path | None, Path | None, TextIO | None]:
    if base is None:
        return None, None, None
    base.mkdir(parents=True, exist_ok=True)
    records_dir = base / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    index_path = base / "index.jsonl"
    index_handle = index_path.open("a", encoding="utf-8")
    return records_dir, index_path, index_handle


def record_filename(line_no: int, row_number: int, row: Mapping[str, object]) -> str:
    parts: list[str] = []
    step_index = row.get("step_index")
    record_step_id = row.get("record_step_id")
    if isinstance(step_index, int):
        parts.append(f"loop{step_index:05d}")
    if isinstance(record_step_id, int):
        parts.append(f"record{record_step_id:05d}")
    parts.append(f"line{line_no:08d}")
    parts.append(f"row{row_number:06d}")
    return "_".join(parts) + ".json"


def dump_row(row: Mapping[str, object], handles: Sequence[TextIO]) -> None:
    for handle in handles:
        json.dump(row, handle, ensure_ascii=True)
        handle.write("\n")


def dump_record_file(records_dir: Path | None, filename: str, row: Mapping[str, object]) -> None:
    if records_dir is None:
        return
    target = records_dir / filename
    with target.open("w", encoding="utf-8") as handle:
        json.dump(row, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main() -> int:
    args = parse_args()
    last_processed_line = load_state(args.state_file)
    start_from = last_processed_line + 1 if last_processed_line > 0 else 1

    output_handles: list[TextIO] = []
    closers: list[TextIO] = []

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        handle = args.output.open("a", encoding="utf-8")
        output_handles.append(handle)
        closers.append(handle)

    records_dir, _, index_handle = ensure_output_dir(args.output_dir)
    if index_handle is not None:
        output_handles.append(index_handle)
        closers.append(index_handle)

    if not output_handles:
        output_handles.append(sys.stdout)

    rows_emitted = 0
    last_line_seen = last_processed_line
    try:
        for line_no, payload in iter_lines(args.input, start_from=start_from):
            last_line_seen = line_no
            try:
                blob = json.loads(payload)
            except json.JSONDecodeError as exc:
                print(f"Skipping malformed JSON on line {line_no}: {exc}", file=sys.stderr)
                continue
            for row in flatten_records(blob, args.inputs):
                dump_row(row, output_handles)
                dump_record_file(
                    records_dir,
                    record_filename(line_no, rows_emitted + 1, row),
                    row,
                )
                rows_emitted += 1
                if args.max_rows and rows_emitted >= args.max_rows:
                    save_state(args.state_file, last_line_seen)
                    return 0
        save_state(args.state_file, last_line_seen)
        return 0
    finally:
        for handle in closers:
            handle.close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

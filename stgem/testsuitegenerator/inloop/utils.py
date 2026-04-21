"""Utility helpers for the conversation-stateless in-loop stack."""

from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Any, Dict, Iterable, List, Sequence, Tuple

GATE_PASS = "Pass"
GATE_SCHEMA = "SchemaViolation"
GATE_CONSTRAINT = "ConstraintViolation"
GATE_INBATCH = "InBatchNoveltyViolation"
GATE_HISTORY = "HistoryNoveltyViolation"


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


__all__ = [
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

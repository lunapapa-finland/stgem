"""Prompt truncation helpers for LLM prompts."""

from __future__ import annotations

import json
import random
from typing import Any, Dict, List, Tuple


def rough_token_length(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text.split()))


def truncate_prompt_to_budget(prompt: str, max_tokens: int) -> str:
    tokens = prompt.split()
    if len(tokens) <= max_tokens:
        return prompt
    return " ".join(tokens[:max_tokens]) + " ..."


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
    "rough_token_length",
    "truncate_prompt_to_budget",
    "truncate_history_for_prompt",
]

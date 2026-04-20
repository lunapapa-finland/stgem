"""Preset parameters and status flags for the LLM in-loop stack.

These intentionally mirror the legacy helpers but keep everything in one place
to simplify maintenance and reduce import churn.
"""

from __future__ import annotations

from typing import Any, Dict


# Loop statuses (paper: Running/Falsified/BudgetExhausted/InteractionFailure)
STATUS_RUNNING = "Running"
STATUS_FALSIFIED = "Falsified"
STATUS_BUDGET_EXHAUSTED = "BudgetExhausted"
STATUS_INTERACTION_FAILURE = "InteractionFailure"


# Structured defaults to keep categories visible and editable in one spot.
# Note: novelty_tol is an implementation aid for near-duplicate filtering; the paper does not fix its value.
DEFAULT_CLIENT_PARAMETERS: Dict[str, Any] = {
    "model_type": "mock",
    "model": "mock_inloop",
    # Hint for OpenAI reasoning models to prefer cheaper calls when supported.
    "effort": "low",
    # Per-request timeout (seconds) for OpenAI calls; lifted to reasoning models.
    "request_timeout": 500,
}

DEFAULT_PROMPT_PARAMETERS: Dict[str, Any] = {
    "max_tokens": 1_000_000,  # generous cap; truncated later per prompt budget
    "system_prompt": "",  # templated prompts provide their own system role; keep empty
    "truncate_k": 1500,
    "truncate_k_prime": 0,
}

DEFAULT_SCHEDULER: Dict[str, Any] = {
    "eta": 0.0,  # paper: eta
    "q_min": 1.0,  # paper: q_min lower bound on LLM proposer prob
}

DEFAULT_LOOP_PARAMETERS: Dict[str, Any] = {
    "execution_budget": 1500,  # paper: budget B
    'record_traces': False,  # whether to record generated traces; not in paper
    "stop_on_falsification": True,  # If False, continue until Limit says stop.
    "max_step": 5,  # paper: max iterations if budget not hit
    "history_limit": 15,  # implementation convenience; not fixed in paper
    "max_candidates": 8,  # paper: batch cap M
    "retry_limit": 5,  # paper: retry cap T_max
    "novelty_tol": 0.00,  # implementation: near-duplicate filter tolerance
    "initial_weights": {"LLM": 1.0, "Stochastic": 0.0},  # starting weights for scheduler (paper w_L, w_S)
}


# Optional interface aliasing layer for LLM-facing prompts/schemas.
# When enabled, the LLM sees IN_i / OUT_i names while runtime still evaluates
# on original feature names.
DEFAULT_INTERFACE_ALIASING: Dict[str, Any] = {
    "enabled": False,
    "dump_filename": "interface_alias_map.json",
}


def get_LLM_inloop_parameters(identifier: str = "default") -> dict[str, Any]:
    """Return a copy of the parameter set for the given identifier."""

    match identifier.lower():
        case "default":
            params: dict[str, Any] = {
                **DEFAULT_LOOP_PARAMETERS,
                "scheduler": dict(DEFAULT_SCHEDULER),
                "client_parameters": dict(DEFAULT_CLIENT_PARAMETERS),
                "prompt_parameters": dict(DEFAULT_PROMPT_PARAMETERS),
                "interface_aliasing": dict(DEFAULT_INTERFACE_ALIASING),
            }
            return params
        case _:
            raise ValueError(f"Unknown in-loop identifier '{identifier}'.")


__all__ = [
    "DEFAULT_CLIENT_PARAMETERS",
    "DEFAULT_PROMPT_PARAMETERS",
    "DEFAULT_SCHEDULER",
    "DEFAULT_LOOP_PARAMETERS",
    "DEFAULT_INTERFACE_ALIASING",
    "STATUS_RUNNING",
    "STATUS_FALSIFIED",
    "STATUS_BUDGET_EXHAUSTED",
    "STATUS_INTERACTION_FAILURE",
    "get_LLM_inloop_parameters",
]

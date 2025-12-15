"""Configuration backbone for the ReAct refactor.

Phase 1 of the refactor plan focuses on centralizing *all* knobs that the
upcoming Test Suite Generator (TSG), Uniform/LLM generators, controllers, and
prompt builders will depend on. This module provides:

* Canonical method identifiers (RAND, LLMR_BASE, LLMR_EN, CTRLR_BASE, CTRLR_EN).
* A parameter catalogue describing which sections exist and what they control.
* An environment-aware factory (`get_ReAct_parameters`) that returns a validated
  nested mapping usable as `tsg_parameters` in experiments.
* Utility helpers (`ParametersReact.require`, `ParametersReact.get_path`) to
  encourage explicit validation in downstream modules.

The functions/classes defined here are intentionally self-contained to avoid
tight coupling with the legacy parameter helpers. New modules created during
later phases should import from this file exclusively when reading
configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import copy
import os
import re
from pathlib import Path
import uuid
from typing import Any, Dict, Mapping, Sequence


class ParameterValidationError(ValueError):
    """Raised when configuration keys are missing or inconsistent."""


class UnknownMethodError(ParameterValidationError):
    """Raised when `identifier` cannot be mapped to a supported method."""


class ParametersReact(dict):
    """Dictionary-like container providing validation helpers for configs."""

    def copy(self) -> "ParametersReact":  # type: ignore[override]
        return ParametersReact(copy.deepcopy(self))

    def require(self, keys: Sequence[str]) -> "ParametersReact":
        """Assert that all dotted-key paths exist.

        Args:
            keys: iterable of dotted paths (e.g. "limit.max_executions").
        Raises:
            ParameterValidationError if any path is missing.
        """

        missing: list[str] = []
        for path in keys:
            if _get_path(self, path, _MISSING) is _MISSING:
                missing.append(path)

        if missing:
            raise ParameterValidationError(
                f"Missing required configuration key(s): {', '.join(missing)}"
            )

        return self

    def get_path(self, path: str, default: Any | None = None) -> Any | None:
        """Retrieve a dotted-path entry with a default."""

        return _get_path(self, path, default)


class MethodID(str, Enum):
    RAND = "RAND"
    LLMR_BASE = "LLMR_BASE"
    LLMR_EN = "LLMR_EN"
    CTRLR_BASE = "CTRLR_BASE"
    CTRLR_EN = "CTRLR_EN"

    @classmethod
    def from_identifier(cls, identifier: str | None) -> "MethodID":
        """Normalize arbitrary identifiers into a supported enum member."""

        if identifier is None or identifier.strip() == "":
            return cls.LLMR_EN

        normalized = identifier.upper().replace("-", "_")
        normalized = normalized.replace("+", "_").replace(" ", "")

        try:
            return cls[normalized]
        except KeyError as exc:
            raise UnknownMethodError(
                f"Unknown ReAct method identifier '{identifier}'."
            ) from exc


@dataclass(frozen=True)
class MethodProfile:
    method: MethodID
    reasoner: str
    toolset: tuple[str, ...]
    arms: tuple[str, ...]
    uses_llm_reasoner: bool
    default_add_on: bool
    description: str


METHOD_PROFILES: dict[MethodID, MethodProfile] = {
    MethodID.RAND: MethodProfile(
        method=MethodID.RAND,
        reasoner="RAND",
        toolset=("UNIFORM",),
        arms=("UNIFORM",),
        uses_llm_reasoner=False,
        default_add_on=False,
        description="Baseline that always explores with the uniform generator.",
    ),
    MethodID.LLMR_BASE: MethodProfile(
        method=MethodID.LLMR_BASE,
        reasoner="LLMR",
        toolset=("UNIFORM", "LLM"),
        arms=("LLM",),
        uses_llm_reasoner=True,
        default_add_on=False,
        description="LLM handles Reason+Act with base (non-enriched) context.",
    ),
    MethodID.LLMR_EN: MethodProfile(
        method=MethodID.LLMR_EN,
        reasoner="LLMR",
        toolset=("UNIFORM", "LLM"),
        arms=("LLM",),
        uses_llm_reasoner=True,
        default_add_on=True,
        description="LLM handles Reason+Act with enriched tree/STL hints.",
    ),
    MethodID.CTRLR_BASE: MethodProfile(
        method=MethodID.CTRLR_BASE,
        reasoner="CTRLR",
        toolset=("UNIFORM", "LLM"),
        arms=("UNIFORM", "LLM"),
        uses_llm_reasoner=False,
        default_add_on=False,
        description="Controller EXP3 decides, LLM only generates candidates.",
    ),
    MethodID.CTRLR_EN: MethodProfile(
        method=MethodID.CTRLR_EN,
        reasoner="CTRLR",
        toolset=("UNIFORM", "LLM"),
        arms=("UNIFORM", "LLM"),
        uses_llm_reasoner=False,
        default_add_on=True,
        description="Controller EXP3 + enriched tree/STL features.",
    ),
}


PARAMETER_CATALOGUE: dict[str, dict[str, Any]] = {
    "experiment": {
        "description": "High-level metadata: method selection, targets, seeds.",
        "keys": [
            "method_id",
            "add_on",
            "generator_selection_strategy",
            "experiment.tag",
            "experiment.seeds",
            "experiment.targets",
            "experiment.max_children",
        ],
    },
    "limit": {
        "description": "Execution budget information shared with Limit objects.",
        "keys": ["limit.type", "limit.max_executions"],
    },
    "llm": {
        "description": "Client/prompt settings for OpenAI-style calls.",
        "keys": [
            "llm.model",
            "llm.temperature",
            "llm.max_output_tokens",
            "llm.request_timeout",
            "llm.provider",
            "llm.client.name",
            "llm.client.api_base",
            "llm.client.api_key_env",
            "llm.client.max_retries",
            "llm.client.max_calls",
        ],
    },
    "uniform": {
        "description": "Uniform generator knobs (bounds + seeds).",
        "keys": ["uniform.seed", "uniform.bounds_source"],
    },
    "exp3": {
        "description": "Arm selector hyperparameters (degenerates to 1 arm).",
        "keys": ["exp3.enabled", "exp3.arms", "exp3.gamma", "exp3.learning_rate"],
    },
    "prompt": {
        "description": "Prompt-builder enrichment toggles.",
        "keys": ["prompt.include_tree_context", "prompt.include_stl_hints"],
    },
    "schema": {
        "description": "LLM JSON schema definitions per reasoner type.",
        "keys": ["schema.reasoning.fields", "schema.acting.fields"],
    },
    "logging": {
        "description": "Filesystem layout for logs/exports.",
        "keys": [
            "logging.results_root",
            "logging.run_dir",
            "logging.run_id",
            "logging.validation_log_path",
        ],
    },
    "reward": {
        "description": "Reward shaping weights for robustness vs hint coverage.",
        "keys": [
            "reward.robustness_weight",
            "reward.hint_weight",
        ],
    },
}


def get_ReAct_parameters(identifier: str | None, execution_budget: int | None = None) -> ParametersReact:
    """Return validated configuration for the requested ReAct method."""

    method = MethodID.from_identifier(identifier)
    profile = METHOD_PROFILES[method]
    budget = _resolve_budget(execution_budget)

    seeds = _resolve_seeds()
    add_on = _resolve_add_on(profile)
    targets = _resolve_targets()
    reasoner_config = _build_reasoner_section(profile)
    limit_config = _build_limit_section(budget)
    experiment_section = _build_experiment_section(method, add_on, seeds, targets, budget)
    llm_section = _build_llm_section(seeds)
    uniform_section = _build_uniform_section(seeds)
    prompt_section = _build_prompt_section(add_on, profile)
    exp3_section = _build_exp3_section(profile)
    logging_section = _build_logging_section(method, targets, seeds)
    reward_section = _build_reward_section(add_on)
    schema_section = _build_schema_section(profile)
    surrogate_stl_section = _build_surrogate_stl_section()

    parameters = ParametersReact(
        {
            "method_id": method.value,
            "add_on": add_on,
            "generator_selection_strategy": _resolve_generator_strategy(method, add_on),
            "reasoner": reasoner_config,
            "experiment": experiment_section,
            "limit": limit_config,
            "llm": llm_section,
            "uniform": uniform_section,
            "prompt": prompt_section,
            "exp3": exp3_section,
            "logging": logging_section,
            "reward": reward_section,
            "schema": schema_section,
            "catalogue": PARAMETER_CATALOGUE,
            "surrogate_stl": surrogate_stl_section,
        }
    )

    parameters.require(
        [
            "method_id",
            "experiment.tag",
            "experiment.seeds",
            "limit.max_executions",
            "reasoner.type",
            "llm.model",
            "prompt.include_tree_context",
            "logging.run_id",
        ]
    )

    return parameters


# ---------------------------------------------------------------------------
# Internal helpers


_MISSING = object()


def _get_path(data: Mapping[str, Any], path: str, default: Any) -> Any:
    current: Any = data
    for part in path.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        else:
            return default
    return current


def _resolve_budget(execution_budget: int | None) -> int:
    env_budget = _env_int("STGEM_REACT_EXECUTION_BUDGET", 1500)
    budget = execution_budget if execution_budget is not None else env_budget
    if budget < 1:
        raise ParameterValidationError("Execution budget must be positive.")
    return budget


def _resolve_seeds() -> list[int]:
    default_seed = 2
    seed_env = os.getenv("STGEM_REACT_SEEDS")
    if not seed_env:
        return [default_seed]
    seeds: list[int] = []
    for raw in seed_env.split(","):
        raw = raw.strip()
        if not raw:
            continue
        try:
            seeds.append(int(raw))
        except ValueError as exc:
            raise ParameterValidationError(
                f"Invalid seed '{raw}' in STGEM_REACT_SEEDS."
            ) from exc
    if not seeds:
        seeds = [default_seed]
    return seeds


def _resolve_add_on(profile: MethodProfile) -> bool:
    env_value = os.getenv("STGEM_REACT_ADD_ON")
    if env_value is None:
        return profile.default_add_on
    add_on = _env_bool("STGEM_REACT_ADD_ON", profile.default_add_on)
    if profile.method is MethodID.RAND and add_on:
        raise ParameterValidationError("RAND configuration does not support add_on=True.")
    return add_on


def _resolve_targets() -> list[dict[str, Any]]:
    default_targets = [
        {
            "benchmark": "NN",
            "requirements": ["NNB"],
        }
    ]
    targets_env = os.getenv("STGEM_REACT_TARGETS")
    if not targets_env:
        return default_targets

    targets: list[dict[str, Any]] = []
    for chunk in targets_env.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        benchmark, _, reqs = chunk.partition(":")
        benchmark = benchmark.strip()
        if benchmark == "":
            raise ParameterValidationError(
                f"Malformed target definition '{chunk}'; missing benchmark name."
            )
        requirement_tokens = [r.strip() for r in reqs.split("|") if r.strip()]
        if not requirement_tokens:
            raise ParameterValidationError(
                f"Malformed target definition '{chunk}'; missing requirements."
            )
        targets.append({"benchmark": benchmark, "requirements": requirement_tokens})

    return targets or default_targets


def _build_reasoner_section(profile: MethodProfile) -> dict[str, Any]:
    return {
        "type": profile.reasoner,
        "toolset": profile.toolset,
        "arm_labels": profile.arms,
        "uses_llm_reasoner": profile.uses_llm_reasoner,
        "description": profile.description,
    }


def _build_limit_section(budget: int) -> dict[str, Any]:
    return {
        "type": "ExecutionCount",
        "max_executions": budget,
        "stl_monitor_invocations": budget,
    }

def _build_surrogate_stl_section() -> dict[str, Any]:
    depth_weight = 0.3
    time_weight = 0.2

    return {
        "depth_weight": float(depth_weight),
        "time_weight": float(time_weight),
    }


def _build_experiment_section(
    method: MethodID,
    add_on: bool,
    seeds: list[int],
    targets: list[dict[str, Any]],
    budget: int,
) -> dict[str, Any]:
    experiment_tag = _env_str(
        "STGEM_REACT_EXPERIMENT_TAG", f"{method.value}_ReAct"
    )
    sut_package = _env_str("STGEM_REACT_MODELS_PACKAGE", "models")
    requirement_module = _env_str(
        "STGEM_REACT_REQUIREMENT_MODULE", "models.config"
    )
    return {
        "tag": experiment_tag,
        "method_id": method.value,
        "add_on": add_on,
        "seeds": seeds,
        "targets": targets,
        "max_children": 1,
        "budget": budget,
        "models_package": sut_package,
        "requirement_module": requirement_module,
    }


def _build_llm_section(seeds: list[int]) -> dict[str, Any]:
    model_name = _env_str("STGEM_REACT_LLM_MODEL", "gpt-4.1-mini")
    temperature = _env_float("STGEM_REACT_LLM_TEMPERATURE", 0.2)
    top_p = _env_float("STGEM_REACT_LLM_TOP_P", 0.9)
    max_tokens = _env_int("STGEM_REACT_LLM_MAX_TOKENS", 800)
    freq_penalty = _env_float("STGEM_REACT_LLM_FREQ_PENALTY", 0.0)
    pres_penalty = _env_float("STGEM_REACT_LLM_PRES_PENALTY", 0.0)
    request_timeout = _env_float("STGEM_REACT_LLM_TIMEOUT", 60.0)
    provider_name = _env_str("STGEM_REACT_LLM_PROVIDER", "mock")
    client_name = _env_str("STGEM_REACT_LLM_CLIENT", provider_name)
    max_retries = _env_int("STGEM_REACT_LLM_MAX_RETRIES", 2)
    retry_backoff = _env_float("STGEM_REACT_LLM_RETRY_BACKOFF_SECONDS", 2.0)
    max_calls = _env_int("STGEM_REACT_LLM_MAX_CALLS", 0)
    max_input_tokens = _env_int("STGEM_REACT_LLM_MAX_INPUT_TOKENS", 0)
    max_output_tokens = _env_int("STGEM_REACT_LLM_MAX_OUTPUT_TOKENS", 0)
    max_total_tokens = _env_int("STGEM_REACT_LLM_MAX_TOTAL_TOKENS", 0)
    input_cost_per_1k = _env_float("STGEM_REACT_LLM_INPUT_COST_PER_1K", 0.0)
    output_cost_per_1k = _env_float("STGEM_REACT_LLM_OUTPUT_COST_PER_1K", 0.0)
    log_usage = _env_bool("STGEM_REACT_LLM_LOG_USAGE", True)
    seed_override = os.getenv("STGEM_REACT_LLM_SEED")
    llm_seed = int(seed_override) if seed_override else seeds[0]
    normalized_model = model_name.lower()
    reasoning_effort: str | None = None
    if normalized_model.startswith("gpt-5"):
        reasoning_effort = _env_str("STGEM_REACT_LLM_EFFORT", "low")

    payload = {
        "model": model_name,
        "temperature": temperature,
        "top_p": top_p,
        "max_output_tokens": max_tokens,
        "frequency_penalty": freq_penalty,
        "presence_penalty": pres_penalty,
        "request_timeout": request_timeout,
        "seed": llm_seed,
        "response_format": "json_object",
        "provider": provider_name,
        "client": {
            "name": client_name,
            "provider": provider_name,
            "api_base": os.getenv("STGEM_REACT_LLM_API_BASE", "https://api.openai.com/v1"),
            "api_key_env": _env_str("STGEM_REACT_LLM_API_KEY_ENV", "OPENAI_API_KEY"),
            "max_retries": max_retries,
            "retry_backoff_seconds": retry_backoff,
            "max_calls": max_calls,
            "max_input_tokens": max_input_tokens,
            "max_output_tokens": max_output_tokens,
            "max_total_tokens": max_total_tokens,
            "log_usage": log_usage,
            "pricing": {
                "input_usd_per_1k_tokens": input_cost_per_1k,
                "output_usd_per_1k_tokens": output_cost_per_1k,
            },
            "request_timeout": request_timeout,
        },
    }
    if reasoning_effort is not None:
        payload["generating_reasoning"] = {"effort": reasoning_effort}
    return payload


def _build_uniform_section(seeds: list[int]) -> dict[str, Any]:
    return {
        "seed": seeds[0],
        "sampler": "UniformG",
        "bounds_source": "sut.search_space",
    }


def _build_prompt_section(add_on: bool, profile: MethodProfile) -> dict[str, Any]:
    history_limit = _env_int("STGEM_REACT_PROMPT_HISTORY", 8)
    return {
        "include_tree_context": add_on,
        "include_stl_hints": add_on,
        "recent_history_limit": history_limit,
        "reasoner": profile.reasoner,
    }


def _build_exp3_section(profile: MethodProfile) -> dict[str, Any]:
    arms = profile.arms or ("UNIFORM",)
    enabled = True
    gamma_default = 0.02 if len(arms) > 1 else 0.07
    gamma = _env_float("STGEM_REACT_EXP3_GAMMA", gamma_default)
    learning_rate = _env_float("STGEM_REACT_EXP3_LR", 0.2)
    reward_clip = _env_float("STGEM_REACT_EXP3_REWARD_CLIP", 1.0)
    mode = _env_str("STGEM_REACT_EXP3_MODE", "best").lower()
    baseline_decay = _env_float("STGEM_REACT_EXP3_BASELINE_DECAY", 0.1)
    prior_distribution: dict[str, float] | None = None
    prior_strength = 0.0
    if set(arms) == {"UNIFORM", "LLM"}:
        raw_prior = _env_str("STGEM_REACT_EXP3_PRIOR", "LLM:0.85,UNIFORM:0.15")
        prior_distribution = _parse_exp3_prior(raw_prior)
        prior_strength = max(0.0, min(1.0, _env_float("STGEM_REACT_EXP3_PRIOR_STRENGTH", 0.3)))
    return {
        "enabled": enabled,
        "arms": list(arms),
        "gamma": gamma if enabled else 0.0,
        "learning_rate": learning_rate if enabled else 0.0,
        "reward_clip": [0.0, max(0.0, reward_clip)],
        "mode": mode,
        "baseline_decay": max(1e-6, min(1.0, baseline_decay)),
        "prior_distribution": prior_distribution,
        "prior_strength": prior_strength,
    }


def _build_reward_section(add_on: bool) -> dict[str, Any]:
    if add_on:
        alpha = 0.8
        beta = 0.2
    else:
        alpha = 1.0
        beta = 0.0
    return {
        "robustness_weight": float(alpha),
        "hint_weight": float(beta),
        "dynamic_weights": _default_dynamic_reward_config(add_on, alpha + beta),
    }


def _parse_exp3_prior(raw_prior: str | None) -> dict[str, float] | None:
    if not raw_prior:
        return None
    entries = [token.strip() for token in str(raw_prior).split(",") if token.strip()]
    prior: dict[str, float] = {}
    for item in entries:
        if ":" in item:
            label, value = item.split(":", 1)
        else:
            label, value = item, "1"
        label = label.strip()
        if not label:
            continue
        try:
            weight = float(value)
        except (TypeError, ValueError):
            continue
        if weight <= 0.0:
            continue
        prior[label.upper()] = weight
    if not prior:
        return None
    total = sum(prior.values())
    return {label: weight / total for label, weight in prior.items()}


def _default_dynamic_reward_config(add_on: bool, total_weight: float) -> dict[str, Any]:
    """Return default dynamic reward policy parameters."""

    if not add_on:
        return {"enabled": False}

    normalized_total = total_weight if total_weight > 0 else 1.0
    return {
        "enabled": True,
        "min_alpha": 0.4 * normalized_total,
        "max_alpha": 0.95 * normalized_total,
        "stagnation_window": 6,
        "stagnation_tolerance": 2e-3,
        "near_zero_band": 0.05,
        "variance_window": 6,
        "coverage_variance_floor": 1e-3,
        "coverage_bias": 0.25,
    }


def _build_logging_section(method: MethodID, targets: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    results_root = Path(_env_str("STGEM_REACT_RESULTS_ROOT", "./Experiments"))
    method_root = results_root / f"{method.value}_Results"
    run_id = os.getenv("STGEM_REACT_RUN_ID") or _compose_run_name(method, targets, seeds)
    run_dir = method_root / run_id
    return {
        "results_root": str(results_root),
        "method_root": str(method_root),
        "run_dir": str(run_dir),
        "run_id": run_id,
        "step_sections_log_path": str(run_dir / "steps.jsonl"),
        "validation_log_path": str(run_dir / "validation.jsonl"),
        "summary_path": str(run_dir / "summary.json"),
    }


def _compose_run_name(method: MethodID, targets: list[dict[str, Any]], seeds: list[int]) -> str:
    benchmark = "benchmark"
    requirement_token = "requirements"
    if targets:
        benchmark = targets[0].get("benchmark") or benchmark
        requirements = targets[0].get("requirements") or []
        if requirements:
            requirement_token = "+".join(str(req) for req in requirements)
    seed_value = seeds[0] if seeds else 0
    raw_name = f"{benchmark}_{requirement_token}_{method.value}_{seed_value}"
    safe_name = re.sub(r"[^A-Za-z0-9_.+-]", "_", raw_name)
    unique_suffix = uuid.uuid4().hex[:12]
    return f"{safe_name}_{unique_suffix}"


def _build_schema_section(profile: MethodProfile) -> dict[str, Any]:
    if profile.reasoner == "LLMR":
        reasoning_names = ["explore", "rationale"]
        reasoning_spec = {
            "explore": {
                "type": "bool",
                "required": True,
                "default": True,
            },
            "rationale": {
                "type": "string",
                "allow_null": True,
                "default": "LLM rationale unavailable (schema enforcement).",
            },
        }
        reasoning_fallback = {
            "explore": True,
            "rationale": "Schema fallback enforced safe exploration.",
        }
    else:
        reasoning_names = ["explore", "controller_rationale"]
        reasoning_spec = {
            "explore": {
                "type": "bool",
                "required": True,
                "default": True,
            },
            "controller_rationale": {
                "type": "string",
                "allow_null": True,
                "default": "Controller rationale unavailable (schema enforcement).",
            },
        }
        reasoning_fallback = {
            "explore": True,
            "controller_rationale": "Schema fallback enforced safe exploration.",
        }

    acting_names = ["candidates", "parent_id", "input_candidates", "comment"]
    candidate_spec = {
        "parent_id": {
            "type": "string",
            "allow_null": True,
            "default": None,
        },
        "input_candidates": {
            "type": "object",
            "required": True,
            "default": {},
        },
        "comment": {
            "type": "string",
            "allow_null": True,
            "default": None,
        },
    }

    return {
        "reasoning": {
            "mode": profile.reasoner,
            "fields": reasoning_names,
            "field_spec": reasoning_spec,
            "fallback": reasoning_fallback,
        },
        "acting": {
            "fields": acting_names,
            "field_spec": {
                "candidates": {
                    "type": "list",
                    "item_spec": candidate_spec,
                }
            },
            "candidate_spec": candidate_spec,
            "max_candidates": 1,
            "fallback": {
                "candidates": [],
            },
        },
        "recovery": {
            "max_attempts": 1,
            "log_raw_excerpt": True,
        },
    }


def _resolve_generator_strategy(method: MethodID, add_on: bool) -> str:
    suffix = "EN" if add_on else "BASE"
    if method is MethodID.RAND:
        return method.value
    if method in {MethodID.LLMR_BASE, MethodID.LLMR_EN}:
        return f"LLMR_{suffix}"
    if method in {MethodID.CTRLR_BASE, MethodID.CTRLR_EN}:
        return f"CTRLR_{suffix}"
    return method.value


def _env_str(key: str, default: str) -> str:
    value = os.getenv(key)
    return value if value not in {None, ""} else default


def _env_int(key: str, default: int) -> int:
    value = os.getenv(key)
    if value in {None, ""}:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ParameterValidationError(f"Environment variable {key} must be an integer.") from exc


def _env_float(key: str, default: float) -> float:
    value = os.getenv(key)
    if value in {None, ""}:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ParameterValidationError(f"Environment variable {key} must be a float.") from exc


def _env_bool(key: str, default: bool) -> bool:
    value = os.getenv(key)
    if value in {None, ""}:
        return default
    truthy = {"1", "true", "yes", "on"}
    falsy = {"0", "false", "no", "off"}
    normalized = value.strip().lower()
    if normalized in truthy:
        return True
    if normalized in falsy:
        return False
    raise ParameterValidationError(f"Environment variable {key} must be boolean-like.")


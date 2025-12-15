"""Shared JSON schema helpers for ReAct LLM prompts."""

from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict, List, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, conlist


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


_MAX_RATIONALE_CHARS = _env_int("STGEM_REACT_RATIONALE_MAX_CHARS", 1200)
_MAX_COMMENT_CHARS = _env_int("STGEM_REACT_COMMENT_MAX_CHARS", 800)
_MAX_STEP_REASON_CHARS = _env_int("STGEM_REACT_STEP_REASON_MAX_CHARS", 400)


class ReasoningPayload(BaseModel):
    """Canonical schema for Reasoning responses."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"additionalProperties": False})

    explore: bool = Field(..., description="True for exploration, False for exploitation.")
    rationale: str = Field(
        ...,
        min_length=1,
        max_length=_MAX_RATIONALE_CHARS,
        description="Explanation for the chosen strategy.",
    )
    step_id: int | None = Field(
        ...,
        description="Numeric ReAct Loop Step id to exploit when explore is False; null when exploring.",
    )
    step_id_reason: str | None = Field(
        ...,
        max_length=_MAX_STEP_REASON_CHARS,
        description="Short justification for the selected ReAct Loop Step.",
    )


class ActingCandidatePayload(BaseModel):
    """Schema describing a single candidate refinement."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"additionalProperties": False})

    parent_id: int | None = Field(
        ...,
        description="Numeric identifier of the ReAct Loop Step being refined; null starts a new root lineage.",
    )
    input_candidates: Dict[str, Any] = Field(
        ...,
        description="Concrete test input proposal.",
        json_schema_extra={"additionalProperties": False},
    )
    comment: str = Field(
        ...,
        min_length=1,
        max_length=_MAX_COMMENT_CHARS,
        description="Brief note describing why this candidate should reduce robustness.",
    )


class ActingPayload(BaseModel):
    """Schema for Acting responses (list of candidate refinements)."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"additionalProperties": False})

    candidates: conlist(ActingCandidatePayload, min_length=1) = Field(
        ..., description="One or more candidate refinements."
    )


def reasoning_schema_json(indent: int = 2) -> str:
    """Return the serialized JSON schema for reasoning responses."""

    return json.dumps(ReasoningPayload.model_json_schema(), indent=indent)


def acting_schema_dict(
    *,
    max_candidates: int | None = None,
    input_schema: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Return the dict-based JSON schema for acting responses."""

    schema = copy.deepcopy(ActingPayload.model_json_schema())
    candidates_props = schema.get("properties", {}).get("candidates")
    if max_candidates is not None and isinstance(candidates_props, dict):
        candidates_props["maxItems"] = max_candidates
    if input_schema:
        _inject_input_schema(schema, input_schema)
    return schema


def acting_schema_json(
    *,
    max_candidates: int | None = None,
    indent: int = 2,
    input_schema: Mapping[str, Any] | None = None,
) -> str:
    """Return the serialized JSON schema for acting responses."""

    return json.dumps(
        acting_schema_dict(max_candidates=max_candidates, input_schema=input_schema),
        indent=indent,
    )


def _inject_input_schema(schema: Dict[str, Any], input_schema: Mapping[str, Any]) -> None:
    defs = schema.get("$defs", {})
    candidate_def = defs.get("ActingCandidatePayload")
    if not isinstance(candidate_def, dict):
        return
    properties = candidate_def.get("properties")
    if not isinstance(properties, dict):
        return
    injected = _feature_payload_to_json_schema(input_schema)
    injected["additionalProperties"] = False
    properties["input_candidates"] = injected


def build_input_candidates_schema(input_schema: Mapping[str, Any]) -> Dict[str, Any]:
    """Expose the canonical input candidate schema builder."""

    return _feature_payload_to_json_schema(input_schema)


def _feature_payload_to_json_schema(payload: Mapping[str, Any]) -> Dict[str, Any]:
    properties: Dict[str, Any] = {}
    required: List[str] = []
    for name, entry in payload.items():
        if not isinstance(entry, Mapping):
            continue
        properties[name] = _feature_entry_schema(name, entry)
        required.append(name)
    schema: Dict[str, Any] = {
        "type": "object",
        "description": "Candidate inputs must respect the search space schema.",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return schema


def _feature_entry_schema(name: str, entry: Mapping[str, Any]) -> Dict[str, Any]:
    description = f"{entry.get('type', 'Feature')} for '{name}'"
    children = entry.get("children")
    if isinstance(children, Mapping) and children:
        child_schema = _feature_payload_to_json_schema(children)
        child_schema["description"] = description
        return child_schema
    dimension = entry.get("dimension") or entry.get("control_points")
    if dimension:
        items = _numeric_schema(entry)
        array_schema: Dict[str, Any] = {
            "type": "array",
            "items": items,
            "description": description,
        }
        try:
            length = int(dimension)
            array_schema["minItems"] = length
            array_schema["maxItems"] = length
        except (TypeError, ValueError):
            pass
        return array_schema
    return _numeric_schema(entry, description=description)


def _numeric_schema(entry: Mapping[str, Any], description: str | None = None) -> Dict[str, Any]:
    schema: Dict[str, Any] = {"type": "number"}
    if description:
        schema["description"] = description
    rng = entry.get("range")
    min_value = entry.get("min")
    max_value = entry.get("max")
    if isinstance(rng, Sequence) and len(rng) == 2:
        min_value = rng[0] if min_value is None else min_value
        max_value = rng[1] if max_value is None else max_value
    if isinstance(min_value, (int, float)):
        schema["minimum"] = float(min_value)
    if isinstance(max_value, (int, float)):
        schema["maximum"] = float(max_value)
    default = entry.get("default")
    if isinstance(default, (int, float)):
        schema["default"] = float(default)
    return schema


__all__ = [
    "ReasoningPayload",
    "ActingCandidatePayload",
    "ActingPayload",
    "reasoning_schema_json",
    "acting_schema_json",
    "acting_schema_dict",
    "build_input_candidates_schema",
]

"""Response parsing and schema validation for LLM candidates."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, conlist, create_model, model_validator


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"additionalProperties": False})

    expected_dimension: ClassVar[int | None] = None

    input: dict[str, list[float]] = Field(...)
    est_r: float
    lineage_step: int = Field(..., ge=0)
    reason: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_dimension(cls, model: "Candidate") -> "Candidate":
        # Dimension checks are performed by the generated schema; keep hook for future guards.
        return model

    @property
    def normalized_input(self) -> dict[str, list[float]]:
        raw = self.input
        data = raw.model_dump() if hasattr(raw, "model_dump") else raw
        return {name: [float(x) for x in values] for name, values in data.items()}


class CandidateResponseParser:
    """Utility wrapper around model response payloads."""

    def response_model(
        self,
        prompt_type: str,
        inputs: dict[str, dict[str, Any]] | None = None,
    ) -> type[BaseModel]:
        del prompt_type
        return self._candidate_model_for_inputs(inputs)

    @classmethod
    def _candidate_model_for_inputs(
        cls,
        inputs: dict[str, dict[str, Any]] | None,
    ) -> type[BaseModel]:
        if not inputs:
            raise ValueError("Input specifications must be provided to determine candidate model.")

        # === VALIDATE control_point: exists, is int, >= 1 ===
        validation_errors = []
        control_points = {}

        for name, spec in inputs.items():
            cp_raw = spec.get("control_point")
            if "control_point" not in spec:
                validation_errors.append(f"Missing 'control_point' in '{name}'")
                continue
            if not isinstance(cp_raw, int):
                validation_errors.append(
                    f"'control_point' in '{name}' must be int, got {type(cp_raw).__name__}"
                )
                continue
            if cp_raw < 1:
                validation_errors.append(
                    f"'control_point' in '{name}' must be >= 1, got {cp_raw}"
                )
                continue
            control_points[name] = cp_raw

        if validation_errors:
            raise ValueError(
                "Invalid control_point specifications:\n  " +
                "\n  ".join(validation_errors)
            )

        # === BUILD order-preserving key ===
        key: tuple[tuple[str, int], ...] = tuple(
            (name, control_points[name]) for name in inputs.keys()
        )

        # === RETURN cached model ===
        return cls._candidate_model_for_inputs_cached(key)

    @staticmethod
    @lru_cache(maxsize=32)
    def _candidate_model_for_inputs_cached(
        key: tuple[tuple[str, int], ...]
    ) -> type[BaseModel]:
        class _Strict(BaseModel):
            model_config = ConfigDict(extra="forbid", json_schema_extra={"additionalProperties": False})

        input_fields: dict[str, tuple[type, Field]] = {}
        for name, cp in key:
            input_fields[name] = (
                conlist(float, min_length=cp, max_length=cp),
                Field(..., title=name),
            )

        inputs_model = create_model(
            "CandidateInputs",
            __base__=_Strict,
            __module__=Candidate.__module__,
            **input_fields,
        )

        candidate_for_inputs = create_model(
            "CandidateForInputs",
            __base__=Candidate,
            __module__=Candidate.__module__,
            input=(inputs_model, Field(..., title="Input")),
        )
        setattr(candidate_for_inputs, "expected_dimension", len(key))
        return candidate_for_inputs


__all__ = ["CandidateResponseParser"]

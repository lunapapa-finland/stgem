import json
from collections.abc import Iterable
from functools import lru_cache
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, conlist, create_model, model_validator


class Strategy(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"additionalProperties": False})

    index: int | None = Field(default=None, ge=0)
    strategy: str = Field(..., min_length=1)
    title: str | None = None
    rationale: str | None = None


class Strategies(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"additionalProperties": False})

    strategies: list[Strategy] = Field(default_factory=list)



class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"additionalProperties": False})

    expected_dimension: ClassVar[int | None] = None

    input: dict[str, list[float]] = Field(...)
    est_r: float
    lineage_step: int = Field(..., ge=0)
    reason: str = Field(..., min_length=100)

    @model_validator(mode="after")
    def _validate_dimension(cls, model: "Candidate") -> "Candidate":
        # Dimension checks are performed by the generated schema; keep hook for future guards.
        return model

    @property
    def normalized_input(self) -> dict[str, list[float]]:
        raw = self.input
        data = raw.model_dump() if hasattr(raw, "model_dump") else raw
        return {name: [float(x) for x in values] for name, values in data.items()}


class OpenAIResponseParser:
    """Utility wrapper around the OpenAI Responses payload format."""

    _REFUSAL_STATUSES = {"failed", "refused", "cancelled", "canceled"}

    def response_model(
        self,
        prompt_type: str,
        inputs: dict[str, dict[str, Any]] | None = None,
    ) -> type[BaseModel]:
        if prompt_type == "training":
            return Strategies
        return self._candidate_model_for_inputs(inputs)

    @staticmethod
    @lru_cache(maxsize=32)
    def _candidate_model_for_dimension(dimension: int) -> type[Candidate]:
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("'dimension' must be a positive integer.")
        candidate_cls = create_model(  # type: ignore[misc]
            f"CandidateDim{dimension}",
            __base__=Candidate,
            __module__=Candidate.__module__,
            input=(dict[str, list[float]], Field(...)),
        )
        setattr(candidate_cls, "expected_dimension", dimension)
        return candidate_cls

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

    @staticmethod
    def _as_dict(resp: Any) -> dict[str, Any]:
        if isinstance(resp, dict):
            return resp
        if hasattr(resp, "to_dict"):
            return resp.to_dict()  # pragma: no cover - SDK dependent
        if hasattr(resp, "model_dump"):
            return resp.model_dump()
        if hasattr(resp, "model_dump_json"):
            return json.loads(resp.model_dump_json())
        raise TypeError(f"Unsupported response type: {type(resp).__name__}")

    @staticmethod
    def _first_non_empty(items: Iterable[Any]) -> Any | None:
        for item in items or []:
            if item not in (None, "", [], {}):
                return item
        return None

    def _iter_parsed(self, container: Any) -> Iterable[Any]:
        if container is None:
            return []
        if isinstance(container, dict):
            seq = []
            if "parsed" in container:
                seq.append(container.get("parsed"))
            if "content" in container:
                seq.extend(container.get("content") or [])
            if "output" in container:
                seq.extend(container.get("output") or [])
            return self._iter_parsed(seq)
        if isinstance(container, (list, tuple, set)):
            parsed_items = []
            for item in container:
                if hasattr(item, "parsed"):
                    parsed_items.append(getattr(item, "parsed"))
                elif isinstance(item, dict) and "parsed" in item:
                    parsed_items.append(item.get("parsed"))
                elif hasattr(item, "content"):
                    parsed_items.extend(self._iter_parsed(getattr(item, "content")))
                else:
                    parsed_items.append(item)
            return parsed_items
        return [container]

    def _extract_parsed_payload(self, resp: Any) -> Any:
        for attr in ("output", "parsed"):
            if hasattr(resp, attr):
                parsed = self._first_non_empty(self._iter_parsed(getattr(resp, attr)))
                if parsed is not None:
                    return parsed

        data = self._as_dict(resp)
        parsed = self._first_non_empty(self._iter_parsed(data.get("output")))
        if parsed is not None:
            return parsed
        parsed = self._first_non_empty(self._iter_parsed(data.get("parsed")))
        if parsed is not None:
            return parsed
        return None

    def _extract_text(self, resp: Any) -> str | None:
        if hasattr(resp, "output_text"):
            text = getattr(resp, "output_text")
            if isinstance(text, str) and text.strip():
                return text

        data = self._as_dict(resp)
        try:
            fragments: list[str] = []
            for item in data.get("output", []) or []:
                for content in item.get("content", []) or []:
                    text_candidate = content.get("text") or content.get("value")
                    if isinstance(text_candidate, str):
                        fragments.append(text_candidate)
            if fragments:
                return "".join(fragments)
        except Exception:
            pass

        try:
            return data["choices"][0]["message"]["content"]
        except Exception:
            return None

    def _extract_response_metadata(
        self,
        resp: Any,
        text_override: str | None = None,
    ) -> dict[str, Any]:
        text = text_override if text_override is not None else (self._extract_text(resp) or "")
        data = self._as_dict(resp)
        metadata = {
            "id": data.get("id"),
            "object": data.get("object"),
            "created": data.get("created"),
            "model": data.get("model"),
            "status": data.get("status"),
            "usage": data.get("usage"),
            "temperature": data.get("temperature"),
            "top_p": data.get("top_p"),
            "tool_choice": data.get("tool_choice"),
            "input_tokens": data.get("usage", {}).get("input_tokens") if isinstance(data.get("usage"), dict) else None,
            "output_tokens": data.get("usage", {}).get("output_tokens") if isinstance(data.get("usage"), dict) else None,
            "prompt_cache_read": data.get("usage", {}).get("prompt_cache_read") if isinstance(data.get("usage"), dict) else None,
            "prompt_cache_write": data.get("usage", {}).get("prompt_cache_write") if isinstance(data.get("usage"), dict) else None,
        }
        cleaned = {k: v for k, v in metadata.items() if v not in (None, "", [])}
        if text:
            cleaned["raw_text"] = text
        return cleaned

    def _detect_refusal(self, data: dict[str, Any]) -> str | None:
        status = str(data.get("status", "")).lower()
        if status in self._REFUSAL_STATUSES:
            return str(data.get("error") or data.get("status_details") or status)

        for output in data.get("output", []) or []:
            if not isinstance(output, dict):
                continue
            output_status = str(output.get("status", "")).lower()
            if output_status in self._REFUSAL_STATUSES:
                return str(output.get("error") or output.get("status_details") or output_status)
            for content in output.get("content", []) or []:
                if not isinstance(content, dict):
                    continue
                if content.get("type") == "refusal":
                    detail = content.get("refusal") or content.get("text") or content.get("value")
                    if isinstance(detail, dict):
                        detail = detail.get("message") or detail.get("explanation")
                    return str(detail or "The model refused the request.")
                metadata = content.get("metadata")
                if isinstance(metadata, dict):
                    refusal = metadata.get("refusal") or metadata.get("finish_reason")
                    if refusal:
                        return str(refusal)
        return None

    def _normalize_training_payload(self, payload: Any) -> dict[str, str]:
        strategies: list[Strategy] = []

        def coerce_strategy(item: Any) -> Strategy | None:
            if item is None:
                return None
            if isinstance(item, Strategy):
                return item
            if hasattr(item, "model_dump"):
                item = item.model_dump()
            if isinstance(item, dict):
                try:
                    return Strategy.model_validate(item)
                except ValidationError:
                    if "strategy" in item and isinstance(item["strategy"], str):
                        return Strategy(
                            index=item.get("index"),
                            strategy=item["strategy"],
                            title=item.get("title"),
                            rationale=item.get("rationale"),
                        )
            return None

        if isinstance(payload, Strategies):
            strategies = payload.strategies
        elif isinstance(payload, Strategy):
            strategies = [payload]
        elif isinstance(payload, (list, tuple, set)):
            strategies = [s for s in (coerce_strategy(item) for item in payload) if s]
        elif hasattr(payload, "model_dump"):
            return self._normalize_training_payload(payload.model_dump())
        elif isinstance(payload, dict):
            if "strategies" in payload:
                return self._normalize_training_payload(payload.get("strategies"))
            textual = {k: v for k, v in payload.items() if isinstance(v, str) and k.startswith("strategy")}
            if textual:
                return textual
        else:
            raise RuntimeError("Unsupported training payload returned by model.")

        strategies = [s for s in strategies if s and s.strategy and s.strategy.strip()]
        if not strategies:
            raise RuntimeError("LLM response did not include any training strategies.")

        normalized: dict[str, str] = {}
        used_keys: set[str] = set()
        for idx, strat in enumerate(strategies, start=1):
            key_idx = strat.index if strat.index and strat.index > 0 else idx
            key = f"strategy{key_idx}"
            while key in used_keys:
                key_idx += 1
                key = f"strategy{key_idx}"
            normalized[key] = strat.strategy.strip()
            used_keys.add(key)
        return normalized

    def _coerce_candidate(
        self,
        payload: Any,
        expected_dimension: int | None = None,
    ) -> Candidate | None:
        model_cls: type[Candidate] = (
            self._candidate_model_for_dimension(expected_dimension)
            if expected_dimension is not None
            else Candidate
        )

        if payload is None:
            return None
        if isinstance(payload, Candidate):
            if expected_dimension is not None:
                try:
                    actual_dimension = len(payload.normalized_input)
                except Exception:  # pragma: no cover - defensive, should not occur
                    actual_dimension = None
                if actual_dimension is not None and actual_dimension != expected_dimension:
                    raise RuntimeError(
                        f"LLM response candidate length {actual_dimension} does not match expected dimension {expected_dimension}."
                    )
            return payload
        if hasattr(payload, "model_dump"):
            payload = payload.model_dump()
        if isinstance(payload, dict):
            if "candidates" in payload:
                return self._coerce_candidate(payload.get("candidates"), expected_dimension)
            try:
                return model_cls.model_validate(payload)
            except ValidationError:
                return None
        if isinstance(payload, (list, tuple)):
            for item in payload:
                candidate = self._coerce_candidate(item, expected_dimension)
                if candidate:
                    return candidate
        return None

    def _normalize_generation_payload(
        self,
        payload: Any,
        inputs: dict[str, dict[str, Any]] | None,
    ) -> dict[str, Any] | None:
        expected_dimension = len(inputs) if inputs else None
        candidate = self._coerce_candidate(payload, expected_dimension)
        if candidate is None:
            return None
        reason = candidate.reason.strip() if isinstance(candidate.reason, str) else ""
        normalized_input = candidate.normalized_input
        if inputs:
            expected_keys = set(inputs.keys())
            received_keys = set(normalized_input.keys())
            if received_keys != expected_keys:
                return None
        return {
            "input": normalized_input,
            "est_r": float(candidate.est_r),
            "reason": reason or "Model did not provide a reason.",
            "lineage_step": int(candidate.lineage_step),
        }

    def sanity_check(
        self,
        resp: Any,
        prompt_type: str,
        inputs: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[str | None, dict[str, Any], str | None]:
        metadata: dict[str, Any] = {}
        try:
            data = self._as_dict(resp)
        except Exception as exc:
            return None, metadata, f"{type(exc).__name__}: {exc}"

        refusal_reason = self._detect_refusal(data)
        if refusal_reason:
            metadata = self._extract_response_metadata(resp)
            return None, metadata, f"OpenAI model refused the request: {refusal_reason}"

        parsed_payload = self._extract_parsed_payload(resp)
        if parsed_payload is None:
            metadata = self._extract_response_metadata(resp)
            return None, metadata, "OpenAI response did not contain a parsed payload."

        try:
            if prompt_type == "training":
                normalized = self._normalize_training_payload(parsed_payload)
            else:
                normalized = self._normalize_generation_payload(parsed_payload, inputs)
                if normalized is None:
                    metadata = self._extract_response_metadata(resp)
                    return None, metadata, "OpenAI response candidate payload was invalid."
        except RuntimeError as exc:
            metadata = self._extract_response_metadata(resp)
            return None, metadata, str(exc)

        content = json.dumps(normalized, ensure_ascii=False)
        metadata = self._extract_response_metadata(resp, text_override=content)
        return content, metadata, None

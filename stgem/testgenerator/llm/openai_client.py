import importlib
import json
import os
from functools import lru_cache
from typing import Any, ClassVar, Dict, Iterable, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model, model_validator, conlist
import random

from stgem.testgenerator.llm.base_client import LLMClientBase


class Strategy(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"additionalProperties": False})

    index: Optional[int] = Field(default=None, ge=0)
    strategy: str = Field(..., min_length=1)
    title: Optional[str] = None
    rationale: Optional[str] = None


class Strategies(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"additionalProperties": False})

    strategies: list[Strategy] = Field(default_factory=list)


class Candidate(BaseModel):
    # The request payload uses a nested dict keyed by input feature name with lists of control points.
    model_config = ConfigDict(extra="forbid", json_schema_extra={"additionalProperties": False})

    expected_dimension: ClassVar[int | None] = None

    input: dict[str, list[float]] = Field(...)
    est_r: float
    reason: str = Field(..., min_length=100)

    @model_validator(mode="after")
    def _validate_dimension(cls, model: "Candidate") -> "Candidate":
        # Dimension checks were enforced when the payload was flattened; keep for future reference.
        return model

    @property
    def normalized_input(self) -> dict[str, list[float]]:
        """Return plain dict[str, list[float]] even if `input` is a Pydantic submodel."""
        raw = self.input
        data = raw.model_dump() if hasattr(raw, "model_dump") else raw
        return {name: [float(x) for x in values] for name, values in data.items()}


class OpenAIClient(LLMClientBase):
    """OpenAI Responses API client with structured parsing and refusal handling."""

    _REFUSAL_STATUSES = {"failed", "refused", "cancelled", "canceled"}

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
    def _candidate_model_for_inputs(self) -> type[BaseModel]:
        """
        Build a strict schema that:
        - enumerates every input key (BRAKE, THROTTLE, …) from self.inputs
        - fixes list lengths to each key's `control_point` (minItems == maxItems)
        - forbids extra keys (additionalProperties: false)
        This avoids the Responses API rejecting open-ended object maps.
        """
        # If inputs aren’t known yet, fall back to the dimension model (1D default).
        if not getattr(self, "inputs", None):
            return self._candidate_model_for_dimension(1)

        # Strict base => additionalProperties: false
        class _Strict(BaseModel):
            model_config = ConfigDict(extra="forbid", json_schema_extra={"additionalProperties": False})

        # One field per expected input key with a fixed-length list of floats
        input_fields: dict[str, tuple[type, Field]] = {}
        for name, spec in self.inputs.items():
            cp = int(spec.get("control_point", 1))
            input_fields[name] = (
                conlist(float, min_length=cp),
                Field(..., title=name),
            )

        InputsModel = create_model(
            "CandidateInputs",
            __base__=_Strict,
            __module__=Candidate.__module__,
            **input_fields,
        )

        # Outer Candidate type that reuses your existing Candidate behavior
        CandidateForInputs = create_model(
            "CandidateForInputs",
            __base__=Candidate,
            __module__=Candidate.__module__,
            input=(InputsModel, Field(..., title="Input")),
        )

        # Optional: carry a hint for tests/tools
        setattr(CandidateForInputs, "expected_dimension", len(self.inputs))
        return CandidateForInputs

    def _ensure_client(self):
        if getattr(self, "_client", None) is not None:
            return self._client

        try:
            openai_mod = importlib.import_module("openai")
            OpenAI = getattr(openai_mod, "OpenAI", None)
            if OpenAI is None:
                raise RuntimeError("Detected old openai SDK. Please install openai>=1.0.0")
        except Exception as exc:  # pragma: no cover - guard rails for missing dependency
            raise RuntimeError(
                "OpenAI SDK not available. Install with 'pip install openai>=1.0.0'."
            ) from exc

        api_key = self.parameters.get("api_key") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY not set. Provide via environment variable or client parameters."
            )

        base_url = self.parameters.get("base_url") or getattr(self, "base_url", None)
        OpenAI = getattr(openai_mod, "OpenAI")
        if base_url:
            self._client = OpenAI(api_key=api_key, base_url=base_url)
        else:
            self._client = OpenAI(api_key=api_key)
        return self._client

    @staticmethod
    def _as_dict(resp: Any) -> Dict[str, Any]:
        if isinstance(resp, dict):
            return resp
        if hasattr(resp, "to_dict"):
            return resp.to_dict()
        if hasattr(resp, "model_dump"):
            return resp.model_dump()
        if hasattr(resp, "model_dump_json"):
            return json.loads(resp.model_dump_json())
        raise TypeError(f"Unsupported response type: {type(resp).__name__}")

    def _extract_text(self, resp: Any) -> Optional[str]:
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

    def _extract_response_data(self, resp: Any, text_override: Optional[str] = None) -> Dict[str, Any]:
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
        cleaned_metadata = {k: v for k, v in metadata.items() if v not in (None, "", [])}
        return {"text": text, "metadata": cleaned_metadata}

    @staticmethod
    def _first_non_empty(items: Iterable[Any]) -> Optional[Any]:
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

        raise RuntimeError("OpenAI response did not include parsed content.")

    def _normalize_training_payload(self, payload: Any) -> Dict[str, str]:
        strategies: list[Strategy] = []

        def coerce_strategy(item: Any) -> Optional[Strategy]:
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
            textual = {
                k: v for k, v in payload.items() if isinstance(v, str) and k.startswith("strategy")
            }
            if textual:
                return textual
        else:
            raise RuntimeError("Unsupported training payload returned by model.")

        strategies = [s for s in strategies if s and s.strategy and s.strategy.strip()]
        if not strategies:
            raise RuntimeError("LLM response did not include any training strategies.")

        normalized: Dict[str, str] = {}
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

    def _coerce_candidate(self, payload: Any, expected_dimension: Optional[int] = None) -> Optional[Candidate]:
        model_cls: type[Candidate] = (
            self._candidate_model_for_dimension(expected_dimension)
            if expected_dimension is not None
            else Candidate
        )

        if payload is None:
            return None
        if isinstance(payload, Candidate):
            if expected_dimension is not None and len(payload.input) != expected_dimension:
                raise RuntimeError(
                    f"LLM response candidate length {len(payload.input)} does not match expected dimension {expected_dimension}."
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

    def _normalize_generation_payload(self, payload: Any, expected_dimension: Optional[int] = None) -> Dict[str, Any]:
        candidate = self._coerce_candidate(payload, expected_dimension)
        if candidate is None:
            raise RuntimeError("LLM response did not include a candidate test case.")
        reason = candidate.reason.strip() if isinstance(candidate.reason, str) else ""
        normalized_input = candidate.normalized_input
        if self.inputs:
            expected_keys = set(self.inputs.keys())
            received_keys = set(normalized_input.keys())
            if received_keys != expected_keys:
                raise RuntimeError(
                    "LLM response candidate keys do not match expected input features."
                )
        return {
            "input": normalized_input,
            "est_r": float(candidate.est_r),
            "reason": reason or "Model did not provide a reason.",
        }

    def _detect_refusal(self, data: Dict[str, Any]) -> Optional[str]:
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

    def send_request(self, prompt: str, context: Dict[str, Any] | None = None) -> str:
        client = self._ensure_client()
        if context is None:
            raise ValueError("Context must be provided.")
        
        if context.get("fallback_prompt") is not None:
            prompt += context["fallback_prompt"]

        prompt_type = "training" if context.get("is_training") else "generation"
        prompt_instructions = context.get("prompt_instructions", "")

        model_name = getattr(self, "model", None)
        if not model_name:
            raise ValueError("Model name must be specified in client parameters.")

        kwargs: Dict[str, Any] = {
            "instructions": prompt_instructions,
            "model": model_name,
            "input": prompt,
            "prompt_cache_key": getattr(self, "run_id", None),
        }

        max_output_tokens = getattr(self, "max_output_tokens", None)
        if max_output_tokens is not None:
            kwargs["max_output_tokens"] = max_output_tokens

        temperature = getattr(self, "llm_temperature", None)
        reasoning_models = ("gpt-5", "o1", "o3")
        if any(model_name.startswith(prefix) for prefix in reasoning_models):
            reasoning_config = None
            if prompt_type == "training":
                reasoning_config = getattr(self, "training_reasoning", None)
            else:
                reasoning_config = getattr(self, "generating_reasoning", None)
            if reasoning_config is None:
                reasoning_config = getattr(self, "reasoning", None)
            if reasoning_config is not None:
                kwargs["reasoning"] = reasoning_config
        elif temperature is not None:
            try:
                kwargs["temperature"] = float(temperature)
            except (TypeError, ValueError):
                pass

        response_format: type[BaseModel]
        expected_dimension: Optional[int] = None
        if prompt_type == "training":
            response_format = Strategies
        else:
            response_format = self._candidate_model_for_inputs()
            expected_dimension = None
        try:
            resp = client.responses.parse(text_format=response_format, **kwargs)
            data = self._as_dict(resp)
            refusal_reason = self._detect_refusal(data)
            if refusal_reason:
                raise RuntimeError(f"OpenAI model refused the request: {refusal_reason}")

            parsed_payload = self._extract_parsed_payload(resp)
            if prompt_type == "training":
                normalized = self._normalize_training_payload(parsed_payload)
            else:
                normalized = self._normalize_generation_payload(parsed_payload, expected_dimension)

            content = json.dumps(normalized, ensure_ascii=False)
            response_data = self._extract_response_data(resp, text_override=content)
            context.update(response_data["metadata"])
        except RuntimeError as exc:
            context["error"] = str(exc)
            self._log_interaction(prompt_type, prompt, context["error"], context)
            raise
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            context["error"] = message
            self._log_interaction(prompt_type, prompt, context["error"], context)
            raise RuntimeError(f"OpenAI API request failed: {message}")

        self._log_interaction(prompt_type, prompt, content, context)
        return content
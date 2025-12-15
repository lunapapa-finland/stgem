"""OpenAI Responses client backed by the typed parse API."""

from __future__ import annotations

import copy
import importlib
import json
import logging
import os
from functools import lru_cache
from typing import Any, Dict, Mapping

from pydantic import BaseModel

from stgem.testgenerator.llm.react_prompt_schemas import ActingPayload, ReasoningPayload, build_input_candidates_schema
LOGGER = logging.getLogger(__name__)


def _console(msg: str) -> None:
    try:
        print(f"[OpenAIReAct] {msg}")
    except Exception:  # pragma: no cover - printing shouldn't fail
        LOGGER.warning(msg)

from .base import ClientResult, ClientUsage, register_client


class ReasonResponse(BaseModel):
    Reasoning: ReasoningPayload


class ActOnlyResponse(BaseModel):
    Acting: ActingPayload


class OpenAIReActClient:
    """Thin wrapper around ``client.responses.parse`` for ReAct prompts."""

    name = "openai"

    def __init__(self, parameters: Mapping[str, Any] | None = None) -> None:
        self.parameters = dict(parameters or {})
        client_cfg = dict(self.parameters.get("client") or {})
        self.model = self.parameters.get("model") or "gpt-4.1-mini"
        self.temperature = self.parameters.get("temperature")
        self.top_p = self.parameters.get("top_p")
        self.max_output_tokens = self.parameters.get("max_output_tokens")
        self.request_timeout = client_cfg.get("request_timeout") or self.parameters.get("request_timeout")
        self.api_key_env = client_cfg.get("api_key_env", "OPENAI_API_KEY")
        self.api_base = client_cfg.get("api_base")
        self._client = None

    def attach_driver(self, driver: Any) -> None:  # noqa: ARG002 - interface compatibility
        return

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def reason(self, context: Mapping[str, Any]) -> ClientResult:
        response = self._invoke(context, ReasonResponse)
        payload = {"Reasoning": response.Reasoning.model_dump()}
        metadata = {"model": self.model, "provider": self.name}
        usage = self._extract_usage()
        return ClientResult(payload=payload, metadata=metadata, usage=usage)

    def act(self, context: Mapping[str, Any]) -> ClientResult:
        response = self._invoke(context, ActOnlyResponse)
        payload = response.Acting.model_dump()
        metadata = {"model": self.model, "provider": self.name}
        usage = self._extract_usage()
        return ClientResult(payload=payload, metadata=metadata, usage=usage)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _invoke(self, context: Mapping[str, Any], response_model: type[BaseModel]) -> BaseModel:
        stage = context.get("stage") or "reason"
        LOGGER.warning("OpenAI ReAct client entering _invoke (stage=%s)", stage)
        _console(f"entering _invoke stage={stage}")
        client = self._ensure_client()
        prompt = self._prompt_text(context)
        instructions = str(context.get("prompt_instructions") or "")
        response_cls = self._resolve_response_model(stage, context, response_model)
        LOGGER.warning(
            "OpenAI ReAct client preparing request (model=%s, stage=%s, prompt_len=%d, instr_len=%d)",
            self.model,
            stage,
            len(prompt),
            len(instructions),
        )
        _console(f"preparing request model={self.model} stage={stage} prompt_len={len(prompt)} instr_len={len(instructions)}")
        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": prompt,
            "instructions": instructions,
            "text_format": response_cls,
        }
        reasoning_payload = self._reasoning_payload(context)
        if reasoning_payload is not None:
            kwargs["reasoning"] = reasoning_payload
        if self.request_timeout:
            kwargs["timeout"] = float(self.request_timeout)
        if self.max_output_tokens:
            kwargs["max_output_tokens"] = int(self.max_output_tokens)
        if self._allows_sampling_parameters():
            if self.temperature is not None:
                kwargs["temperature"] = float(self.temperature)
            if self.top_p is not None:
                kwargs["top_p"] = float(self.top_p)
        LOGGER.warning(
            "OpenAI ReAct client sending request (model=%s, timeout=%s, max_output_tokens=%s)",
            self.model,
            kwargs.get("timeout"),
            kwargs.get("max_output_tokens"),
        )
        _console(
            "sending request model=%s timeout=%s max_output_tokens=%s"
            % (self.model, kwargs.get("timeout"), kwargs.get("max_output_tokens"))
        )
        try:
            resp = client.responses.parse(**kwargs)
        except Exception as exc:  # pragma: no cover - provider failure
            LOGGER.error("OpenAI ReAct client call failed: %s", exc)
            _console(f"request raised exception: {exc}")
            raise
        LOGGER.warning("OpenAI ReAct client received response (model=%s)", self.model)
        _console("received response from OpenAI")
        parsed = self._extract_parsed_payload(resp)
        if parsed is None:
            raise RuntimeError("OpenAI response did not include a parsed payload.")
        self._last_usage = self._usage_from_response(resp)
        return parsed

    def _reasoning_payload(self, context: Mapping[str, Any]) -> Dict[str, Any] | None:
        if not self._supports_reasoning_param():
            return None
        payload: Dict[str, Any] = {}
        param_cfg = self.parameters.get("generating_reasoning")
        if isinstance(param_cfg, Mapping):
            payload.update({key: value for key, value in param_cfg.items() if value not in (None, "")})
        ctx_cfg = context.get("reasoning") or context.get("reasoning_parameters")
        if isinstance(ctx_cfg, Mapping):
            payload.update({key: value for key, value in ctx_cfg.items() if value not in (None, "")})
        if not payload:
            return None
        return payload

    def _supports_reasoning_param(self) -> bool:
        normalized = str(self.model or "").lower()
        return normalized.startswith("gpt-5") or normalized.startswith("o1") or normalized.startswith("o3")

    def _allows_sampling_parameters(self) -> bool:
        normalized = str(self.model or "").lower()
        if normalized.startswith("gpt-5"):
            return False
        if normalized.startswith("o1") or normalized.startswith("o3"):
            return False
        return True

    def _prompt_text(self, context: Mapping[str, Any]) -> str:
        prompt = context.get("prompt_text") or ""
        fallback = context.get("fallback_prompt")
        if isinstance(fallback, str) and fallback.strip():
            prompt = f"{prompt}\n{fallback.strip()}"
        prompt_text = str(prompt).strip()
        if not prompt_text:
            raise RuntimeError("Prompt text missing from context; cannot invoke OpenAI client.")
        return prompt_text

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        LOGGER.warning("OpenAI ReAct client initializing provider (api_base=%s, key_env=%s)", self.api_base, self.api_key_env)
        _console("initializing OpenAI provider")
        try:
            openai_mod = importlib.import_module("openai")
            openai_cls = getattr(openai_mod, "OpenAI")
        except Exception as exc:  # pragma: no cover - import guard
            raise RuntimeError("openai package is required to use the OpenAI ReAct client.") from exc
        api_key = os.getenv(self.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Environment variable '{self.api_key_env}' must be set for the OpenAI client."
            )
        client_kwargs = {"api_key": api_key}
        if self.api_base:
            client_kwargs["base_url"] = self.api_base
        LOGGER.warning("OpenAI ReAct client creating OpenAI() instance")
        _console("creating OpenAI() client")
        self._client = openai_cls(**client_kwargs)
        return self._client

    def _extract_parsed_payload(self, resp: Any) -> BaseModel | None:
        if hasattr(resp, "output"):
            for item in getattr(resp, "output") or []:
                parsed = getattr(item, "parsed", None)
                if parsed is not None:
                    return parsed
                content = getattr(item, "content", None)
                if content:
                    for block in content:
                        parsed = getattr(block, "parsed", None)
                        if parsed is not None:
                            return parsed
        return getattr(resp, "parsed", None)

    def _resolve_response_model(
        self,
        stage: str,
        context: Mapping[str, Any],
        base_model: type[BaseModel],
    ) -> type[BaseModel]:
        if stage != "act":
            return base_model
        input_schema = context.get("input_schema")
        if not isinstance(input_schema, Mapping) or not input_schema:
            return base_model
        try:
            return self._dynamic_act_response_model(input_schema)
        except Exception:  # pragma: no cover - schema guard
            LOGGER.warning("Failed to build dynamic acting schema; falling back to static model.", exc_info=True)
            return base_model

    def _dynamic_act_response_model(self, input_schema: Mapping[str, Any]) -> type[BaseModel]:
        candidate_schema = build_input_candidates_schema(input_schema)
        response_schema = self._compose_act_response_schema(candidate_schema)
        try:
            schema_blob = json.dumps(response_schema, sort_keys=True)
        except TypeError as exc:  # pragma: no cover - schema serialization guard
            LOGGER.warning("Failed to serialize dynamic schema; using static model.", exc_info=True)
            raise RuntimeError("dynamic schema serialization failed") from exc
        return self._act_schema_model_cache(schema_blob)

    @staticmethod
    def _compose_act_response_schema(candidate_schema: Mapping[str, Any]) -> Dict[str, Any]:
        schema = copy.deepcopy(ActOnlyResponse.model_json_schema())
        defs = schema.setdefault("$defs", {})
        candidate_def = defs.get("ActingCandidatePayload")
        if isinstance(candidate_def, dict):
            properties = candidate_def.setdefault("properties", {})
            properties["input_candidates"] = copy.deepcopy(candidate_schema)
        return schema

    @staticmethod
    @lru_cache(maxsize=16)
    def _act_schema_model_cache(schema_blob: str) -> type[BaseModel]:
        schema_dict = json.loads(schema_blob)

        class DynamicActOnlyResponse(ActOnlyResponse):
            """Per-request response model embedding the concrete input schema."""

            pass

        def _schema(_: type[BaseModel], *args: Any, **kwargs: Any) -> Dict[str, Any]:
            return copy.deepcopy(schema_dict)

        DynamicActOnlyResponse.model_json_schema = classmethod(_schema)  # type: ignore[assignment]
        DynamicActOnlyResponse.__name__ = f"ActOnlyResponse_{abs(hash(schema_blob))}"
        DynamicActOnlyResponse.__qualname__ = DynamicActOnlyResponse.__name__
        DynamicActOnlyResponse.__module__ = ActOnlyResponse.__module__
        return DynamicActOnlyResponse

    def _usage_from_response(self, resp: Any) -> ClientUsage:
        usage = getattr(resp, "usage", None)
        if usage is None and hasattr(resp, "model_dump"):
            payload = resp.model_dump()
            usage = payload.get("usage")
        def _value(source: Any, key: str) -> int:
            if isinstance(source, Mapping):
                return int(source.get(key) or 0)
            return int(getattr(source, key, 0) or 0)
        input_tokens = _value(usage, "input_tokens") if usage is not None else 0
        output_tokens = _value(usage, "output_tokens") if usage is not None else 0
        cache_read = _value(usage, "prompt_cache_read") if usage is not None else 0
        cache_write = _value(usage, "prompt_cache_write") if usage is not None else 0
        return ClientUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read=cache_read,
            cache_write=cache_write,
            calls=1,
        )

    def _extract_usage(self) -> ClientUsage:
        return getattr(self, "_last_usage", ClientUsage(calls=1))


register_client("openai", OpenAIReActClient)

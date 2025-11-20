from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from stgem.testgenerator.llm.base_client import LLMClientBase
from stgem.testgenerator.llm.openai_response_parser import OpenAIResponseParser


class OpenAIClient(LLMClientBase):
    """Thin wrapper around the OpenAI Responses API."""

    def __init__(self, parameters: dict | None = None):
        super().__init__(parameters=parameters)
        self._parser = OpenAIResponseParser()
        self._client: Any | None = None

    def _ensure_client(self):
        if self._client is not None:
            return self._client

        try:
            openai_mod = importlib.import_module("openai")
            openai_cls = getattr(openai_mod, "OpenAI")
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
        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        self._client = openai_cls(**client_kwargs)
        return self._client

    def _response_model(self) -> type[BaseModel]:
        return self._parser.response_model("generation", getattr(self, "inputs", None))

    def _update_kwargs_with_reasoning(self, kwargs: dict[str, Any]) -> None:
        temperature = getattr(self, "llm_temperature", None)
        model_name = kwargs.get("model", "")
        reasoning_models = ("gpt-5", "o1", "o3")
        if any(model_name.startswith(prefix) for prefix in reasoning_models):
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

    def _schema_output_path(self) -> Path | None:
        log_path = self.parameters.get("log_jsonl_path")
        if not log_path:
            return None
        try:
            return Path(log_path).parent / "schema_to_llm.json"
        except TypeError:
            return None

    def send_request(self, prompt: str, context: dict[str, Any] | None = None) -> str | None:
        client = self._ensure_client()
        if context is None:
            raise ValueError("Context must be provided.")

        if context.get("fallback_prompt") is not None:
            prompt += context["fallback_prompt"]

        prompt_type = "generation"
        prompt_instructions = context.get("prompt_instructions", "")

        model_name = getattr(self, "model", None)
        if not model_name:
            raise ValueError("Model name must be specified in client parameters.")

        kwargs: dict[str, Any] = {
            "instructions": prompt_instructions,
            "model": model_name,
            "input": prompt,
            "prompt_cache_key": getattr(self, "run_id", None),
        }

        max_output_tokens = getattr(self, "max_output_tokens", None)
        if max_output_tokens is not None:
            kwargs["max_output_tokens"] = max_output_tokens

        self._update_kwargs_with_reasoning(kwargs)
        response_format: type[BaseModel] = self._response_model()
        schema_path = self._schema_output_path()
        if schema_path is not None:
            try:
                schema_path.parent.mkdir(parents=True, exist_ok=True)
                schema_path.write_text(
                    json.dumps(response_format.model_json_schema(), indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass
        try:
            resp = client.responses.parse(text_format=response_format, **kwargs)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            context["error"] = message
            self._log_interaction(prompt_type, prompt, message, context)
            return None

        content, metadata, error = self._parser.sanity_check(
            resp,
            prompt_type,
            inputs=getattr(self, "inputs", None),
        )
        if error:
            if metadata:
                context.update(metadata)
            context["error"] = error
            self._log_interaction(prompt_type, prompt, error, context)
            return None

        if metadata:
            context.update(metadata)

        self._log_interaction(prompt_type, prompt, content, context)
        return content

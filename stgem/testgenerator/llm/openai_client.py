import importlib
import os
from typing import Any, Dict, Optional

from pydantic import BaseModel

from stgem.testgenerator.llm.base_client import LLMClientBase
from stgem.testgenerator.llm.openai_response_parser import OpenAIResponseParser

import json


class OpenAIClient(LLMClientBase):
    """Thin wrapper around the OpenAI Responses API."""

    def __init__(self, parameters: dict | None = None):
        super().__init__(parameters=parameters)
        self._parser = OpenAIResponseParser()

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

    def _response_model(self, prompt_type: str) -> type[BaseModel]:
        return self._parser.response_model(prompt_type, getattr(self, "inputs", None))

    def _update_kwargs_with_reasoning(self, kwargs: Dict[str, Any], prompt_type: str) -> None:
        temperature = getattr(self, "llm_temperature", None)
        model_name = kwargs.get("model", "")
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

    def send_request(self, prompt: str, context: Dict[str, Any] | None = None) -> Optional[str]:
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

        self._update_kwargs_with_reasoning(kwargs, prompt_type)
        response_format: type[BaseModel] = self._response_model(prompt_type)
        pydantic_schema = os.path.join(os.path.dirname(self.parameters.get('log_jsonl_path')), 'schema_to_llm.json')
        schema_str = json.dumps(response_format.model_json_schema(), indent=2)
        with open(pydantic_schema, 'w') as f:
            f.write(schema_str)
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

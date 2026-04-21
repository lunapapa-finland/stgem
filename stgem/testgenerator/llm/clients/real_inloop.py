"""Thin wrapper over OpenAI-compatible chat completions for in-loop usage."""

from __future__ import annotations

import json
from typing import Any

from stgem.testgenerator.llm.base_client import LLMClientBase
from stgem.testgenerator.llm.clients.provider_adapters import (
    OpenAIProviderAdapter,
    OllamaProviderAdapter,
    ProviderAdapter,
)


class LLMClientInLoopReal(LLMClientBase):
    """Call an OpenAI-compatible endpoint and return parsed candidates list."""

    default_parameters = {
        "model_type": "openai",
        "provider": "openai",
        "model": "gpt-4o-mini",
        "temperature": 0.3,
        "max_tokens": 512,
        "api_key": None,
        "base_url": None,
    }

    def _get_client(self):  # pragma: no cover - network dependency
        try:
            import openai  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("openai package is required for LLMClientInLoopReal") from exc

        api_key = self.parameters.get("api_key")
        base_url = self.parameters.get("base_url")
        if base_url:
            client = openai.OpenAI(api_key=api_key, base_url=base_url)
        else:
            client = openai.OpenAI(api_key=api_key)
        return client

    def _is_ollama_like(self) -> bool:
        model_type = str(self.parameters.get("model_type", "")).lower()
        if model_type in {"ollama", "ollama_env", "deepseek_ollama", "deepseek-r1-ollama"}:
            return True
        base_url = str(self.parameters.get("base_url") or "").lower()
        return "localhost:11434" in base_url or "127.0.0.1:11434" in base_url

    def _make_provider_adapter(self) -> ProviderAdapter:
        provider = str(self.parameters.get("provider") or "").strip().lower()
        if provider == "ollama":
            return OllamaProviderAdapter()
        if provider == "openai":
            return OpenAIProviderAdapter()
        if self._is_ollama_like():
            return OllamaProviderAdapter()
        return OpenAIProviderAdapter()

    def send_request(self, prompt: str, context: dict[str, Any] | None = None) -> str:  # pragma: no cover - network dependency
        context = context or {}
        prompt_type = "generation"

        adapter = self._make_provider_adapter()
        request = adapter.build_primary_request(prompt, self.parameters, context=context)
        response_endpoint = request.endpoint
        executed_request = request

        def _client_for(endpoint: str):
            if endpoint.startswith("ollama.native"):
                return None
            return self._get_client()

        provider_result = None
        first_error: Exception | None = None
        try:
            response = adapter.execute_request(_client_for(request.endpoint), request)
            provider_result = adapter.parse_response(response_endpoint, response, self.parameters)
        except Exception as exc:
            first_error = exc
            for fallback in adapter.build_fallback_requests(request, exc):
                try:
                    response_endpoint = fallback.endpoint
                    executed_request = fallback
                    response = adapter.execute_request(_client_for(fallback.endpoint), fallback)
                    provider_result = adapter.parse_response(response_endpoint, response, self.parameters)
                    break
                except Exception:
                    continue
            if provider_result is None:
                raise first_error

        if provider_result is None:
            if first_error is not None:
                raise first_error
            raise RuntimeError("LLM provider returned no response result")

        response_text = provider_result.text
        usage_dict: dict[str, Any] = dict(provider_result.usage or {})
        response_model = provider_result.response_model
        response_effort = provider_result.response_effort
        extra_context = provider_result.extra_context or {}

        try:
            candidates = json.loads(self._sanitize_model_json(response_text))
        except Exception:
            # Leave raw text if parsing fails; caller will validate.
            candidates = response_text

        if usage_dict:
            context["usage"] = usage_dict
            cached = usage_dict.get("input_tokens_details", {}).get("cached_tokens")
            if cached is not None:
                context["cached_tokens"] = cached
        context["request_endpoint"] = response_endpoint
        context["provider"] = adapter.name
        sent_cache_key = executed_request.kwargs.get("prompt_cache_key") if executed_request else None
        if sent_cache_key is not None:
            context["prompt_cache_key"] = sent_cache_key
        if response_model:
            context["response_model"] = response_model
        if response_effort:
            context["response_effort"] = response_effort
        if extra_context:
            context["provider_debug"] = extra_context

        self._log_interaction(prompt_type, prompt, candidates, context)
        if isinstance(candidates, str):
            return candidates
        return json.dumps(candidates, ensure_ascii=False)


__all__ = ["LLMClientInLoopReal"]

"""Thin wrapper over OpenAI-compatible chat completions for in-loop usage."""

from __future__ import annotations

import json
from typing import Any

from stgem.testgenerator.llm.base_client import LLMClientBase


class LLMClientInLoopReal(LLMClientBase):
    """Call an OpenAI-compatible endpoint and return parsed candidates list."""

    default_parameters = {
        "model_type": "openai",
        "model": "gpt-4o-mini",
        "temperature": 0.3,
        "max_tokens": 512,
        "api_key": None,
        "base_url": None,
    }

    def _get_client(self):  # pragma: no cover - network dependency
        try:
            import openai
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("openai package is required for LLMClientInLoopReal") from exc

        api_key = self.parameters.get("api_key")
        base_url = self.parameters.get("base_url")
        if base_url:
            client = openai.OpenAI(api_key=api_key, base_url=base_url)
        else:
            client = openai.OpenAI(api_key=api_key)
        return client

    def _usage_to_dict(self, usage: Any) -> dict[str, Any]:
        """Best-effort conversion of an OpenAI usage object to a plain dict."""
        if usage is None:
            return {}
        if isinstance(usage, dict):
            return usage
        for attr in ("model_dump", "to_dict", "dict"):
            fn = getattr(usage, attr, None)
            if callable(fn):
                try:
                    data = fn()
                    if isinstance(data, dict):
                        return data
                except Exception:
                    pass
        try:
            return json.loads(json.dumps(usage, default=str))
        except Exception:
            return {}

    def _response_to_text(self, resp: Any) -> str:
        """Extract text content from a Responses API object, falling back to JSON."""
        if resp is None:
            return ""
        for attr in ("output_text", "text"):
            val = getattr(resp, attr, None)
            if isinstance(val, str) and val.strip():
                return val
        try:
            output = getattr(resp, "output", None)
            if output:
                first = output[0]
                content = getattr(first, "content", None) or first.get("content")
                if content:
                    first_chunk = content[0]
                    text_val = getattr(first_chunk, "text", None) or (
                        first_chunk.get("text") if isinstance(first_chunk, dict) else None
                    )
                    if isinstance(text_val, str) and text_val.strip():
                        return text_val
                    if isinstance(text_val, list) and text_val:
                        inner = text_val[0]
                        if isinstance(inner, str) and inner.strip():
                            return inner
                        if isinstance(inner, dict) and isinstance(inner.get("text"), str):
                            if inner["text"].strip():
                                return inner["text"]
        except Exception:
            pass
        try:
            return json.dumps(resp.model_dump(), ensure_ascii=False)
        except Exception:
            try:
                return json.dumps(resp, default=str)
            except Exception:
                return ""

    def send_request(self, prompt: str, context: dict[str, Any] | None = None) -> str:  # pragma: no cover - network dependency
        context = context or {}
        prompt_type = "generation"
        client = self._get_client()

        # Align with the non-inloop OpenAI client: provide a stable prompt_cache_key so the
        # Responses API can reuse cached computation for identical prompts when supported.
        # For chat.completions, the key is ignored by older backends but harmless.
        cache_key = self.parameters.get("run_id") or self.parameters.get("prompt_cache_key")

        model_name = self.parameters.get("model")
        is_reasoning_model = isinstance(model_name, str) and model_name.startswith(("gpt-5", "o1", "o3"))
        max_tokens = self.parameters.get("max_tokens")
        request_timeout = self.parameters.get("request_timeout") or self.parameters.get("timeout")

        response_endpoint = "responses" if is_reasoning_model else "chat.completions"
        usage_dict: dict[str, Any] = {}

        response_effort = None
        try:
            if is_reasoning_model:
                # Use Responses API to surface cached tokens and reasoning usage details.
                response_kwargs = {
                    "model": model_name,
                    "input": prompt,
                }
                response_model = None

                if cache_key is not None:
                    response_kwargs["prompt_cache_key"] = str(cache_key)
                if isinstance(max_tokens, (int, float)):
                    response_kwargs["max_output_tokens"] = int(max_tokens)
                    effort = self.parameters.get("effort")
                    if effort:
                        response_kwargs["reasoning"] = {"effort": str(effort)}
                        response_effort = str(effort)
                if request_timeout:
                    response_kwargs["timeout"] = float(request_timeout)
                resp = client.responses.create(**response_kwargs)
                response_text = self._response_to_text(resp)
                usage_dict = self._usage_to_dict(getattr(resp, "usage", None))
                response_model = getattr(resp, "model", None)
            else:
                completion_kwargs = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": "You are a test generator emitting JSON only."},
                        {"role": "user", "content": prompt},
                    ],
                }
                temperature = self.parameters.get("temperature")
                if temperature is not None:
                    completion_kwargs["temperature"] = temperature
                if isinstance(max_tokens, (int, float)):
                    completion_kwargs["max_tokens"] = int(max_tokens)
                if cache_key is not None:
                    completion_kwargs["prompt_cache_key"] = str(cache_key)
                if request_timeout:
                    completion_kwargs["timeout"] = float(request_timeout)
                completion = client.chat.completions.create(**completion_kwargs)
                response_text = completion.choices[0].message.content or "[]"
                usage_dict = self._usage_to_dict(getattr(completion, "usage", None))
                response_model = getattr(completion, "model", None)
        except Exception as exc:
            if is_reasoning_model:
                # Retry without cache/effort if responses endpoint rejects them.
                try:
                    response_kwargs.pop("prompt_cache_key", None)
                    response_kwargs.pop("timeout", None)
                    resp = client.responses.create(**response_kwargs)
                    response_text = self._response_to_text(resp)
                    usage_dict = self._usage_to_dict(getattr(resp, "usage", None))
                    response_model = getattr(resp, "model", None)
                except Exception:
                    raise exc
            else:
                # Backends may reject cache key or temperature; retry without them.
                completion_kwargs.pop("prompt_cache_key", None)
                completion_kwargs.pop("temperature", None)
                completion_kwargs.pop("timeout", None)
                try:
                    completion = client.chat.completions.create(**completion_kwargs)
                    response_text = completion.choices[0].message.content or "[]"
                    usage_dict = self._usage_to_dict(getattr(completion, "usage", None))
                    response_model = getattr(completion, "model", None)
                except Exception:
                    raise exc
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
        context["prompt_cache_key"] = cache_key
        if response_model:
            context["response_model"] = response_model
        if response_effort:
            context["response_effort"] = response_effort

        self._log_interaction(prompt_type, prompt, candidates, context)
        if isinstance(candidates, str):
            return candidates
        return json.dumps(candidates, ensure_ascii=False)


__all__ = ["LLMClientInLoopReal"]

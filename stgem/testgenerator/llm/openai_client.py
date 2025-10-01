import json
import os
import importlib
from typing import Dict, Any

from stgem.testgenerator.llm.base_client import LLMClientBase


class OpenAIClient(LLMClientBase):
    """OpenAI-backed client using the official Python SDK (>= 1.0).

    Requirements:
      - pip install openai>=1.0.0
      - Set env OPENAI_API_KEY (or pass 'api_key' in parameters)

    Parameters read (with defaults):
      - model_type: "openai"
      - model: "gpt-4o-mini"
      - api_key: optional if env OPENAI_API_KEY is set
      - base_url: optional custom endpoint
    - llm_temperature or temperature: default 0.7
    - max_output_tokens (preferred) or max_completion_tokens/max_tokens (mapped) : default 512
    - use_response_format_json: default True (for JSON-only modes)
    """

    def _ensure_client(self):
        if getattr(self, "_client", None) is not None:
            return self._client
        try:
            openai_mod = importlib.import_module("openai")
            OpenAI = getattr(openai_mod, "OpenAI", None)
            if OpenAI is None:
                raise RuntimeError("Detected old openai SDK. Please install openai>=1.0.0")
        except Exception as e:
            raise RuntimeError("OpenAI SDK not available. Install with 'pip install openai>=1.0.0'.") from e

        api_key = self.parameters.get("api_key") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set. Provide via env or client parameters.")

        base_url = self.parameters.get("base_url")
        if base_url:
            self._client = OpenAI(api_key=api_key, base_url=base_url)
        else:
            self._client = OpenAI(api_key=api_key)
        return self._client

    def _classify_prompt_type(self, context: Dict[str, Any] | None) -> str:
        ctx = context or {}
        if bool(self.parameters.get("context_only_classification", True)):
            if ctx.get("prompt_type"):
                return str(ctx.get("prompt_type")).lower()
            if ctx.get("is_training") is True:
                role = str(ctx.get("role") or "").lower()
                return "policy_update" if "policy_updater" in role else "strategy_update"
            return "generation"
        # fallback legacy mode
        return "generation"

    def send_request(self, prompt: str, context: Dict[str, Any] | None = None) -> str:
        client = self._ensure_client()
        prompt_type = self._classify_prompt_type(context)

        # ---- config ----
        model = self.parameters.get("model", "gpt-4o-mini")
        # Responses API token cap (prefer max_output_tokens)
        if self.parameters.get("max_output_tokens") is not None:
            max_output_tokens = int(self.parameters.get("max_output_tokens"))
        elif self.parameters.get("max_completion_tokens") is not None:
            max_output_tokens = int(self.parameters.get("max_completion_tokens"))
        elif self.parameters.get("max_tokens") is not None:
            max_output_tokens = int(self.parameters.get("max_tokens"))
        else:
            max_output_tokens = 512

        use_resp_fmt = bool(self.parameters.get("use_response_format_json", True))
        system_msg = self.parameters.get("system_message")

        # ---- model capability detection ----
        # Treat gpt-5 and other reasoning families as "no temperature/top_p/...".
        # Adjust prefixes as OpenAI adds variants (e.g., gpt-5.1, gpt-5-reasoning, o3, o1, etc.)
        REASONING_PREFIXES = ("gpt-5", "o1", "o3")
        is_reasoning = any(model.startswith(p) for p in REASONING_PREFIXES)

        # ---- build kwargs for Responses API ----
        kwargs: Dict[str, Any] = {
            "model": model,
            "input": prompt,                 # you can also use `messages=[...]`
            "max_output_tokens": max_output_tokens,
        }
        if system_msg:
            kwargs["instructions"] = system_msg
        # if prompt_type in ("generation", "policy_update") and use_resp_fmt:
        #     kwargs["response_format"] = {"type": "json_object"}

        # Only include temperature if the model supports it
        if not is_reasoning:
            temp_val = self.parameters.get("temperature", self.parameters.get("llm_temperature", None))
            if temp_val is not None:
                kwargs["temperature"] = float(temp_val)

        def _extract_text(resp) -> str:
            # Prefer convenience property
            content = getattr(resp, "output_text", None)
            if content:
                return content
            # Fallback: dig the first textual piece out of structured output
            output = getattr(resp, "output", None)
            if isinstance(output, list) and output:
                first = output[0]
                cont = getattr(first, "content", None) or (first.get("content") if isinstance(first, dict) else None)
                if isinstance(cont, list) and cont:
                    text = getattr(cont[0], "text", None) or (cont[0].get("text") if isinstance(cont[0], dict) else None)
                    if text:
                        return text
            return ""

        # ---- call with graceful param stripping on 400s ----
        try:
            resp = client.responses.create(**kwargs)
            content = _extract_text(resp)
        except Exception as e:
            msg = str(e)
            # If the server complains about specific params, strip and retry once.
            retry = False
            for p in ("temperature", "top_p", "presence_penalty", "frequency_penalty", "stop"):
                if f"Unsupported parameter: '{p}'" in msg or f"'{p}' is not supported" in msg:
                    kwargs.pop(p, None)
                    retry = True
            if retry:
                try:
                    resp = client.responses.create(**kwargs)
                    content = _extract_text(resp)
                except Exception as e2:
                    content = f"API_ERROR: {type(e2).__name__}: {e2}"
            else:
                content = f"API_ERROR: {type(e).__name__}: {e}"

        # ---- log & return ----
        self.parameters.setdefault("model_type", "openai")
        self.parameters.setdefault("model", model)
        self._log_interaction(prompt_type, prompt, content or "", context or {})
        return content or ""

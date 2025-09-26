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
      - temperature: default 0.2
      - max_tokens: default 512
      - use_response_format_json: default True (for JSON modes)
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

        model = self.parameters.get("model", "gpt-4o-mini")
        temperature = float(self.parameters.get("temperature", 0.2))
        max_tokens = int(self.parameters.get("max_tokens", 512))
        use_resp_fmt = bool(self.parameters.get("use_response_format_json", True))

        # Optional system message
        system_msg = self.parameters.get("system_message")
        messages = []
        if system_msg:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": prompt})

        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        # Encourage strict JSON for JSON-demanding modes
        if prompt_type in ("generation", "policy_update") and use_resp_fmt:
            # response_format is supported by current chat models (e.g., gpt-4o family)
            kwargs["response_format"] = {"type": "json_object"}

        # Execute request
        try:
            resp = client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content if resp and resp.choices else ""
        except Exception as e:
            # Convert hard API errors into a clear message while preserving flow
            content = f"API_ERROR: {type(e).__name__}: {e}"

        # Log and return
        self.parameters.setdefault("model_type", "openai")
        self.parameters.setdefault("model", model)
        self._log_interaction(prompt_type, prompt, content, context or {})
        return content

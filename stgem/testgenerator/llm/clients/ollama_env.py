"""Ollama-backed in-loop client using OpenAI-compatible chat completions."""

from __future__ import annotations

import os

from stgem.testgenerator.llm.clients.real_inloop import LLMClientInLoopReal


class LLMClientInLoopOllamaEnv(LLMClientInLoopReal):
    """Local Ollama client variant for in-loop generation."""

    default_parameters = {
        **LLMClientInLoopReal.default_parameters,
        "model_type": "ollama_env",
        "provider": "ollama",
        "model": "deepseek-r1:1.5b",
        "env_base_url_var": "OLLAMA_BASE_URL",
        "base_url": "http://localhost:11434/v1",
        # Ollama ignores API keys by default; keep a placeholder for OpenAI SDK compatibility.
        "api_key": "ollama",
    }

    def _get_client(self):  # pragma: no cover - network dependency
        try:
            import openai  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("openai package is required for LLMClientInLoopOllamaEnv") from exc

        api_key = self.parameters.get("api_key") or "ollama"
        base_url = self.parameters.get("base_url") or os.getenv(self.parameters.get("env_base_url_var", "OLLAMA_BASE_URL"))
        if not base_url:
            base_url = "http://localhost:11434/v1"
        return openai.OpenAI(api_key=api_key, base_url=base_url)


__all__ = ["LLMClientInLoopOllamaEnv"]
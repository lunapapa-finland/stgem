"""Client factory for the LLM generator stack."""

from __future__ import annotations

from typing import Any, Dict, Type

from stgem.testgenerator.llm.clients.base import LLMClientBase
from stgem.testgenerator.llm.clients.client_mock import LLMClientMock
from stgem.testgenerator.llm.clients.client_openai import LLMClientOpenAICompatible
from stgem.testgenerator.llm.clients.openai_env import LLMClientOpenAIEnv
from stgem.testgenerator.llm.clients.ollama_env import LLMClientOllamaEnv

_CLIENTS: Dict[str, Type[LLMClientBase]] = {
    "mock": LLMClientMock,
    "openai": LLMClientOpenAICompatible,
    "openai_env": LLMClientOpenAIEnv,
    "ollama": LLMClientOllamaEnv,
    "ollama_env": LLMClientOllamaEnv,
    "deepseek_ollama": LLMClientOllamaEnv,
    "deepseek-r1-ollama": LLMClientOllamaEnv,
}


def make_client(parameters: Dict[str, Any] | None) -> LLMClientBase:
    """Instantiate an LLM client using ``model_type`` selection."""

    params = dict(parameters or {})
    model_type = (params.get("model_type") or "mock").lower()
    client_cls = _CLIENTS.get(model_type, LLMClientMock)
    return client_cls(parameters=params)


__all__ = ["make_client"]

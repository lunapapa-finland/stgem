from __future__ import annotations

from typing import Any, Dict, Type

from stgem.testgenerator.llm.base_client import LLMClientBase
from stgem.testgenerator.llm.default_client import LLM_Client
from stgem.testgenerator.llm.openai_client import OpenAIClient


_CLIENTS: Dict[str, Type[LLMClientBase]] = {
    "default": LLM_Client,
    "openai": OpenAIClient,
}


def make_client(parameters: Dict[str, Any] | None) -> LLMClientBase:
    """Instantiate an LLM client using ``model_type`` selection."""

    params = dict(parameters or {})
    model_type = (params.get("model_type") or "default").lower()
    client_cls = _CLIENTS.get(model_type, LLM_Client)
    return client_cls(parameters=params)

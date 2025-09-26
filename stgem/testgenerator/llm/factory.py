from typing import Dict, Any, Type

from stgem.testgenerator.llm.base_client import LLMClientBase
from stgem.testgenerator.llm.client import LLM_Client
from stgem.testgenerator.llm.openai_client import OpenAIClient


_CLIENTS: Dict[str, Type[LLMClientBase]] = {
    "mock": LLM_Client,
    "default": LLM_Client,
    "openai": OpenAIClient,
}


def make_client(parameters: Dict[str, Any] | None) -> LLMClientBase:
    params = parameters or {}
    model_type = (params.get("model_type") or "mock").lower()
    cls = _CLIENTS.get(model_type, LLM_Client)
    return cls(parameters=params)

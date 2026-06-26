"""LLM test generator package.

Expose a stable top-level API for common entry points without importing
deprecated modules.
"""

from stgem.testgenerator.gllmpro.clients.base import LLMClientBase
from stgem.testgenerator.gllmpro.clients.client_mock import LLMClientMock
from stgem.testgenerator.gllmpro.clients.client_openai import LLMClientOpenAICompatible
from stgem.testgenerator.gllmpro.clients.factory import make_client
from stgem.testgenerator.gllmpro.clients.ollama_env import LLMClientOllamaEnv
from stgem.testgenerator.gllmpro.clients.openai_env import LLMClientOpenAIEnv
from stgem.testgenerator.gllmpro.core.generator import LLMGenerator
from stgem.testgenerator.gllmpro.core.gating import (
	GATE_CONSTRAINT,
	GATE_HISTORY,
	GATE_INBATCH,
	GATE_PASS,
	GATE_SCHEMA,
	build_history_index,
	compute_batch_size,
	gate_candidate,
	stable_hash,
)
from stgem.testgenerator.gllmpro.parsing.response_parser import Candidate, CandidateResponseParser

__all__ = [
	"LLMClientBase",
	"LLMClientMock",
	"LLMClientOpenAICompatible",
	"LLMClientOpenAIEnv",
	"LLMClientOllamaEnv",
	"LLMGenerator",
	"make_client",
	"Candidate",
	"CandidateResponseParser",
	"GATE_PASS",
	"GATE_SCHEMA",
	"GATE_CONSTRAINT",
	"GATE_INBATCH",
	"GATE_HISTORY",
	"build_history_index",
	"compute_batch_size",
	"gate_candidate",
	"stable_hash",
]

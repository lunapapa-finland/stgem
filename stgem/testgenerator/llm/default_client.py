from __future__ import annotations

import json
import random
from typing import Any

from stgem.testgenerator.llm.base_client import LLMClientBase


class LLM_Client(LLMClientBase):
    """Default mock client implementation used in tests.

    Inherits logging/setup helpers from LLMClientBase and focuses on
    producing deterministic mock responses based on prompt_type.
    """

    def send_request(self, prompt: str, context: dict[str, Any] | None = None) -> str:
        """Return a deterministic mock response for tests."""

        context = context or {}
        prompt_type = "generation"

        inputs = self.inputs or {}
        candidates: dict[str, list[float]] = {}
        for key, metadata in inputs.items():
            count = int(metadata["control_point"])
            candidates[key] = [
                self.test_rng.uniform(metadata["min"], metadata["max"])
                for _ in range(count)
            ]

        response_obj = {
            "input": candidates,
            "est_r": self.test_rng.uniform(0, 1),
            "reason": "mock generation",
            "lineage_step": self.test_rng.randint(0, context.get("max_step", 0)),
        }

        self._log_interaction(prompt_type, prompt, response_obj, context)
        return json.dumps(response_obj, ensure_ascii=False)

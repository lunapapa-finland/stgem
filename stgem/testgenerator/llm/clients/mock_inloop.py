"""Mock multi-candidate client for the in-loop path."""

from __future__ import annotations

import json
from typing import Any

from stgem.testgenerator.llm.base_client import LLMClientBase


class LLMClientInLoopMock(LLMClientBase):
    """Deterministic mock client that emits multiple candidates per prompt."""

    default_parameters = {
        "model_type": "mock",
        "model": "mock_inloop",
        "max_candidates": 1,
    }

    def send_request(self, prompt: str, context: dict[str, Any] | None = None) -> str:
        context = context or {}
        prompt_type = "generation"
        # Honor the requested batch size; avoid inflating beyond the caller's intent.
        batch_size = int(context.get("batch_size", 1) or 1)
        total = batch_size
        allow_lineage = context.get("allow_lineage") or [0]
        inputs = self.inputs or {}
        lineage_choices = [val for val in allow_lineage if isinstance(val, (int, float))]
        if not lineage_choices:
            lineage_choices = [0]
        candidates: list[dict[str, Any]] = []
        for idx in range(total):
            cand_inputs: dict[str, list[float]] = {}
            for key, metadata in inputs.items():
                count = int(metadata.get("control_point", 1))
                cand_inputs[key] = [self.test_rng.uniform(metadata["min"], metadata["max"]) for _ in range(count)]
            # Pick a random allowed lineage (default seeded via client_parameters['seed']).
            lineage_step = int(self.test_rng.choice(lineage_choices)) if lineage_choices else 0
            candidates.append(
                {
                    "input": cand_inputs,
                    "est_r": self.test_rng.uniform(0, 1),
                    "reason": f"mock candidate {idx}",
                    # mimic real LLM by sampling an allowed lineage step
                    "lineage_step": lineage_step,
                }
            )

        self._log_interaction(prompt_type, prompt, candidates, context)
        return json.dumps(candidates, ensure_ascii=False)


__all__ = ["LLMClientInLoopMock"]

import json
from multiprocessing import context
import random
import re
from typing import Dict, Any

from stgem.testgenerator.llm.base_client import LLMClientBase


class LLM_Client(LLMClientBase):
    """Default mock client implementation used in tests.

    Inherits logging/setup helpers from LLMClientBase and focuses on
    producing deterministic mock responses based on prompt_type.
    """

    def send_request(self, prompt: str, context: Dict[str, Any] | None = None) -> str:
        # Mock/default behavior without external API dependencies.
     
        if context.get("is_training") is True:
            prompt_type = 'training'
        else:
            prompt_type = "generation"

        if context.get("is_training") is True:

            strategies = [
                {
                    "strategy1": "1) Explore boundaries. 2) Perturb best-so-far. 3) Increase focus near low robustness.",
                    "strategy2": "1) Uniform sampling. 2) Zoom into promising regions. 3) Balance exploration/exploitation.",
                },
                {
                    "strategy1": "1) Latin hypercube warmup. 2) Boundary sweep.",
                    "strategy2": "1) Local Gaussian perturbations near best r.",
                },
                {
                    "strategy1": "1) Edge probing. 2) Focus around low-r clusters.",
                    "strategy2": "1) Add noise to top-k inputs.",
                },
                ]
            response = json.dumps(random.choice(strategies), ensure_ascii=False)
            self._log_interaction(prompt_type, prompt, response, context)
            return response
        else:
            response_obj = {}
            candidates = {}
            for key, value in self.inputs.items():
                result = []
                for i in range(1, value['control_point'] + 1):
                    result.append(self.test_rng.uniform(value['min'], value['max']))
                candidates[key] = result

            est_r = self.test_rng.uniform(0, 1)
            response_obj["input"] = candidates
            response_obj["est_r"] = est_r
            response_obj["reason"] = "mock generation"
            response_obj["lineage_step"] = self.test_rng.randint(0, context.get("max_step", 0))
            response = json.dumps(response_obj, ensure_ascii=False)

            self._log_interaction(prompt_type, prompt, response_obj, context)
            return response

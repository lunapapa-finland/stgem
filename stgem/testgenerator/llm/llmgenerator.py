import time
import os
import json
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from stgem.limit import Limit
from stgem.search import SearchSpace
from stgem.monitor.stl import STLRobustness as Goal
from stgem.sut import SystemUnderTest

from stgem import logging
from stgem.search import SearchSpace
from stgem.testgenerator.llm.factory import make_client

from stgem.testgenerator import TestGenerator
from stgem.testsuitegenerator.parameters import get_LLM_parameters
from stgem.testgenerator.llm.promptbuilder import PromptBuilder
from stgem.testgenerator.llm.policyrules import PolicyRules
from stgem.testgenerator.llm.default_client import LLM_Client
import random


class LLM_as_Generator(TestGenerator):
    # The default parameters will be fetched via the function get_parameters.
    default_parameters = {}
    def __init__(self, 
                 generator_parameters: Dict[str, Any] = None,
                 client_parameters: Dict[str, Any] = None,
                 prompt_parameters: Dict[str, Any] = None):
        if generator_parameters is None:
            generator_parameters = get_LLM_parameters("default")["generator_parameters"]
        super().__init__(parameters=generator_parameters)

        self.client_parameters = client_parameters
        self.prompt_parameters = prompt_parameters
        self.mode = "llm_as_generator"

        self.prompt_builder = PromptBuilder(parameters=self.prompt_parameters)
        # Instantiate client via factory (supports default/openai/etc.) or use injected client
        self.client = make_client(self.client_parameters)

        self.input_features: Dict[str, Dict[str, Any]] = {}
        self.limit : Optional[Limit] = None
        self.sut : Optional[SystemUnderTest] = None
        self.goal : Optional[Goal] = None
        self.goal_str : str = None
        self.limit_str : str = None
        self.robustness_threshold: float = 0.0
        self.search_space : Optional[SearchSpace] = None
        self.policy_rules = None
        self.training_patience: int = None
        self.n_no_improve: int = None

        

    def setup(
        self,
        sut: SystemUnderTest,
        search_space: SearchSpace,
        limit: Limit,
        goal: Goal,
        robustness_threshold: float = 0.0,
        initial_random_search_count: int | None = None,
        training_patience: int | None = None,
        n_no_improve: int = None,
    ):
        if initial_random_search_count is None:
            raise ValueError("initial_random_search_count must be provided for LLM_as_Generator.")
        if training_patience is None:
            raise ValueError("training_patience must be provided for LLM_as_Generator.")
        if n_no_improve is None:
            raise ValueError("n_no_improve must be provided for LLM_as_Generator.")
        
        # set up basic information
        self.sut = sut
        self.limit = limit
        self.goal = goal
        self.goal_str = str(goal)
        self.search_space = search_space
        self.robustness_threshold = robustness_threshold
        self.n_no_improve = n_no_improve
        for feature in self.search_space.new_ifv():
            for dim in range(1, feature.dimension + 1):
                self.input_features[f"{feature.name}_{dim}"] = {
                    "range": "[-1 , 1]",  # here cannot use feature.range directly, since the requested candidates are normalized
                    "type": "float number",  # currently only real features are supported
                }

        # set up prompt builder and client
        self.prompt_builder.setup(inputs=self.input_features, goal=self.goal_str, 
                                  limit=self.limit, robustness_threshold=self.robustness_threshold, mode=self.mode,
                                  initial_random_search_count=initial_random_search_count, training_patience=training_patience, n_no_improve=self.n_no_improve)
        self.client.setup(prompt_builder=self.prompt_builder, inputs_dim=len(self.input_features))

        self.training_patience = training_patience




    def train(self, I: np.array, O: np.array, remaining: float = 1.0):

        performance = {}
        time_start = time.perf_counter()
        logging.debug("Training the LLM model...")

        # Read prior strategies from version log if available (last few entries)
        try:
            log_path = (self.client.parameters.get("strategy_version_log_full_path") if hasattr(self, "client") and hasattr(self.client, "parameters") else None)
        except Exception:
            pass

        training_prompt = self.prompt_builder.build_llm_as_generator_training_prompt(I=I, O=O, log_path=log_path)
        prompt_instructions = self.prompt_builder.load_prompt_instruction_from_llm_as_generator_training_stage()

        context = {
            "is_training": True,
            "generator": self.__class__.__name__,
            "prompt_instructions": prompt_instructions,
        }

        response = self.client.send_request(training_prompt, context=context)
        # Parse the Response
        strat_obj = self.client.parse_search_strategy_response(response)

        self.prompt_builder.searching_strategy = json.dumps(strat_obj, ensure_ascii=False)


        # Version log the strategy change
        try:
            # Use client-resolved per-run path for strategy versioning logs
            log_path = (self.client.parameters.get("strategy_version_log_full_path") if hasattr(self, "client") and hasattr(self.client, "parameters") else None)
            if log_path:
                # Ensure directory exists
                try:
                    import os
                    dname = os.path.dirname(log_path)
                    if dname and not os.path.exists(dname):
                        os.makedirs(dname, exist_ok=True)
                except Exception:
                    pass
                rec = {
                    "ts": time.time(),
                    "run_id": getattr(self.client, "parameters", {}).get("run_id"),
                    "event": "strategy_update",
                    # Store as dict when available to make JSONL parsing robust
                    "strategy": strat_obj if isinstance(strat_obj, dict) else self.prompt_builder.searching_strategy,
                    "history_size": len(I),
                }
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

        performance["training_time"] = time.perf_counter() - time_start

        return performance
    
    def generate_next_normalized(self, remaining: float = 1.0) -> tuple[np.array, float]:

        try:
            log_path = (self.client.parameters.get("strategy_version_log_full_path") if hasattr(self, "client") and hasattr(self.client, "parameters") else None)
        except Exception:
            pass

        performance = {}
        time_start = time.perf_counter()
        logging.debug("Asking LLM for next normalized output...")

        # generate_next_prompt = self.prompt_builder.build_llm_as_generator_generation_prompt_body(best_k_candidates=best_k_candidates, k=self.k)
        generate_next_prompt = self.prompt_builder.build_llm_as_generator_generation_prompt_body(I=self.search_space.known_inputs(), O=self.search_space.known_outputs(), log_path=log_path)

        # Send request to LLM client and process the response
        ctx = {"is_training": False, "generator": self.__class__.__name__, "dimension": len(self.input_features)}
        response = self.client.send_request(generate_next_prompt, context=ctx)
        # Parse the Response
        next_obj = self.client.parse_generation_next_response(response)

        # Validate the parsed response to ensure it meets the required format and constraints
        candidate_test, estimated_objective, reason = self._candidate_validation(next_obj)

        performance["generation_time"] = time.perf_counter() - time_start

        return candidate_test, estimated_objective, performance
    



    def _candidate_validation(self, next_obj: dict) -> Tuple[np.array, float, str]:
        if len(next_obj["input"]) != len(self.input_features):
            raise ValueError(f"LLM generated input dimension {len(next_obj['input'])} does not match expected dimension {len(self.input_features)}.")

        return next_obj["input"], next_obj["est_r"], next_obj["reason"]
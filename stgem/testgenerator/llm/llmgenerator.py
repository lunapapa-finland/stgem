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
import re


class LLM_as_Generator(TestGenerator):
    # The default parameters will be fetched via the function get_parameters.
    default_parameters = {}
    def __init__(self, 
                 generator_parameters: Dict[str, Any] = None,
                 client_parameters: Dict[str, Any] = None,
                 prompt_parameters: Dict[str, Any] = None,
                 client=None):
        if generator_parameters is None:
            generator_parameters = get_LLM_parameters("default")["generator_parameters"]
        super().__init__(parameters=generator_parameters)

        self.client_parameters = client_parameters
        self.prompt_parameters = prompt_parameters
        self.mode = "llm_as_generator"

        self.prompt_builder = PromptBuilder(parameters=self.prompt_parameters)
        # Instantiate client via factory (supports mock/openai/etc.) or use injected client
        if client is not None:
            self.client = client
        else:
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

        

    def setup(self, sut: SystemUnderTest, search_space: SearchSpace, limit: Limit, goal: Goal, robustness_threshold: float = 0.0, random_search_limit: int = None, policy_update_frequency: int = None):
        if random_search_limit is None or policy_update_frequency is None: 
            raise ValueError("Both random_search_limit and policy_update_frequency must be provided for LLM_as_Policy_Updater.")
        
        # set up basic information
        self.sut = sut
        self.limit = limit
        self.goal = goal
        self.goal_str = str(goal)
        self.search_space = search_space
        self.robustness_threshold = robustness_threshold
        for feature in self.search_space.new_ifv():
            for dim in range(1, feature.dimension + 1):
                self.input_features[f"{feature.name}_{dim}"] = {
                    "range": "[-1 , 1]",  # here cannot use feature.range directly, since the requested candidates are normalized
                    "type": "real number",  # currently only real features are supported
                }

        # Build optional rules (same mechanism as policy updater)
        feature_names = list(self.input_features.keys())
        rules_cfg = (self.prompt_parameters or {}).get("policy_rules") or (self.parameters or {}).get("policy_rules")
        self.policy_rules = PolicyRules.from_context(rules_cfg, feature_names=feature_names, goal_str=self.goal_str)
        augmented_goal = self.goal_str
        # if self.policy_rules:
        #     augmented_goal = f"{self.goal_str} | CouplingRules: {self.policy_rules.describe()}"

        # set up prompt builder and client
        self.prompt_builder.setup(inputs=self.input_features, goal=augmented_goal, 
                                  limit=self.limit, robustness_threshold=self.robustness_threshold, 
                                  default_rules=self.default_strategy_for_llm_as_generator, mode = self.mode,
                                  random_search_limit=random_search_limit, policy_update_frequency=policy_update_frequency)
        self.client.setup(prompt_builder=self.prompt_builder)




    def train(self, I: np.array, O: np.array, remaining: float = 1.0, **kwargs):

        performance = {}
        time_start = time.perf_counter()
        logging.debug("Training the LLM model...")

        # Read prior strategies from version log if available (last few entries)
        prior_strategies = []
        try:
            log_path = (self.client.parameters.get("strategy_version_log_full_path") if hasattr(self, "client") and hasattr(self.client, "parameters") else None)
        except Exception:
            pass

        training_prompt = self.prompt_builder.build_llm_as_generator_training_prompt(I=I, O=O, log_path=log_path)

        # Send request to LLM client and process the response
        ctx = kwargs.copy() if isinstance(kwargs, dict) else {}
        # Ensure context marks this as training and from Generator
        ctx.setdefault("is_training", True)
        ctx.setdefault("role", self.__class__.__name__)
        response = self.client.send_request(training_prompt, context=ctx)
        # Parse the Response
        search_strategy = self.client.parse_search_strategy_response(response)
        # Update the searching strategy in the prompt builder; store as JSON string for header/gen prompts
        try:
            strat_obj = search_strategy.get("strategy")
            if isinstance(strat_obj, dict):
                self.prompt_builder.searching_strategy = json.dumps(strat_obj, ensure_ascii=False)
            else:
                self.prompt_builder.searching_strategy = str(strat_obj)
        except Exception as e:
            logging.debug(f"Failed to set searching strategy: {e}")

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
        best_k_candidates = self._best_k_candidates(I=self.search_space.known_inputs(), O=self.search_space.known_outputs(), k=self.k)

        # generate_next_prompt = self.prompt_builder.build_llm_as_generator_generation_prompt_body(best_k_candidates=best_k_candidates, k=self.k)
        generate_next_prompt = self.prompt_builder.build_llm_as_generator_generation_prompt_body(I=self.search_space.known_inputs(), O=self.search_space.known_outputs(), log_path=log_path)

        # Send request to LLM client and process the response
        ctx = {"is_training": False, "role": self.__class__.__name__}
        response = self.client.send_request(generate_next_prompt, context=ctx)
        # Parse the Response
        next_candidate = self.client.parse_generation_next_response(response)

        # Validate the parsed response to ensure it meets the required format and constraints
        candidate_test, estimated_objective = self._candidate_validation(next_candidate)
        # Apply policy rules repair if configured
        if self.policy_rules is not None:
            candidate_test, _ = self.policy_rules.repair_candidate(candidate_test)

        performance["generation_time"] = time.perf_counter() - time_start

        return candidate_test, estimated_objective, performance
    

    def _candidate_validation(self, candidate: Dict[str, Any]) -> Tuple[np.array, float]:
        # Validate vector in normalized space [-1,1] per dimension and clip; optionally enforce schema

        # TODO: need to check if the candidate has been proposed before, if yes, ask the LLM again.
        d = len(self.input_features)
        vec = candidate.get("input") if isinstance(candidate, dict) else None
        est = candidate.get("est_r", 0.5) if isinstance(candidate, dict) else 0.5
        enforce_schema = bool(self.prompt_builder.parameters.get("enforce_json_schema", True))
        if vec is None or not isinstance(vec, (list, tuple)) or len(vec) != d:
            logging.debug("LLM response missing or malformed, sampling random candidate.")
            nv = 2 * np.random.rand(d) - 1
            return nv, float(est)
        # Basic schema: all floats, range [-1,1]
        try:
            nv = np.array(vec, dtype=float)
        except Exception:
            nv = 2 * np.random.rand(d) - 1
            return nv, float(est)
        if enforce_schema:
            if not np.isfinite(nv).all() or nv.shape[0] != d:
                nv = 2 * np.random.rand(d) - 1
        # Clamp to normalized range
        nv = np.clip(nv, -1.0, 1.0)
        try:
            est_f = float(est)
        except Exception:
            est_f = 0.5
        return nv, est_f

    def _best_k_candidates(self, I: List[np.array], O: List[np.array], k: int) -> List[Tuple[np.array, float]]:
        """Select the best k candidates based on their objective values."""


        # Combine inputs and outputs into a list of tuples
        candidates = list(zip(I, O))
        # Sort candidates by their objective values (convert to float to avoid numpy array comparison issues)
        def to_float(val):
            try:
                return float(np.array(val).reshape(-1)[0])
            except Exception:
                return float('inf')
        candidates.sort(key=lambda x: to_float(x[1]))
        # Select the top k candidates
        best_k_candidates = candidates[:k]

        return best_k_candidates



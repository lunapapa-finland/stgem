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
import pandas as pd
from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal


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
        self.output_features: Dict[str, Dict[str, Any]] = {}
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
        self.stl_equation: str | None = None
        self.output_resample_frequency: float | None = None
        self.test_duration: float = 0.0

        

    def setup(
        self,
        sut: SystemUnderTest,
        search_space: SearchSpace,
        limit: Limit,
        goal: Goal,
        robustness_threshold: float = 0.0,
        training_patience: int | None = None,
        stl_equation: str | None = None,
        output_resample_frequency: float | None = None,
    ):

        # if training_patience is None:
        #     raise ValueError("training_patience must be provided for LLM_as_Generator.")
        
        # set up basic information
        self.sut = sut
        self.limit = limit
        self.goal = goal
        self.goal_str = str(goal)
        self.search_space = search_space
        self.robustness_threshold = robustness_threshold
        self.training_patience = training_patience
        self.stl_equation = stl_equation
        self.output_resample_frequency = output_resample_frequency


        for feature in self.sut.new_ifv():
            if not isinstance(feature, PiecewiseConstantSignal):
                raise ValueError("Currently only PiecewiseConstantSignal features are supported in LLM_as_Generator.")
            else:
                self.input_features[feature.name] = {
                    "type": feature.__class__.__name__, 
                    "min": float(feature._min_value),
                    "max": float(feature._max_value),
                    "control_point": feature._N_control_points,
                    "duration": sum(feature._piece_durations),
                    "piece_durations": feature._piece_durations,
                }
            test_duration = sum(feature._piece_durations)
            self.test_duration = max(test_duration, self.test_duration)
            

            # for dim in range(1, feature.dimension + 1):
            #     self.input_features[f"{feature.name}_{dim}"] = {
            #         "range": "[-1 , 1]",  # here cannot use feature.range directly, since the requested candidates are normalized
            #         "type": "float number",  # currently only real features are supported
            #         "Synthethic Frequency": "1Hz",  # Piecewise constant features have 1Hz frequency
            #         "Duration": feature._piece_durations[0]
            #     }
        for feature in self.sut.new_ofv(): 
            if not isinstance(feature, Signal):
                raise ValueError("Currently only Signal features are supported in LLM_as_Generator.")
            else:
                self.output_features[feature.name] = {
                    "type": feature.__class__.__name__, 
                    "min": feature._min_value,
                    "max": feature._max_value,
                    # "resampling_frequency_in_hz": self.output_resample_frequency
                }
            

        # set up prompt builder and client
        self.prompt_builder.setup(inputs=self.input_features, outputs=self.output_features, goal=self.goal_str, 
                                  limit=self.limit, robustness_threshold=self.robustness_threshold, mode=self.mode,
                                  training_patience=self.training_patience, stl_equation=self.stl_equation, output_resample_frequency=self.output_resample_frequency, test_duration=self.test_duration)
        self.client.setup(prompt_builder=self.prompt_builder, input_features=self.input_features, output_features=self.output_features)


    # def set_warmup_number(self, init_no_of_random_search: int = None):
    #     if init_no_of_random_search is not None:
    #         self.prompt_builder.warmup_n = init_no_of_random_search
    #     else:
    #         raise ValueError("init_no_of_random_search should be either 0 or a positive integer.")



    def train_on_search_space(self, remaining: float = 1.0, internal_history: pd.DataFrame | None = None):
        return self.train(internal_history=internal_history, remaining=remaining)

    def train(self, internal_history: pd.DataFrame | None = None, remaining: float = 1.0):

        performance = {}
        time_start = time.perf_counter()
        logging.debug("Training the LLM model...")

        # Read prior strategies from version log if available (last few entries)
        try:
            log_path = (self.client.parameters.get("strategy_version_log_full_path") if hasattr(self, "client") and hasattr(self.client, "parameters") else None)
        except Exception:
            pass

        training_prompt = self.prompt_builder.build_llm_as_generator_training_prompt(internal_history=internal_history, log_path=log_path)
        prompt_instructions = self.prompt_builder.load_prompt_instruction_from_llm_as_generator_training_stage()

        fallback_prompt = None
        strat_obj = None

        while True:
            context = {
                "is_training": True,
                "generator": self.__class__.__name__,
                "prompt_instructions": prompt_instructions,
                "fallback_prompt": fallback_prompt,
            }
            # Reset fallback so we only reuse it when we explicitly set a new one below.
            fallback_prompt = None
            try:
                response = self.client.send_request(training_prompt, context=context)
            except RuntimeError as exc:
                logging.warning("LLM training request failed: %s", exc)
                fallback_prompt = (
                    "\nAlert: your previous strategy update could not be processed. "
                    "Review the constraints and provide a valid JSON object containing updated strategies."
                )
                continue

            if response is None:
                fallback_prompt = (
                    "\nAlert: your previous strategy update was not valid. "
                    "Respond with a JSON object where each key is of the form 'strategyN' and the value is the suggested strategy text."
                )
                continue

            try:
                strat_obj = self.client.parse_search_strategy_response(response)
            except ValueError as exc:
                logging.warning("Failed to parse strategy response: %s", exc)
                fallback_prompt = (
                    "\nAlert: the last response was not valid JSON. Provide a JSON object with keys like 'strategy1', 'strategy2', ..."
                )
                continue
            break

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
                    "history_size": len(internal_history),
                }
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

        performance["training_time"] = time.perf_counter() - time_start
        performance["strategies"] = self.prompt_builder.searching_strategy

        return performance

    def generate_next(self, remaining: float = 1.0, internal_history: pd.DataFrame | None = None) -> tuple[FeatureVector, float]:
        assert self.search_space.input_vector
        nv, estimate, performance = self._generate_next(remaining=remaining, internal_history=internal_history)

        v = self.search_space.new_ifv()

        nested_nv = []
        for key, value in nv.items():
            nested_nv.append(value)
        v.set(nested_nv)

        return v, estimate, performance
    
    def _is_candidate_in_history(self, candidate_test, internal_history):
        """Return True when history already evaluated this candidate."""
        if internal_history is None or not isinstance(internal_history, pd.DataFrame):
            return False
        if internal_history.empty or "inputs" not in internal_history:
            return False

        for inputs_dict in internal_history["inputs"]:
            if inputs_dict == candidate_test:
                return True
        return False
    
    def _validate_candidate_bounds(self, candidate_test):

        # Check if keys match exactly
        if set(candidate_test.keys()) != set(self.input_features.keys()):
            raise ValueError("Keys in candidate_test do not match keys in input_features.")
        
        violating_keys = []
        
        for key in candidate_test:
            value = candidate_test[key]
            
            # Check if value is a list
            if not isinstance(value, list):
                raise ValueError(f"Value for key '{key}' in candidate_test is not a list.")
            
            # Get bounds
            bounds = self.input_features.get(key)
            if not isinstance(bounds, dict) or 'min' not in bounds or 'max' not in bounds:
                raise ValueError(f"Bounds for key '{key}' in input_features are invalid or missing 'min'/'max'.")
            
            min_val = bounds['min']
            max_val = bounds['max']
            
            # Check each element in the list
            for elem in value:
                if not (min_val <= elem <= max_val):
                    violating_keys.append(key)
                    break  # No need to check further for this key once a violation is found
        
        return violating_keys


    def _generate_next(self, remaining: float = 1.0, internal_history: pd.DataFrame | None = None) -> tuple[np.array, float]:

        try:
            log_path = (self.client.parameters.get("strategy_version_log_full_path") if hasattr(self, "client") and hasattr(self.client, "parameters") else None)
        except Exception:
            pass

        performance = {}
        time_start = time.perf_counter()
        logging.debug("Asking LLM for next output...")
        generate_next_prompt = self.prompt_builder.build_llm_as_generator_generation_prompt(internal_history=internal_history, log_path=log_path)
        fallback_prompt = None
        candidate_test = None
        estimated_objective = 0.0
        reason = ""

        while True:
            ctx = {
                "is_training": False,
                "generator": self.__class__.__name__,
                "dimension": len(self.input_features),
                "fallback_prompt": fallback_prompt,
            }
            # Clear fallback so we only append it again if we explicitly set one.
            fallback_prompt = None

            try:
                response = self.client.send_request(generate_next_prompt, context=ctx)
            except RuntimeError as exc:
                logging.warning("LLM generation request failed: %s", exc)
                fallback_prompt = (
                    "\nAlert: your previous suggestion could not be processed. Re-evaluate the constraints and respond with a valid JSON payload containing 'input', 'est_r', and 'reason'."
                )
                continue

            if response is None:
                fallback_prompt = (
                    "\nAlert: your very last suggestion for critical test-input pairs is not valid, rethink and try again."
                )
                continue

            try:
                next_obj = self.client.parse_generation_next_response(response)
            except ValueError as exc:
                logging.warning("Failed to parse generation response: %s", exc)
                fallback_prompt = (
                    "\nAlert: the last response was not valid JSON. Provide a JSON object with keys 'input', 'est_r', and 'reason'."
                )
                continue

            candidate_test, estimated_objective, reason = self._candidate_validation(next_obj)

            if self._is_candidate_in_history(candidate_test, internal_history):
                fallback_prompt = (
                    "\nAlert: your very last suggestion for critical test-input pairs "
                    f"{candidate_test} has already been evaluated. Rethink and choose non-evaluated critical test-input pairs only."
                )
                continue

            violating_keys = self._validate_candidate_bounds(candidate_test)
            if violating_keys:
                fallback_prompt = (
                    "\nAlert: your very last suggestion for critical test-input pairs "
                    f"{candidate_test} contains out-of-bound values for the following input features: {violating_keys}. "
                    "Please ensure all suggested values are within the specified bounds according to the input format."
                )
                continue

            break

        performance["generation_time"] = time.perf_counter() - time_start
        performance["reason"] = reason

        return candidate_test, estimated_objective, performance


    def _candidate_validation(self, next_obj: dict) -> Tuple[np.array, float, str]:
        if len(next_obj["input"]) != len(self.input_features):
            raise ValueError(f"LLM generated input dimension {len(next_obj['input'])} does not match expected dimension {len(self.input_features)}.")

        return next_obj["input"], next_obj["est_r"], next_obj["reason"]
import time
import os
import json
import ast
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
        # duplicate rejection tuning to discourage microscopic retries during stagnation
        self.duplicate_close_atol: float = float(self.parameters.get("duplicate_close_atol", 1e-4))
        self.duplicate_close_rtol: float = float(self.parameters.get("duplicate_close_rtol", 1e-6))
        try:
            self.duplicate_close_patience: int = int(self.parameters.get("duplicate_close_patience", 6))
        except (TypeError, ValueError):
            self.duplicate_close_patience = 6

        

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
    
    def _is_candidate_in_history(
        self,
        candidate_test,
        internal_history,
        *,
        allow_close: bool = False,
        atol: float | None = None,
        rtol: float | None = None,
    ) -> tuple[str | None, float | None, float | None]:
        """Return duplicate status for the candidate.

        Returns a tuple ``(status, used_atol, used_rtol)`` where ``status`` is
        "exact" when the same point already exists, "close" when the point is
        within the supplied tolerances, and ``None`` when the candidate is new.
        ``used_atol`` / ``used_rtol`` surface the tolerances applied so the
        caller can craft informative feedback for the LLM when a near-duplicate
        is rejected.
        """
        if internal_history is None or not isinstance(internal_history, pd.DataFrame):
            return None, None, None
        if internal_history.empty or "inputs" not in internal_history:
            return None, None, None

        if allow_close:
            atol = self.duplicate_close_atol if atol is None else float(atol)
            rtol = self.duplicate_close_rtol if rtol is None else float(rtol)
        else:
            atol = None
            rtol = None

        for inputs_dict in internal_history["inputs"]:
            if inputs_dict == candidate_test:
                return "exact", atol, rtol
            if allow_close and atol is not None and rtol is not None and self._inputs_allclose(inputs_dict, candidate_test, atol, rtol):
                return "close", atol, rtol
        return None, atol, rtol

    @staticmethod
    def _normalize_inputs_payload(inputs_payload):
        if isinstance(inputs_payload, str):
            try:
                return ast.literal_eval(inputs_payload)
            except (ValueError, SyntaxError):
                return None
        return inputs_payload

    def _inputs_allclose(self, first_inputs, second_inputs, atol: float, rtol: float) -> bool:
        first = self._normalize_inputs_payload(first_inputs)
        second = self._normalize_inputs_payload(second_inputs)
        if not isinstance(first, dict) or not isinstance(second, dict):
            return False
        if set(first.keys()) != set(second.keys()):
            return False
        for key in first:
            try:
                arr_first = np.asarray(first[key], dtype=float)
                arr_second = np.asarray(second[key], dtype=float)
            except (TypeError, ValueError):
                return False
            if arr_first.shape != arr_second.shape:
                return False
            if not np.allclose(arr_first, arr_second, atol=atol, rtol=rtol):
                return False
        return True
    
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
        fallback_attempt_count = 0
        fallback_attempt_reason: str | None = None

        escape_prompt_active = False
        escape_lineage_target: int | None = None
        required_lineage_parent: int | None = None
        last_generation: pd.Series | None = None
        if (
            internal_history is not None
            and isinstance(internal_history, pd.DataFrame)
            and not internal_history.empty
        ):
            try:
                generation_rows = internal_history[internal_history["type"] == "generation"]
                if not generation_rows.empty:
                    last_generation = generation_rows.iloc[-1]
                    anchor_step = self.prompt_builder._latest_llm_lineage_step(internal_history)
                    if anchor_step is not None:
                        try:
                            required_lineage_parent = int(anchor_step)
                        except Exception:
                            required_lineage_parent = None
                    escape_prompt_active = bool(last_generation.get("escape_cycle_needs_prompt"))
                    if escape_prompt_active:
                        try:
                            candidate_escape = self.prompt_builder._calculate_escape_lineage_step(internal_history)
                        except Exception:
                            candidate_escape = None
                        if isinstance(candidate_escape, int) and candidate_escape > 0:
                            escape_lineage_target = candidate_escape
                            required_lineage_parent = candidate_escape
            except Exception:
                escape_prompt_active = False
                escape_lineage_target = None
                required_lineage_parent = None

        allow_close_duplicates = False
        if escape_prompt_active:
            allow_close_duplicates = True
        elif last_generation is not None:
            streak_val = last_generation.get("no_improve_streak")
            try:
                if pd.notna(streak_val) and float(streak_val) >= float(self.duplicate_close_patience):
                    allow_close_duplicates = True
            except Exception:
                allow_close_duplicates = allow_close_duplicates or False

        while True:
            ctx = {
                "is_training": False,
                "generator": self.__class__.__name__,
                "dimension": len(self.input_features),
                "max_step": len(internal_history) if internal_history is not None else 0,
                "fallback_prompt": fallback_prompt,
                "fallback_attempt_count": fallback_attempt_count,
                "fallback_attempt_reason": fallback_attempt_reason,
            }
            # Clear fallback so we only append it again if we explicitly set one.
            fallback_prompt = None

            try:
                response = self.client.send_request(generate_next_prompt, context=ctx)
            except RuntimeError as exc:
                logging.warning("LLM generation request failed: %s", exc)
                fallback_prompt = (
                    "\nAlert: there was a runtime error in the previous response. Let's start over. Re-evaluate the prompt and respond with a valid JSON payload according to schema."
                )
                fallback_attempt_reason = "client_runtime_error"
                fallback_attempt_count += 1
                continue

            if response is None:
                fallback_prompt = (
                    "\nAlert: your previous response is empty. Let's start over. Re-evaluate the prompt and respond with a valid JSON payload according to schema."
                )
                fallback_attempt_reason = "empty_response"
                fallback_attempt_count += 1
                continue

            try:
                next_obj = self.client.parse_generation_next_response(response)
            except ValueError as exc:
                logging.warning("Failed to parse generation response: %s", exc)
                fallback_prompt = (
                    "\nAlert: your previous response is not valid JSON. Let's start over. Re-evaluate the prompt and respond with a valid JSON payload according to schema."
                )
                fallback_attempt_reason = "invalid_json"
                fallback_attempt_count += 1
                continue

            candidate_test, estimated_objective, lineage_step, reason = self._candidate_validation(next_obj)

            has_history = (
                internal_history is not None
                and isinstance(internal_history, pd.DataFrame)
                and not internal_history.empty
            )
            history_len = len(internal_history) if has_history else 0

            if not has_history and lineage_step != 0:
                fallback_prompt = (
                    "\nAlert: with no prior evaluations in the history, you must set 'lineage_step' to 0. Revise your suggestion accordingly and respond with a valid JSON payload according to schema."
                )
                fallback_attempt_reason = "invalid_lineage_initial"
                fallback_attempt_count += 1
                continue

            if has_history and lineage_step == 0:
                fallback_prompt = (
                    "\nAlert: lineage step 0 is reserved for the very first test. Provide a positive lineage step referencing an existing evaluation and respond with a valid JSON payload according to schema."
                )
                fallback_attempt_reason = "invalid_lineage_zero"
                fallback_attempt_count += 1
                continue

            if has_history and lineage_step > history_len:
                fallback_prompt = (
                    "\nAlert: lineage step exceeds the number of available evaluations. Choose a lineage step between 1 and "
                    f"{history_len} to reference an existing evaluation and respond with a valid JSON payload according to schema."
                )
                fallback_attempt_reason = "invalid_lineage_bounds"
                fallback_attempt_count += 1
                continue

            if escape_prompt_active and escape_lineage_target is not None and lineage_step != escape_lineage_target:
                fallback_prompt = (
                    "\nAlert: the current escape cycle mandates lineage step "
                    f"{escape_lineage_target}. Update your suggestion so it builds on that lineage and respond with a valid JSON payload according to schema."
                )
                fallback_attempt_reason = "escape_lineage_mismatch"
                fallback_attempt_count += 1
                continue

            if (
                has_history
                and not escape_prompt_active
                and required_lineage_parent is not None
                and lineage_step != required_lineage_parent
            ):
                fallback_prompt = (
                    "\nAlert: continue exploiting from the strongest known evaluation (trial "
                    f"{required_lineage_parent}). Set 'lineage_step' to {required_lineage_parent} so"
                    " your proposal extends that branch."
                )
                fallback_attempt_reason = "lineage_parent_mismatch"
                fallback_attempt_count += 1
                continue

            duplicate_status, used_atol, used_rtol = self._is_candidate_in_history(
                candidate_test,
                internal_history,
                allow_close=allow_close_duplicates,
            )
            if duplicate_status:
                if duplicate_status == "close" and used_atol is not None and used_rtol is not None:
                    fallback_prompt = (
                        "\nAlert: your very last suggestion for critical test-input pairs "
                        f"{candidate_test} is within the tolerated closeness of a prior test (atol={used_atol:g}, rtol={used_rtol:g}). "
                        "Provide a meaningfully different proposal when the search is stagnating."
                    )
                    fallback_attempt_reason = "duplicate_close"
                else:
                    fallback_prompt = (
                        "\nAlert: your very last suggestion for critical test-input pairs "
                        f"{candidate_test} has already been evaluated. Rethink and choose non-evaluated critical test-input pairs only."
                    )
                    fallback_attempt_reason = "duplicate_exact"
                fallback_attempt_count += 1
                continue

            violating_keys = self._validate_candidate_bounds(candidate_test)
            if violating_keys:
                fallback_prompt = (
                    "\nAlert: your very last suggestion for critical test-input pairs "
                    f"{candidate_test} contains out-of-bound values for the following input features: {violating_keys}. "
                    "Please ensure all suggested values are within the specified bounds according to the input format."
                )
                fallback_attempt_reason = "bounds_violation"
                fallback_attempt_count += 1
                continue

            break

        performance["generation_time"] = time.perf_counter() - time_start
        performance["reason"] = reason
        performance["lineage_step"] = lineage_step
        performance["lineage_chain"] = self.prompt_builder._format_lineage_chain(
            internal_history,
            lineage_step,
        )
        blocked_steps = self.prompt_builder.get_escape_block_map()
        if blocked_steps:
            performance["pruned_steps"] = sorted(int(step) for step in blocked_steps)

        return candidate_test, estimated_objective, performance


    def _candidate_validation(self, next_obj: dict) -> Tuple[np.array, float, str, dict[str, Any]]:
        if len(next_obj["input"]) != len(self.input_features):
            raise ValueError(f"LLM generated input dimension {len(next_obj['input'])} does not match expected dimension {len(self.input_features)}.")
        if next_obj['lineage_step'] is None or not isinstance(next_obj['lineage_step'], int) or next_obj['lineage_step'] < 0:
            raise ValueError("LLM response lineage 'step' must be a non-negative integer.")

        return next_obj["input"], next_obj["est_r"], next_obj["lineage_step"], next_obj["reason"]

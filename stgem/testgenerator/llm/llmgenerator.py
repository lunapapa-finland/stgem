from __future__ import annotations

import ast
import time
from typing import Any

import numpy as np
import pandas as pd

from stgem import logging
from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal
from stgem.limit import Limit
from stgem.monitor.stl import STLRobustness as Goal
from stgem.search import SearchSpace
from stgem.sut import SystemUnderTest
from stgem.testgenerator import TestGenerator
from stgem.testgenerator.llm.factory import make_client
from stgem.testgenerator.llm.promptbuilder import PromptBuilder
from stgem.testsuitegenerator.llm.configuration import PromptParameters
from stgem.testsuitegenerator.llm.constants import (
    LINEAGE_ARM_LABEL,
    SEMANTICS_ARM_LABEL,
    LINEAGE_PROMPT_TRACK,
    SEMANTICS_PROMPT_TRACK,
    is_llm_arm_label,
)
from stgem.testsuitegenerator.parameters import get_LLM_parameters


class LLM_as_Generator(TestGenerator):
    # The default parameters will be fetched via the function get_parameters.
    default_parameters = {}
    def __init__(
        self,
        generator_parameters: dict[str, Any] | None = None,
        client_parameters: dict[str, Any] | None = None,
        prompt_parameters: dict[str, Any] | PromptParameters | None = None,
    ):
        if generator_parameters is None:
            defaults = get_LLM_parameters("default")
            generator_parameters = defaults["generator_parameters"]
            client_parameters = client_parameters or defaults.get("client_parameters")
            prompt_parameters = prompt_parameters or defaults.get("prompt_parameters")

        super().__init__(parameters=generator_parameters)

        self.client_parameters = dict(client_parameters or {})

        escape_policy = dict(self.parameters.get("escape_policy", {}))
        duplicate_filter_cfg = dict(self.parameters.get("duplicate_filter", {}))

        if isinstance(prompt_parameters, PromptParameters):
            self.prompt_config = prompt_parameters
            prompt_payload = prompt_parameters.to_dict()
        else:
            prompt_parameters = prompt_parameters or {}
            self.prompt_config = PromptParameters.from_dict(prompt_parameters)
            prompt_payload = self.prompt_config.to_dict()

        prompt_escape_policy = dict(prompt_payload.pop("escape_policy", {}) or {})
        if prompt_escape_policy:
            for key, value in prompt_escape_policy.items():
                escape_policy.setdefault(key, value)

        if escape_policy:
            prompt_payload["escape_policy"] = dict(escape_policy)

        self.escape_policy = escape_policy
        self.duplicate_filter = duplicate_filter_cfg
        self.prompt_parameters = prompt_payload

        self.mode = "llm_as_generator"
        self.arm_label = LINEAGE_ARM_LABEL
        self.active_arm_label = self.arm_label

        self.prompt_builder = PromptBuilder(parameters=self.prompt_parameters)
        # Instantiate client via factory (supports default/openai/etc.) or use injected client
        self.client = make_client(self.client_parameters)

        self.input_features: dict[str, dict[str, Any]] = {}
        self.output_features: dict[str, dict[str, Any]] = {}
        self.limit: Limit | None = None
        self.sut: SystemUnderTest | None = None
        self.goal: Goal | None = None
        self.goal_str: str | None = None
        self.robustness_threshold: float = 0.0
        self.search_space: SearchSpace | None = None
        self.training_patience: int | None = None
        self.n_no_improve: int | None = None
        self.stl_equation: str | None = None
        self.output_resample_frequency: float | None = None
        self.test_duration: float = 0.0
        # duplicate rejection tuning to discourage microscopic retries during stagnation
        self.duplicate_close_atol = float(self.duplicate_filter.get("atol", 1e-4))
        self.duplicate_close_rtol = float(self.duplicate_filter.get("rtol", 1e-6))
        patience_value = self.duplicate_filter.get("patience", 6)
        try:
            self.duplicate_close_patience = int(patience_value)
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

            piece_durations = feature._piece_durations
            total_duration = sum(piece_durations)
            self.input_features[feature.name] = {
                "type": feature.__class__.__name__,
                "min": float(feature._min_value),
                "max": float(feature._max_value),
                "control_point": feature._N_control_points,
                "duration": total_duration,
                "piece_durations": piece_durations,
            }
            self.test_duration = max(total_duration, self.test_duration)

        for feature in self.sut.new_ofv():
            if not isinstance(feature, Signal):
                raise ValueError("Currently only Signal features are supported in LLM_as_Generator.")

            self.output_features[feature.name] = {
                "type": feature.__class__.__name__,
                "min": feature._min_value,
                "max": feature._max_value,
            }

        # set up prompt builder and client
        self.prompt_builder.setup(
            inputs=self.input_features,
            outputs=self.output_features,
            goal=self.goal_str,
            limit=self.limit,
            robustness_threshold=self.robustness_threshold,
            mode=self.mode,
            training_patience=self.training_patience,
            stl_equation=self.stl_equation,
            output_resample_frequency=self.output_resample_frequency,
            test_duration=self.test_duration,
        )
        self.client.setup(
            prompt_builder=self.prompt_builder,
            input_features=self.input_features,
            output_features=self.output_features,
        )


    def train_on_search_space(self, remaining: float = 1.0, internal_history: pd.DataFrame | None = None):
            raise NotImplementedError("No training is needed for LLM_as_Generator")

    def train(self, internal_history: pd.DataFrame | None = None, remaining: float = 1.0):

            raise NotImplementedError("No training is needed for LLM_as_Generator")

    def set_active_arm_label(self, label: str | None) -> None:
        if label is None:
            self.active_arm_label = self.arm_label
            return
        cleaned = str(label).strip()
        if is_llm_arm_label(cleaned):
            self.active_arm_label = cleaned
        else:
            self.active_arm_label = self.arm_label

    def _prompt_track_for_active_arm(self) -> str:
        if str(self.active_arm_label).strip().lower() == SEMANTICS_ARM_LABEL.lower():
            return SEMANTICS_PROMPT_TRACK
        return LINEAGE_PROMPT_TRACK

    def generate_next(
        self,
        remaining: float = 1.0,
        internal_history: pd.DataFrame | None = None,
        *,
        prompt_track: str | None = None,
    ) -> tuple[FeatureVector, float, dict[str, Any]]:
        assert self.search_space is not None and self.search_space.input_vector
        effective_track = (prompt_track or self._prompt_track_for_active_arm()).strip().lower()
        nv, estimate, performance = self._generate_next(
            remaining=remaining,
            internal_history=internal_history,
            prompt_track=effective_track,
        )

        feature_vector = self.search_space.new_ifv()
        feature_vector.set(list(nv.values()))

        return feature_vector, estimate, performance
    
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


    def _client_parameter(self, key: str, default: Any | None = None) -> Any | None:
        try:
            parameters = getattr(self.client, "parameters", {})
        except Exception:
            return default
        return parameters.get(key, default)

    def _analyze_generation_history(
        self,
        internal_history: pd.DataFrame | None,
    ) -> tuple[bool, int | None, int | None, pd.Series | None]:
        if not isinstance(internal_history, pd.DataFrame) or internal_history.empty:
            return False, None, None, None

        escape_prompt_active = False
        escape_lineage_target: int | None = None
        required_lineage_parent: int | None = None
        last_generation: pd.Series | None = None

        try:
            generation_rows = internal_history[internal_history["type"] == "generation"]
            if generation_rows.empty:
                return False, None, None, None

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

            return escape_prompt_active, escape_lineage_target, required_lineage_parent, last_generation
        except Exception:
            return False, None, None, None

    def _should_allow_close_duplicates(
        self,
        escape_prompt_active: bool,
        last_generation: pd.Series | None,
    ) -> bool:
        if escape_prompt_active:
            return True
        if last_generation is None:
            return False

        streak_val = last_generation.get("no_improve_streak")
        try:
            return pd.notna(streak_val) and float(streak_val) >= float(self.duplicate_close_patience)
        except Exception:
            return False


    def _generate_next(
        self,
        remaining: float = 1.0,
        internal_history: pd.DataFrame | None = None,
        *,
        prompt_track: str,
    ) -> tuple[dict[str, Any], float, dict[str, Any]]:

        prompt_track = (prompt_track or LINEAGE_PROMPT_TRACK).strip().lower()
        semantics_mode = prompt_track == SEMANTICS_PROMPT_TRACK

        performance: dict[str, Any] = {}
        time_start = time.perf_counter()
        logging.debug("Asking LLM for next output...")
        generate_next_prompt = self.prompt_builder.build_llm_as_generator_generation_prompt(
            internal_history=internal_history,
            prompt_track=prompt_track,
        )

        fallback_prompt = None
        fallback_attempt_count = 0
        fallback_attempt_reason: str | None = None
        candidate_test: dict[str, Any] | None = None
        estimated_objective = 0.0
        reason: Any = ""
        lineage_step = 0

        (
            escape_prompt_active,
            escape_lineage_target,
            required_lineage_parent,
            last_generation,
        ) = self._analyze_generation_history(internal_history)
        if semantics_mode:
            escape_prompt_active = False
            escape_lineage_target = None
            required_lineage_parent = None
        allow_close_duplicates = self._should_allow_close_duplicates(escape_prompt_active, last_generation)

        has_history = isinstance(internal_history, pd.DataFrame) and not internal_history.empty
        history_len = len(internal_history) if has_history else 0

        while True:
            ctx = {
                "generator": self.__class__.__name__,
                "dimension": len(self.input_features),
                "max_step": history_len,
                "fallback_prompt": fallback_prompt,
                "fallback_attempt_count": fallback_attempt_count,
                "fallback_attempt_reason": fallback_attempt_reason,
            }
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

            if not has_history and lineage_step != 0:
                fallback_prompt = (
                    "\nAlert: with no prior evaluations in the history, you must set 'lineage_step' to 0. Revise your suggestion accordingly and respond with a valid JSON payload according to schema."
                )
                fallback_attempt_reason = "invalid_lineage_initial"
                fallback_attempt_count += 1
                continue

            if not semantics_mode and has_history and lineage_step == 0:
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

            if (
                not semantics_mode
                and escape_prompt_active
                and escape_lineage_target is not None
                and lineage_step != escape_lineage_target
            ):
                fallback_prompt = (
                    "\nAlert: the current escape cycle mandates lineage step "
                    f"{escape_lineage_target}. Update your suggestion so it builds on that lineage and respond with a valid JSON payload according to schema."
                )
                fallback_attempt_reason = "escape_lineage_mismatch"
                fallback_attempt_count += 1
                continue

            if (
                not semantics_mode
                and has_history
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

        if candidate_test is None:
            raise RuntimeError("LLM generator failed to produce a candidate test input.")

        if semantics_mode:
            performance["prompt_track"] = SEMANTICS_PROMPT_TRACK
        else:
            performance["prompt_track"] = LINEAGE_PROMPT_TRACK

        return candidate_test, estimated_objective, performance


    def _candidate_validation(self, next_obj: dict) -> tuple[dict[str, Any], float, int, Any]:
        if len(next_obj["input"]) != len(self.input_features):
            raise ValueError(f"LLM generated input dimension {len(next_obj['input'])} does not match expected dimension {len(self.input_features)}.")
        if next_obj['lineage_step'] is None or not isinstance(next_obj['lineage_step'], int) or next_obj['lineage_step'] < 0:
            raise ValueError("LLM response lineage 'step' must be a non-negative integer.")

        return next_obj["input"], next_obj["est_r"], next_obj["lineage_step"], next_obj["reason"]

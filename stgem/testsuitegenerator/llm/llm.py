import ast
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
import pandas as pd

from stgem import logging
from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.rng import RandomNumberGenerator
from stgem.sut import SystemUnderTest
from stgem.testgenerator.llm.llmgenerator import LLM_as_Generator
from stgem.testgenerator.random import LHS, RandomGenerator, Uniform  # noqa: F401
from stgem.testsuitegenerator import ExploreExploitOneGoal, TestSuiteGenerator
from stgem.testsuitegenerator.parameters import get_LLM_parameters as get_parameters

from .arms import ArmRegistry
from .configuration import LLMRunConfig
from .exp3 import EXP3Controller, distance_based_exploration_prob, get_selector_rng
from .resampler import feature_dicts_equal, resample_output_signals
from .stl2formula import goal_equation_string
from .constants import (
    LINEAGE_ARM_LABEL,
    SEMANTICS_ARM_LABEL,
    DEFAULT_ARM_LABEL,
    LINEAGE_PROMPT_TRACK,
    SEMANTICS_PROMPT_TRACK,
    is_llm_arm_label,
    is_random_arm_label,
)


@dataclass(frozen=True)
class _GenerationContext:
    generator: Any
    choosing_reason: str
    input_fv: Any
    robustness_estimate: Any
    performance: Dict[str, Any]
    escape_state_snapshot: Any | None
    arm_label: str | None


class LLM_TestSuiteGenerator(ExploreExploitOneGoal):

    """Explore-exploit test suite generator driven by an LLM backend."""

    default_parameters = {}

    def __init__(
        self,
        *,
        sut: SystemUnderTest | None = None,
        goal: Monitor | None = None,
        limit: Limit | None = None,
        parameters: dict | None = None,
        robustness_threshold: float = 0.0,
    ):
        if parameters is None:
            parameters = get_parameters("default")

        TestSuiteGenerator.__init__(
            self, sut=sut, goal=goal, limit=limit, parameters=parameters
        )

        self.config = LLMRunConfig.from_parameters(self.parameters)
        self.generator_parameters: Dict[str, Any] = self.config.generator_parameters
        self.client_parameters: Dict[str, Any] = self.config.client_parameters
        self.prompt_config = self.config.prompt
        self.prompt_parameters: Dict[str, Any] = self.config.prompt_parameters_dict()
        self.config.apply_to(self)
        self.robustness_threshold: float = robustness_threshold

        self.random_generator: RandomGenerator | None = None
        self.llm_generator: LLM_as_Generator | None = None

        self.internal_results = pd.DataFrame()
        self.min_robustness: float = 1.0
        self.step_count: int = 0

        self.llm_generation_configuration_mode: str | None = None

        self.exploration_probability: float = 1.0
        self.output_resample_frequency: float | None = None
        self.stl_equation: str | None = None

        self.exp3 = EXP3Controller()
        self.arm_registry = ArmRegistry()

    def __str__(self):
        return f"{self.__class__.__name__}"

    def setup(
        self,
        sut: SystemUnderTest | None = None,
        goal: Monitor | None = None,
        limit: Limit | None = None,
        seed: int | None = None,
        rng: RandomNumberGenerator | None = None,
    ):
        TestSuiteGenerator.setup(self, sut=sut, goal=goal, limit=limit, seed=seed, rng=rng)

    def initialize(self):
        if self.has_been_initialized:
            return
        TestSuiteGenerator.initialize(self)

        self._reset_arm_registry()
        self._validate_initialization_prerequisites()
        self._initialize_random_generator()
        self._configure_goal_metadata()
        self._initialize_llm_generator()

        self.exp3.initialize(self)
        self._restore_checkpoint_if_available()
        self._recompute_lineage_metadata()
        self._log_initialization_summary()

    def _validate_initialization_prerequisites(self) -> None:
        if self.search_space is None:
            raise RuntimeError(
                "Search space not set up when initializing the LLM_TestSuiteGenerator."
            )

    def _initialize_random_generator(self) -> None:
        if self.random_search == "uniform":
            random_model = Uniform()
        else:
            raise ValueError(f"Unknown random search type '{self.random_search}'.")

        self.random_generator = RandomGenerator(random_model)
        self.random_generator.setup(search_space=self.search_space)
        self._register_arm("RandomGenerator", self.random_generator)

    def _configure_goal_metadata(self) -> None:
        self.stl_equation = goal_equation_string(self.goal)
        self.output_resample_frequency = self.parameters.get("output_resample_frequency", None)

    def _initialize_llm_generator(self) -> None:
        if self.generator_type != "LLM_as_Generator":
            raise ValueError(
                "Only 'LLM_as_Generator' is supported in generating mode;"
                f" got generator_type='{self.generator_type}'."
            )

        self.llm_generator = LLM_as_Generator(
            generator_parameters=self.generator_parameters,
            client_parameters=self.client_parameters,
            prompt_parameters=self.prompt_parameters,
        )

        llm_label = getattr(self.llm_generator, "arm_label", self.llm_generator.__class__.__name__)
        self._register_arm(llm_label, self.llm_generator)
        self._register_arm(SEMANTICS_ARM_LABEL, self.llm_generator)
        self._register_arm(DEFAULT_ARM_LABEL, self.llm_generator)
        self.llm_generation_configuration_mode = self._resolve_generation_mode()

        self.llm_generator.setup(
            sut=self.sut,
            search_space=self.search_space,
            limit=self.limit,
            goal=self.goal,
            robustness_threshold=self.robustness_threshold,
            training_patience=None,
            stl_equation=self.stl_equation,
            output_resample_frequency=self.output_resample_frequency,
        )

    def _resolve_generation_mode(self) -> str:
        generation_config = self.generator_parameters.get("llm_generation_configuration", {})
        generation_mode = str(generation_config.get("mode", "generating")).lower()
        if generation_mode in {"generating"}:
            return "generating"
        raise ValueError(
            "Only 'generating' mode is supported for llm_generation_configuration."
        )

    def _restore_checkpoint_if_available(self) -> None:
        checkpoint_id = self.parameters.get("check_point_id")
        if checkpoint_id is None:
            return

        try:
            log_path_value = self.llm_generator.client.parameters.get("log_jsonl_path")
            if not log_path_value:
                return

            log_path = Path(log_path_value)
            base_dir = log_path.parent
            checkpoint_dir = base_dir.parent / str(checkpoint_id)
            temp_internal_record_path = checkpoint_dir / "temp_internal.csv"

            self.internal_results = pd.read_csv(temp_internal_record_path)
            self.step_count = len(self.internal_results)

            temp_internal_copy = base_dir / "temp_internal.csv"
            self.internal_results.to_csv(temp_internal_copy, index=False)
            self._restore_exp3_state_from_internal()
        except Exception as exc:  # pylint: disable=broad-except
            logging.error("Error initializing temp internal record: %s", exc)

    def _log_initialization_summary(self) -> None:
        run_id = None
        if self.llm_generator is not None:
            run_id = self.llm_generator.client.parameters.get("run_id")
        logging.info(f"LLM run initialized: run_id={run_id}\n")

    def _reset_arm_registry(self) -> None:
        self.arm_registry.reset()

    def _register_arm(self, label: str, generator: Any) -> None:
        self.arm_registry.register(label, generator)

    def register_arm(self, label: str, generator: Any) -> None:
        self._register_arm(label, generator)

    def resolve_arm(self, label: str) -> Any | None:
        return self.arm_registry.resolve(label)

    def step(self):
        """Overwrite the step function for LLM-specific explore-exploit strategy."""

        generator, choosing_reason = self.select_generator()
        context: _GenerationContext | None = None

        try:
            context = self._generate_candidate(generator, choosing_reason)
            self._record_generation_time(context.performance)

            output_fv, output_features = self._execute_sut(context.input_fv)
            robustness, stl_hint = self._evaluate_robustness(context.input_fv, output_fv)
            self.search_space.record(context.input_fv, robustness)

            output_dict = output_fv.to_dict()
            resample_frequency = self._determine_resample_frequency()
            resampled_outputs = resample_output_signals(output_dict, resample_frequency)
            if resample_frequency is not None and math.isclose(
                resample_frequency, 100.0, rel_tol=0.0, abs_tol=1e-9
            ):
                assert feature_dicts_equal(
                    resampled_outputs, output_dict
                ), "Resampled outputs differ from raw SUT outputs despite 100 Hz resample frequency."

            dirty_inputs, clean_inputs = self._prepare_inputs(context.input_fv)
            clean_outputs = self._prepare_outputs(resampled_outputs)

            lineage_data = self._update_lineage_metadata(context.performance)
            internal_entry = self._build_internal_entry(
                context=context,
                robustness=robustness,
                clean_inputs=clean_inputs,
                clean_outputs=clean_outputs,
                resample_frequency=resample_frequency,
                lineage_data=lineage_data,
            )
            self.internal_results = pd.concat(
                [self.internal_results, pd.DataFrame([internal_entry])],
                ignore_index=True,
            )

            pruned_map = context.performance.get("pruned_steps") if context.performance else None
            if pruned_map:
                self._apply_pruned_annotations(pruned_map)

            result = {
                "generator": context.arm_label or context.generator.__class__.__name__,
                "robustness": robustness,
                "estimated_robustness": context.robustness_estimate,
            }
            result = result | dirty_inputs | output_dict
            return result
        except Exception:
            if context and context.escape_state_snapshot is not None:
                self.exp3.restore_escape_prompt_state(context.escape_state_snapshot)
            raise

    def _generate_candidate(self, generator: Any, choosing_reason: str) -> _GenerationContext:
        resources_remaining = self.limit.remaining()
        selected_label = getattr(self.exp3, "last_selected_label", None)
        if isinstance(selected_label, str):
            arm_label = selected_label.strip()
        else:
            arm_label = None

        if not isinstance(generator, LLM_as_Generator):
            input_fv, robustness_estimate, performance = generator.generate_next(
                remaining=resources_remaining
            )
            performance["reason"] = "Exploration using random generator."
            performance["lineage_step"] = 0
            escape_state_snapshot = None
        else:
            generator.set_active_arm_label(arm_label)
            if arm_label and arm_label.lower() == SEMANTICS_ARM_LABEL.lower():
                prompt_track = SEMANTICS_PROMPT_TRACK
            else:
                prompt_track = LINEAGE_PROMPT_TRACK
            escape_state_snapshot = self.exp3.mark_escape_prompt_consumed()
            try:
                input_fv, robustness_estimate, performance = generator.generate_next(
                    remaining=resources_remaining,
                    internal_history=self.internal_results,
                    prompt_track=prompt_track,
                )
            except Exception:
                if escape_state_snapshot is not None:
                    self.exp3.restore_escape_prompt_state(escape_state_snapshot)
                raise
            assert "reason" in performance, "LLM_as_Generator must provide a reason for generation."
            assert "lineage_step" in performance, (
                "LLM_as_Generator must provide a lineage_step for generation."
            )

        if arm_label is None:
            arm_label = getattr(generator, "arm_label", None)
        if arm_label is None and hasattr(generator, "__class__"):
            arm_label = generator.__class__.__name__

        if isinstance(performance, dict):
            performance["arm_label"] = arm_label

        return _GenerationContext(
            generator=generator,
            choosing_reason=choosing_reason,
            input_fv=input_fv,
            robustness_estimate=robustness_estimate,
            performance=performance,
            escape_state_snapshot=escape_state_snapshot,
            arm_label=arm_label,
        )

    def _record_generation_time(self, performance: Dict[str, Any]) -> None:
        generation_time = performance.get("generation_time") if performance else None
        if generation_time is not None:
            self.limit.add("generation_time", generation_time)

    def _execute_sut(self, input_fv):
        output_fv, output_features = self.sut.execute_test_fv(input_fv)
        self.limit.add("executed_tests")
        if output_features and "execution_time" in output_features:
            self.limit.add("execution_time", output_features["execution_time"])
        return output_fv, output_features

    def _evaluate_robustness(self, input_fv, output_fv) -> float:
        robustness, stl_hint = self.goal(input_fv | output_fv)
        if robustness <= self.robustness_threshold:
            self.limit.add("critical_test_count")
        self.min_robustness = min(robustness, self.min_robustness)
        return robustness, stl_hint

    def _determine_resample_frequency(self) -> float | None:
        resample_frequency = getattr(self, "output_resample_frequency", None)
        resample_frequency = self._coerce_float(resample_frequency)

        if (not resample_frequency or resample_frequency <= 0) and hasattr(
            self.goal, "default_sampling_period"
        ):
            sampling_period = self._coerce_float(getattr(self.goal, "default_sampling_period"))
            if sampling_period and sampling_period > 0:
                resample_frequency = 1.0 / sampling_period

        return resample_frequency

    @staticmethod
    def _coerce_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _prepare_inputs(input_fv) -> tuple[dict, dict]:
        dirty_inputs = input_fv.to_dict()
        clean_inputs = {
            key: (value.tolist() if isinstance(value, np.ndarray) else value)
            for key, value in dirty_inputs.items()
        }
        return dirty_inputs, clean_inputs

    @staticmethod
    def _prepare_outputs(dirty_outputs: Dict[str, Any]) -> Dict[str, Any]:
        clean_outputs: Dict[str, Any] = {}
        for key, value in dirty_outputs.items():
            if getattr(value, "ndim", 0) == 2:
                clean_outputs[key] = value[1].tolist()
            elif hasattr(value, "tolist"):
                clean_outputs[key] = value.tolist()
            else:
                clean_outputs[key] = list(value)
        return clean_outputs

    def _update_lineage_metadata(self, performance: Dict[str, Any]) -> Dict[str, Any]:
        lineage_step_value = performance.get("lineage_step") if performance else None
        reason_text = performance.get("reason") if performance else None
        lineage_refs = self._extract_lineage_references(reason_text)

        lineage_parent_int: int | None = None
        if lineage_step_value is not None:
            try:
                lineage_parent_int = int(lineage_step_value)
            except (TypeError, ValueError):
                lineage_parent_int = None

        current_step = self.step_count + 1
        parent_lookup = self._build_lineage_parent_lookup()
        lineage_chain_text, node_level = self._compute_lineage_metadata(
            current_step,
            lineage_step_value,
            parent_lookup,
        )

        if performance is not None:
            performance["lineage_chain"] = lineage_chain_text
            performance["node_level"] = node_level

        lineage_missing_parent: bool | None = None
        if lineage_refs:
            lineage_missing_parent = (
                lineage_parent_int is None or lineage_parent_int not in lineage_refs
            )
            if lineage_missing_parent:
                logging.debug(
                    f"Reason lineage mismatch at step {current_step}: lineage step {lineage_step_value} not found in reason ({reason_text})."
                )

        return {
            "lineage_step": lineage_step_value,
            "lineage_chain": lineage_chain_text,
            "node_level": node_level,
            "reason": reason_text,
            "reason_lineage_refs": json.dumps(lineage_refs) if lineage_refs else None,
            "reason_lineage_missing_parent": lineage_missing_parent,
        }

    def _build_internal_entry(
        self,
        *,
        context: _GenerationContext,
        robustness: float,
        clean_inputs: Dict[str, Any],
        clean_outputs: Dict[str, Any],
        resample_frequency: float | None,
        lineage_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        entry = {
            "step": self.step_count + 1,
            "type": "generation",
            "generator": context.arm_label or context.generator.__class__.__name__,
            "choosing_reason": context.choosing_reason,
            "inputs": clean_inputs,
            "robustness": robustness,
            "estimated_robustness": context.robustness_estimate,
            "pruned": False,
        }
        entry["arm_label"] = context.arm_label
        entry.update(lineage_data)

        if self.parameters.get("output_data", False):
            entry["resampled_outputs"] = clean_outputs
            entry["sampling_frequency_for_output_in_hz"] = resample_frequency

        return entry

    def select_generator(self):
        if self.generator_selection_strategy == "MINROBUSTNESS":
            rng = get_selector_rng(self.rng)
            if rng.random() < self.exploration_probability:
                return self.random_generator, "exploration_random"
            return self.llm_generator, "exploitation_llm"
        if self.generator_selection_strategy == "EXP3":
            return self.exp3.select_generator(self, self.random_generator, self.llm_generator)
        raise ValueError(
            f"Unknown generator selection strategy '{self.generator_selection_strategy}'."
        )

    def finalize_step(self, data, step_result):
        self.step_count += 1
        self._update_exploration_probability()

        if step_result is not None:
            self._apply_exp3_reward(step_result)
            self._record_stagnation_metadata()
            self._persist_internal_results()

        return super().finalize_step(data, step_result)

    def _update_exploration_probability(self) -> None:
        self.exploration_probability = distance_based_exploration_prob(
            min_robustness=self.min_robustness,
            robustness_threshold=self.robustness_threshold,
            eps_floor=float(getattr(self, "selector_epsilon_floor", 0.02)),
            eps_max=float(getattr(self, "selector_epsilon_max", 0.20)),
            distance_ref=float(getattr(self, "selector_distance_ref", 0.20)),
            beta=float(getattr(self, "selector_distance_beta", 1.5)),
        )

    def _apply_exp3_reward(self, step_result: Dict[str, Any]) -> None:
        reward = self.exp3.compute_reward(self, step_result)
        if reward is not None:
            self.exp3.update_weights(reward, self)

    def _persist_internal_results(self) -> None:
        if self.llm_generator is None or self.internal_results.empty:
            return

        log_path_value = self.llm_generator.client.parameters.get("log_jsonl_path")
        if not log_path_value:
            return

        temp_internal_record = Path(log_path_value).parent / "temp_internal.csv"
        try:
            self.internal_results.to_csv(temp_internal_record, index=False)
        except Exception:  # pylint: disable=broad-except
            pass

    def finalize_run(self, data):
        # Capture a lifetime snapshot so suggestions cover the whole run as well.
        try:
            self._emit_lifetime_suggestion()
        except Exception as exc:  # pylint: disable=broad-except
            logging.warning("Failed to record lifetime EXP3 suggestion: %s", exc)
        return super().finalize_run(data)

    def _emit_lifetime_suggestion(self) -> None:
        if self.exp3 is None:
            return
        # Reuse runtime metrics; skip if nothing has been generated yet.
        collect_metrics = getattr(self.exp3, "_collect_suggestion_metrics", None)
        build_suggestions = getattr(self.exp3, "_build_suggestions", None)
        suggestion_path_fn = getattr(self.exp3, "_suggestion_file_path", None)
        if collect_metrics is None or build_suggestions is None:
            return

        full_history = self._collect_full_distance_history()
        backup_history = list(getattr(self.exp3, "distance_history", []))
        backup_limit = getattr(self.exp3, "distance_history_limit", None)
        metrics = {}
        try:
            if full_history:
                self.exp3.distance_history = list(full_history)
                if backup_limit is not None:
                    self.exp3.distance_history_limit = max(len(full_history), backup_limit)
            metrics = collect_metrics(self)
        finally:
            self.exp3.distance_history = backup_history
            if backup_limit is not None:
                self.exp3.distance_history_limit = backup_limit

        if not metrics:
            return
        distance_meta = metrics.get("distance", {})
        if not distance_meta.get("samples"):
            return

        suggestions = build_suggestions(self, metrics)
        payload = {
            "step": len(full_history) if full_history else getattr(self.exp3, "step_count", 0),
            "kind": "lifetime_suggestion",
            "metrics": metrics,
            "suggestions": suggestions,
        }

        if getattr(self, "exp3_parameter_suggestions", None) is None:
            self.exp3_parameter_suggestions = []
        self.exp3_parameter_suggestions.append(payload)

        if suggestion_path_fn is None:
            return
        suggestion_path = suggestion_path_fn(self)
        if not suggestion_path:
            return
        try:
            os.makedirs(os.path.dirname(suggestion_path), exist_ok=True)
            with open(suggestion_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, sort_keys=True))
                handle.write("\n")
        except OSError as exc:  # pylint: disable=broad-except
            logging.warning("Failed to persist lifetime EXP3 suggestion: %s", exc)

    def _collect_full_distance_history(self) -> list[float]:
        if self.internal_results.empty:
            return []
        try:
            history = self.internal_results[self.internal_results["type"] == "generation"].copy()
        except KeyError:
            return []
        if history.empty:
            return []

        try:
            history["step"] = pd.to_numeric(history["step"], errors="coerce")
        except KeyError:
            pass
        history = history.sort_values(by="step", na_position="last")

        tau = float(self.robustness_threshold)
        distances: list[float] = []
        for _, row in history.iterrows():
            try:
                robustness_value = float(row.get("robustness"))
            except (TypeError, ValueError):
                continue
            distance = max(robustness_value - tau, 0.0)
            if math.isfinite(distance):
                distances.append(distance)
        return distances

    def _apply_pruned_annotations(self, pruned_steps: Iterable[int]) -> None:
        if pruned_steps is None:
            return
        if isinstance(pruned_steps, dict):
            iterator = pruned_steps.keys()
        else:
            iterator = pruned_steps
        pruned_list = list(iterator)
        if not pruned_list:
            return
        if self.internal_results.empty:
            return
        if "step" not in self.internal_results.columns or "type" not in self.internal_results.columns:
            return

        step_series = pd.to_numeric(self.internal_results["step"], errors="coerce")

        for step_value in pruned_list:
            try:
                step_int = int(step_value)
            except (TypeError, ValueError):
                continue

            mask = (self.internal_results["type"] == "generation") & (step_series == step_int)
            if not mask.any():
                continue

            for idx in self.internal_results.index[mask]:
                self.internal_results.at[idx, "pruned"] = True

    @staticmethod
    def _normalize_lineage_ref(value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, (list, dict)):
            return None
        if pd.isna(value):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            try:
                return int(float(value))
            except (TypeError, ValueError):
                return None

    def _build_lineage_parent_lookup(self) -> dict[int, int]:
        lookup: dict[int, int] = {}
        if self.internal_results.empty:
            return lookup
        columns = self.internal_results.columns
        if not {"type", "step", "lineage_step"}.issubset(columns):
            return lookup
        try:
            history = self.internal_results[self.internal_results["type"] == "generation"]
        except KeyError:
            return lookup
        for _, row in history.iterrows():
            step_int = self._normalize_lineage_ref(row.get("step"))
            if step_int is None:
                continue
            parent_int = self._normalize_lineage_ref(row.get("lineage_step"))
            if parent_int is None or parent_int <= 0:
                lookup[step_int] = 0
            else:
                lookup[step_int] = parent_int
        return lookup

    def _compute_lineage_metadata(
        self,
        step_id: int,
        parent_step_value: Any,
        parent_lookup: dict[int, int],
    ) -> tuple[str, int]:
        parent_int = self._normalize_lineage_ref(parent_step_value)
        chain_nodes: list[int] = [step_id]
        visited: set[int] = {step_id}
        current_parent = parent_int

        while current_parent is not None and current_parent > 0 and current_parent not in visited:
            chain_nodes.append(current_parent)
            visited.add(current_parent)
            current_parent = parent_lookup.get(current_parent)

        chain_nodes.append(0)
        chain_nodes.reverse()
        chain_str = " -> ".join(str(node) for node in chain_nodes)
        node_level = len(chain_nodes) - 1
        return chain_str, node_level

    def _recompute_lineage_metadata(self) -> None:
        if self.internal_results.empty:
            return
        required = {"step", "type", "lineage_step"}
        if not required.issubset(self.internal_results.columns):
            return
        try:
            history = self.internal_results[self.internal_results["type"] == "generation"]
        except KeyError:
            return
        if history.empty:
            return
        if "node_level" not in self.internal_results.columns:
            self.internal_results["node_level"] = pd.NA
        if "lineage_chain" not in self.internal_results.columns:
            self.internal_results["lineage_chain"] = pd.NA

        parent_lookup: dict[int, int] = {}
        ordered_history = history.sort_values(
            by="step",
            key=lambda series: pd.to_numeric(series, errors="coerce"),
        )

        for idx, row in ordered_history.iterrows():
            step_int = self._normalize_lineage_ref(row.get("step"))
            if step_int is None:
                continue
            parent_val = row.get("lineage_step")
            chain_str, node_level = self._compute_lineage_metadata(step_int, parent_val, parent_lookup)
            self.internal_results.at[idx, "lineage_chain"] = chain_str
            self.internal_results.at[idx, "node_level"] = node_level
            parent_int = self._normalize_lineage_ref(parent_val)
            parent_lookup[step_int] = parent_int if parent_int is not None and parent_int > 0 else 0

    @staticmethod
    def _extract_lineage_references(reason_text: str | None) -> list[int]:
        """Extract referenced steps (e.g. "#34") from a reason string."""
        if not reason_text:
            return []
        matches = re.findall(r"#\s*(\d+)", str(reason_text))
        refs: list[int] = []
        for match in matches:
            try:
                refs.append(int(match))
            except (TypeError, ValueError):
                continue
        return refs

    def _record_stagnation_metadata(self) -> None:
        if self.internal_results.empty:
            return
        idx = len(self.internal_results) - 1
        if idx < 0:
            return
        try:
            row_type = self.internal_results.at[idx, "type"]
        except KeyError:
            return
        if row_type != "generation":
            return

        state = self.exp3.stagnation_state()
        streak = state.get("steps")
        patience = state.get("patience")
        active = state.get("active")
        tolerance = state.get("tolerance")
        reward_ref = state.get("reward_distance_ref")
        tolerance_floor = state.get("tolerance_floor")
        escape_active = state.get("escape_cycle_active")
        escape_needs_prompt = state.get("escape_cycle_needs_prompt")
        escape_cycle_id = state.get("escape_cycle_id")
        escape_local_steps = state.get("escape_local_steps")
        escape_local_patience = state.get("escape_local_patience")
        base_active = state.get("base_active")

        if streak is not None:
            try:
                self.internal_results.at[idx, "no_improve_streak"] = int(streak)
            except (TypeError, ValueError):
                self.internal_results.at[idx, "no_improve_streak"] = streak
        if patience is not None:
            try:
                self.internal_results.at[idx, "stagnation_patience"] = int(patience)
            except (TypeError, ValueError):
                self.internal_results.at[idx, "stagnation_patience"] = patience
        if tolerance is not None:
            self.internal_results.at[idx, "stagnation_tolerance"] = float(tolerance)
        if reward_ref is not None:
            try:
                self.internal_results.at[idx, "reward_distance_ref"] = float(reward_ref)
            except (TypeError, ValueError):
                self.internal_results.at[idx, "reward_distance_ref"] = reward_ref
        if tolerance_floor is not None:
            try:
                self.internal_results.at[idx, "stagnation_tolerance_floor"] = float(tolerance_floor)
            except (TypeError, ValueError):
                self.internal_results.at[idx, "stagnation_tolerance_floor"] = tolerance_floor
        if active is not None:
            self.internal_results.at[idx, "stagnation_active"] = bool(active)
        if escape_active is not None:
            self.internal_results.at[idx, "escape_cycle_active"] = bool(escape_active)
        if escape_needs_prompt is not None:
            self.internal_results.at[idx, "escape_cycle_needs_prompt"] = bool(escape_needs_prompt)
        if escape_cycle_id is not None:
            self.internal_results.at[idx, "escape_cycle_id"] = escape_cycle_id
        if escape_local_steps is not None:
            self.internal_results.at[idx, "escape_local_steps"] = escape_local_steps
        if escape_local_patience is not None:
            self.internal_results.at[idx, "escape_local_patience"] = escape_local_patience
        if base_active is not None:
            self.internal_results.at[idx, "stagnation_base_active"] = bool(base_active)

    def _restore_exp3_state_from_internal(self) -> None:
        if self.internal_results.empty:
            return

        try:
            generation_rows = self.internal_results[self.internal_results["type"] == "generation"]
        except KeyError:
            return

        if generation_rows.empty:
            return

        try:
            robustness_series = pd.to_numeric(generation_rows["robustness"], errors="coerce")
        except KeyError:
            robustness_series = pd.Series(dtype=float)

        valid_robustness = robustness_series.dropna()
        if not valid_robustness.empty:
            self.min_robustness = float(valid_robustness.min())

        tau = float(self.robustness_threshold)
        distances: list[float] = []
        llm_distances: list[float] = []
        for idx, row in generation_rows.iterrows():
            try:
                robustness_value = float(row.get("robustness"))
            except (TypeError, ValueError):
                continue
            distance = max(robustness_value - tau, 0.0)
            if not math.isfinite(distance):
                continue
            distances.append(distance)
            if is_llm_arm_label(row.get("generator")):
                llm_distances.append(distance)

        if distances:
            history_limit = getattr(self.exp3, "distance_history_limit", len(distances))
            self.exp3.distance_history = distances[-history_limit:]
            self.exp3.global_best_distance = min(distances)
        else:
            self.exp3.distance_history = []
            self.exp3.global_best_distance = math.inf

        self.exp3.step_count = len(generation_rows)
        if llm_distances:
            self.exp3.stagnation_llm_best_distance = min(llm_distances)
        else:
            self.exp3.stagnation_llm_best_distance = math.inf

        last_row = generation_rows.iloc[-1]
        streak_value = last_row.get("no_improve_streak")
        if pd.notna(streak_value):
            try:
                self.exp3.stagnation_steps = max(0, int(streak_value))
            except (TypeError, ValueError):
                pass

        tolerance_value = last_row.get("stagnation_tolerance")
        if pd.notna(tolerance_value):
            try:
                self.exp3.stagnation_last_tolerance = float(tolerance_value)
            except (TypeError, ValueError):
                self.exp3.stagnation_last_tolerance = None
        else:
            self.exp3.stagnation_last_tolerance = None

        reward_ref_value = last_row.get("reward_distance_ref")
        if pd.notna(reward_ref_value):
            try:
                value = max(float(reward_ref_value), 1e-9)
            except (TypeError, ValueError):
                value = None
            if value is not None:
                setattr(self, "exp3_reward_distance_ref", value)
                self.exp3.reward_distance_ref = value

        active_value = last_row.get("stagnation_active")
        if pd.notna(active_value):
            active_flag = bool(active_value)
            self.exp3.stagnation_active_flag = active_flag
            self.exp3.stagnation_force_random = (
                active_flag and self.exp3.stagnation_force_random_enabled
            )
        else:
            self.exp3.stagnation_active_flag = False
            self.exp3.stagnation_force_random = False

        self.exp3_no_improve_streak = self.exp3.stagnation_steps
        self.exp3_stagnation_active = self.exp3.stagnation_active_flag
        self.exp3_stagnation_tolerance = self.exp3.stagnation_last_tolerance

        self._replay_rng_streams(generation_rows)

    def _replay_rng_streams(self, generation_rows: pd.DataFrame) -> None:
        if generation_rows.empty:
            return

        selector_rng = None
        if self.rng is not None:
            try:
                selector_rng = self.rng.get_rng("selector")
            except Exception:  # pylint: disable=broad-except
                selector_rng = None

        default_remaining = self.limit.remaining() if self.limit is not None else 1.0

        for _, row in generation_rows.iterrows():
            reason = row.get("choosing_reason")
            if selector_rng is not None:
                if reason == "force_random_stagnation":
                    pass
                elif reason == "epsilon_explore_random":
                    selector_rng.random()
                elif reason == "probability_draw":
                    eps_value = float(getattr(self.exp3, "epsilon", 0.0))
                    eps_min_close = float(getattr(self, "exp3_epsilon_min_close", 0.0))
                    if eps_value > 0.0 or eps_min_close > 0.0:
                        selector_rng.random()
                    selector_rng.random()
                elif reason is not None:
                    selector_rng.random()

            generator_name = row.get("generator")
            if generator_name in {"Random", "RandomGenerator"} and self.random_generator is not None:
                try:
                    generated_ifv, _, _ = self.random_generator.generate_next(remaining=default_remaining)
                except Exception as exc:  # pylint: disable=broad-except
                    logging.warning(
                        "Random generator replay failed during checkpoint restore: %s", exc
                    )
                    break

                recorded_inputs = row.get("inputs")
                if recorded_inputs:
                    self._verify_random_replay(recorded_inputs, generated_ifv)

    @staticmethod
    def _verify_random_replay(recorded_inputs: dict, generated_ifv) -> None:
        if isinstance(recorded_inputs, str):
            try:
                recorded_inputs = ast.literal_eval(recorded_inputs)
            except (ValueError, SyntaxError):
                return
        try:
            generated_inputs = generated_ifv.to_dict()
        except AttributeError:
            return

        try:
            for key, recorded_value in recorded_inputs.items():
                if key not in generated_inputs:
                    continue
                generated_value = generated_inputs[key]
                recorded_array = np.asarray(recorded_value, dtype=float)
                generated_array = np.asarray(generated_value, dtype=float)
                if recorded_array.shape != generated_array.shape:
                    logging.warning(
                        "Replay mismatch for input '%s': shape %s vs %s",
                        key,
                        recorded_array.shape,
                        generated_array.shape,
                    )
                    return
                if not np.allclose(recorded_array, generated_array, atol=1e-8, rtol=1e-6):
                    logging.warning(
                        "Replay mismatch for input '%s': expected %s, got %s",
                        key,
                        recorded_array,
                        generated_array,
                    )
                    return
        except Exception:  # pylint: disable=broad-except
            logging.debug("Unable to verify random replay consistency.")


LLMAlgorithm = LLM_TestSuiteGenerator

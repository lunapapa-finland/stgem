from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml

from stgem.limit import Limit
from stgem.testsuitegenerator.parameters import get_LLM_parameters as get_parameters
from stgem.util import merge_dictionary
import stgem.logging as log
from stgem.testsuitegenerator.llm.constants import (
    LINEAGE_PROMPT_TRACK,
    SEMANTICS_PROMPT_TRACK,
    is_lineage_arm_label,
    is_llm_arm_label,
    is_random_arm_label,
)

class PromptBuilder:
    default_parameters = {}
    def __init__(self, parameters: Dict[str, Any] = None):
        if parameters is None:
            parameters = get_parameters("default")["prompt_parameters"]
        self.parameters = merge_dictionary(parameters, self.default_parameters)
        self.inputs = {}
        self.goal = ""
        self.limit = None
        self.mode = ""
        self.header = ""
        self.robustness_threshold = 0.0
        self.number_of_candidates = 1
        self.input_dimension = 0
        self.templates = {}
        self.stl_equation = ""
        self.output_resample_frequency: int | None = None
        self.test_duration: float | None = None
        # optional prompt knobs
        try:
            self.reason_words_limit = int((self.parameters or {}).get("reason_words_limit", 20))
        except Exception:
            self.reason_words_limit = 20
        escape_cfg = dict((self.parameters or {}).get("escape_policy") or {})
        if not escape_cfg:
            fallback_keys = (
                "escape_rank_weight",
                "escape_descendant_weight",
                "escape_recency_weight",
                "escape_random_bonus",
                "escape_random_tolerance",
                "escape_similarity_threshold",
                "escape_similarity_penalty",
                "escape_best_distance_weight",
                "escape_no_improve_weight",
                "escape_retry_penalty",
                "escape_random_override",
                "escape_semantic_retry_threshold",
                "escape_semantic_descendant_threshold",
                "escape_semantic_distance_threshold",
            )
            for key in fallback_keys:
                if key in (self.parameters or {}):
                    escape_cfg.setdefault(key, self.parameters.get(key))
        if "escape_policy" not in self.parameters and escape_cfg:
            self.parameters["escape_policy"] = dict(escape_cfg)

        self.escape_rank_weight = self._to_float(escape_cfg.get("escape_rank_weight"), 1.0)
        self.escape_descendant_weight = self._to_float(escape_cfg.get("escape_descendant_weight"), 0.2)
        self.escape_recency_weight = self._to_float(escape_cfg.get("escape_recency_weight"), -0.05)
        self.escape_random_bonus = self._to_float(escape_cfg.get("escape_random_bonus"), -2.0)
        self.escape_random_tolerance = self._to_float(escape_cfg.get("escape_random_tolerance"), 0.02)
        self.escape_similarity_threshold = self._to_float(escape_cfg.get("escape_similarity_threshold"), 0.05)
        self.escape_similarity_penalty = self._to_float(escape_cfg.get("escape_similarity_penalty"), 1.0)
        self.escape_best_distance_weight = self._to_float(escape_cfg.get("escape_best_distance_weight"), -0.5)
        self.escape_no_improve_weight = self._to_float(escape_cfg.get("escape_no_improve_weight"), 0.05)
        self.escape_retry_penalty = self._to_float(escape_cfg.get("escape_retry_penalty"), 1.0)
        raw_random_override = escape_cfg.get("escape_random_override", True)
        self.escape_semantic_retry_threshold = escape_cfg.get("escape_semantic_retry_threshold")
        self.escape_semantic_descendant_threshold = escape_cfg.get("escape_semantic_descendant_threshold")
        self.escape_semantic_distance_threshold = escape_cfg.get("escape_semantic_distance_threshold")
        if isinstance(raw_random_override, str):
            self.escape_random_override = raw_random_override.strip().lower() not in {"0", "false", "no"}
        else:
            self.escape_random_override = bool(raw_random_override)
        # cache last escape-pruned steps so downstream loggers can annotate history
        self._last_escape_blocked_steps: set[int] = set()

    def setup(
        self,
        inputs: Dict[str, Dict[str, Any]],
        outputs: Dict[str, Dict[str, Any]],
        goal: str,
        limit: Limit,
        robustness_threshold: float,
        mode: str | None = None,
        training_patience: int | None = None,
        stl_equation: str | None = None,
        output_resample_frequency: int | None = None,
        test_duration: float | None = None
    ):
        if mode is None:
            raise ValueError("Mode cannot be None.")
        else:
            self.mode = mode

        # if training_patience is None:
        #     raise ValueError("training_patience must be provided.")
        self.test_duration = test_duration
        self.output_resample_frequency = output_resample_frequency
        self.training_patience = training_patience
        self.stl_equation = stl_equation
        self.no_of_candidates = self.parameters.get("number_of_candidates", 1)

        self.inputs = inputs
        self.outputs = outputs
        self.input_dimension = len(inputs)
        if self.input_dimension == 0:
            raise ValueError("Input dimension cannot be zero.")
        self.goal = goal
        self.limit = limit
        self.robustness_threshold = robustness_threshold
        self._load_templates()
        # allow placeholders {goal}, {robustness_threshold}, {limit}, {inputs}
        self.inputs_desc = json.dumps(self.inputs, indent=2)
        self.output_desc = json.dumps(self.outputs, indent=2)
        # Get input keys string
        self.input_keys = list(self.inputs.keys())
        self.input_keys_string = ", ".join(self.input_keys) if self.input_keys else ""

        # Get output keys string
        self.output_keys = list(self.outputs.keys())
        self.output_keys_string = ", ".join(self.output_keys) if self.output_keys else ""

        # Get all keys string (combine and remove duplicates)
        self.all_keys = sorted(set(self.input_keys + self.output_keys))  # Sorted for consistency
        self.all_keys_string = ", ".join(self.all_keys) if self.all_keys else ""

    def _load_templates(self) -> None:
        path_value = self.parameters.get("yaml_path")
        if not path_value:
            self.templates = {}
            return

        template_path = Path(path_value)
        if not template_path.is_absolute():
            template_path = Path.cwd() / template_path

        if not template_path.exists():
            self.templates = {}
            return

        try:
            with template_path.open("r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
        except Exception:
            data = {}

        self.templates = data if isinstance(data, dict) else {}

    def __getattr__(self, name):
        if name in self.__dict__:
            return self.__dict__.get(name)
        elif "parameters" in self.__dict__ and name in self.parameters:
            return self.parameters.get(name)
        else:
            raise AttributeError(name)

    @staticmethod
    def _to_float(value: Any, default: float) -> float:
        try:
            if value is None:
                return default
            return float(value)
        except (TypeError, ValueError):
            return default


    def _process_limit_string(self, limit_str: str) -> tuple[int, int]:
        if 'WT' in limit_str:
            raise ValueError('limit cannot contain WallTime')

        # Initialize default values
        current_exec, total_exec = 0, 0
        current_crit, total_crit = 0, 0
        has_exec, has_crit = False, False

        # Try to extract E:current/total and C:current/total using regex
        exec_match = re.search(r'E:(\d+)/(\d+)', limit_str)
        crit_match = re.search(r'C:(\d+)/(\d+)', limit_str)

        # Parse execution counts if present
        if exec_match:
            try:
                current_exec, total_exec = map(int, exec_match.groups())
                has_exec = True
            except ValueError:
                raise ValueError(f"Invalid execution counts in limit string: {limit_str}")

        # Parse critical test counts if present
        if crit_match:
            try:
                current_crit, total_crit = map(int, crit_match.groups())
                has_crit = True
            except ValueError:
                raise ValueError(
                    "Invalid critical counts in limit string:"
                    f" {limit_str}, you are calling critical not falsification task."
                )

        return total_crit, total_exec

    def _build_prompt_header(self) -> str:
        # If YAML template for header exists, format it; else use default
        tmpl = None
        if self.templates and isinstance(self.templates, dict):
            tmpl = self.templates.get("header")

        if tmpl:

            try:
                total_critical, total_executions = self._process_limit_string(str(self.limit))
                header = tmpl.format(goal=self.goal,
                                     robustness_threshold=self.robustness_threshold,
                                     total_critical=total_critical,
                                     total_executions=total_executions,
                                     inputs=self.inputs_desc,
                                     outputs=self.output_desc,
                                     stl_equation=self.stl_equation,
                                     all_keys_string=self.all_keys_string,
                                     input_keys_string=self.input_keys_string,
                                     output_keys_string=self.output_keys_string,
                                     output_resample_frequency=self.output_resample_frequency,
                                     test_duration=self.test_duration,
                )
                if not header.endswith("\n"):
                    header += "\n"
                return header
            except Exception:
                raise ValueError("Error formatting header template with provided parameters.")





    def _build_prompt_body(self, internal_history: pd.DataFrame | None = None) -> tuple[str, bool]:

        try:
            generation_rows = internal_history[internal_history['type'] == 'generation'].copy()
        except Exception:
            generation_rows = pd.DataFrame()
        if self.parameters.get("history_hidden_threshold") is not None:
            remainder = len(generation_rows) % self.parameters.get("history_hidden_threshold", 15)
            # Truncate to the last 'remainder' 
            generation_rows = generation_rows.tail(remainder)
            if len(generation_rows) == 0:
                log.info("All history rows have been hidden due to history_hidden_threshold.")
        if generation_rows is None or not isinstance(generation_rows, pd.DataFrame):
            return "No history available yet.\n", False



        summary_lines: list[str] = []

        def _summarize_ref_pattern(raw_inputs: Any) -> str | None:
            source = None
            if isinstance(raw_inputs, dict):
                source = raw_inputs
            elif isinstance(raw_inputs, str):
                try:
                    parsed = ast.literal_eval(raw_inputs)
                except Exception:
                    return None
                if isinstance(parsed, dict):
                    source = parsed
            if not isinstance(source, dict):
                return None
            ref_value = None
            for key in ("REF", "ref", "Ref"):
                if key in source:
                    ref_value = source[key]
                    break
            if ref_value is None:
                return None
            try:
                ref_arr = np.asarray(ref_value, dtype=float).flatten()
            except Exception:
                return None
            if ref_arr.size == 0:
                return None
            amplitude = ref_arr.max() - ref_arr.min()
            tail = ref_arr[-4:] if ref_arr.size > 4 else ref_arr
            tail_str = ", ".join(f"{val:.3g}" for val in tail)
            if ref_arr.size > tail.size:
                tail_str = f"... {tail_str}"
            return f"range {amplitude:.3g}, tail [{tail_str}]"

        if not generation_rows.empty:
            generation_rows["_robustness_val"] = pd.to_numeric(
                generation_rows.get('robustness'), errors='coerce'
            )
            valid_mask = generation_rows["_robustness_val"].notna()
            valid_vals = generation_rows.loc[valid_mask, "_robustness_val"]
            if not valid_vals.empty:
                finite_mask = np.isfinite(valid_vals.to_numpy(dtype=float, copy=True))
                finite_vals = valid_vals[finite_mask]
                if not finite_vals.empty:
                    best_idx = finite_vals.idxmin()
                    best_val = float(finite_vals.loc[best_idx])
                    best_step = generation_rows.loc[best_idx, 'step']
                    summary_lines.append(
                        f"Best robustness so far: {best_val:.6g} at step #{best_step}."
                    )

                    recent_span = finite_vals.tail(min(len(finite_vals), 40))
                    q1 = float(recent_span.quantile(0.25))
                    q3 = float(recent_span.quantile(0.75))
                    spread = max(q3 - q1, 1e-9)
                    last_val = float(recent_span.iloc[-1])
                    if len(recent_span) >= 2:
                        prev_val = float(recent_span.iloc[-2])
                        delta = prev_val - last_val
                        norm_delta = max(min(delta / spread, 99.0), -99.0)
                        if delta > 0:
                            delta_desc = "improved"
                        elif delta < 0:
                            delta_desc = "regressed"
                        else:
                            delta_desc = "flat"
                        summary_lines.append(
                            f"Latest robustness {delta_desc}: Δ={delta:+.3g} (norm {norm_delta:+.2f})."
                        )
                    else:
                        summary_lines.append(f"Current robustness: {last_val:.6g}.")

                    normalized_best_gap = max(min((last_val - best_val) / spread, 99.0), -99.0)
                    summary_lines.append(
                        f"Gap from best (normalized IQR): {normalized_best_gap:+.2f}."
                    )

                    ref_summary = _summarize_ref_pattern(generation_rows.iloc[-1].get('inputs'))
                    if ref_summary:
                        summary_lines.append(f"Latest REF pattern: {ref_summary}.")

        history_block: list[str] = []
        # if summary_lines:
        #     history_block.append("Recent Summary:\n" + "\n".join(summary_lines))

        last_generation_row: pd.Series | None = None
        for _, row in generation_rows.iterrows():
            inputs_str = str(row.get('inputs'))
            resampled_outputs_str = str(row.get('resampled_outputs')) if 'resampled_outputs' in row else None
            robustness_str = str(row.get('robustness'))
            generator_label = row.get('generator')
            if is_random_arm_label(generator_label):
                prefix = "Exploration"
            elif is_llm_arm_label(generator_label):
                prefix = "Exploitation"
            else:
                prefix = "Generation"
            reason_str = f"{prefix}, {row.get('reason')}"
            if resampled_outputs_str is not None:
                line = (
                    f"#{row.get('step')} Evaluation\n"
                    f" Tested Inputs: {inputs_str}\n"
                    f" Resampled Outputs: {resampled_outputs_str}\n"
                    f" Robustness: {robustness_str}\n"
                    # f" Reason: {reason_str}"
                )
            else:
                line = (
                    f"#{row.get('step')} Evaluation\n"
                    f" Tested Inputs: {inputs_str}\n"
                    f" Robustness: {robustness_str}\n"
                    # f" Reason: {reason_str}"
                )
            history_block.append(line)
            last_generation_row = row

        if not history_block:
            history_block.append("No history available yet.")

        escape_required = False
        if last_generation_row is None and generation_rows is not None and not generation_rows.empty:
            try:
                last_generation_row = generation_rows.iloc[-1]
            except Exception:
                last_generation_row = None

        if last_generation_row is not None:
            escape_required = bool(last_generation_row.get('escape_cycle_needs_prompt', False))

        return '\n'.join(history_block) + '\n', escape_required

   

    def get_escape_block_map(self) -> set[int]:
        """Return the most recent escape-pruned steps."""
        return set(getattr(self, "_last_escape_blocked_steps", set()))

    def _calculate_escape_lineage_step(self, internal_history: pd.DataFrame | None = None) -> int:
        # reset pruning cache unless we populate it below
        self._last_escape_blocked_steps = set()
        if internal_history is None or internal_history.empty:
            return 0
        try:
            history = internal_history[internal_history["type"] == "generation"].copy()
        except KeyError:
            return 0
        if history.empty:
            return 0

        history["step_val"] = pd.to_numeric(history.get("step"), errors="coerce")
        history.dropna(subset=["step_val"], inplace=True)
        if history.empty:
            return 0
        history["step_val"] = history["step_val"].astype(int)

        history["robustness_val"] = pd.to_numeric(history.get("robustness"), errors="coerce")
        history["robustness_val"] = history["robustness_val"].replace({np.nan: np.inf})

        def _parse_inputs(value: Any) -> Dict[str, np.ndarray] | None:
            if isinstance(value, dict):
                source = value
            elif isinstance(value, str):
                try:
                    parsed = ast.literal_eval(value)
                except Exception:
                    return None
                if not isinstance(parsed, dict):
                    return None
                source = parsed
            else:
                return None
            parsed_inputs: Dict[str, np.ndarray] = {}
            for key, raw_val in source.items():
                try:
                    arr = np.asarray(raw_val, dtype=float)
                except Exception:
                    return None
                if arr.ndim == 0:
                    arr = arr.reshape(1)
                parsed_inputs[str(key)] = np.asarray(arr, dtype=float)
            return parsed_inputs if parsed_inputs else None

        history["parsed_inputs"] = history.get("inputs").apply(_parse_inputs)
        history["no_improve_val"] = pd.to_numeric(history.get("no_improve_streak"), errors="coerce").fillna(0.0)

        blocked_steps: set[int] = set()
        current_cycle_id = None

        parent_children: dict[int, set[int]] = {}
        for _, rel_row in history.iterrows():
            try:
                child_step = int(rel_row.get("step_val"))
            except Exception:
                continue
            parent_value = rel_row.get("lineage_step")
            if parent_value is None:
                continue
            try:
                parent_step = int(parent_value)
            except Exception:
                continue
            if parent_step <= 0:
                continue
            parent_children.setdefault(parent_step, set()).add(child_step)

        def enqueue_with_descendants(root_step: int) -> None:
            if root_step <= 0:
                return
            stack: list[int] = [root_step]
            while stack:
                current = stack.pop()
                if current in blocked_steps:
                    continue
                blocked_steps.add(current)
                stack.extend(parent_children.get(current, ()))

        if {"escape_cycle_id", "choosing_reason"}.issubset(history.columns):
            try:
                current_cycle_id = int(history.iloc[-1].get("escape_cycle_id"))
            except Exception:
                current_cycle_id = None

            if current_cycle_id is not None:
                try:
                    cycle_rows = history.loc[history["escape_cycle_id"] == current_cycle_id]
                except Exception:
                    cycle_rows = pd.DataFrame()

                if not cycle_rows.empty:
                    candidate_roots: list[int] = []
                    for _, row in cycle_rows.iterrows():
                        try:
                            if str(row.get("choosing_reason", "")) == "escape_cycle_prompt":
                                lineage_value = row.get("lineage_step")
                                if lineage_value is None:
                                    continue
                                lineage_step = int(lineage_value)
                                if lineage_step > 0:
                                    candidate_roots.append(lineage_step)
                        except Exception:
                            continue

                    for root in candidate_roots:
                        try:
                            enqueue_with_descendants(int(root))
                        except Exception:
                            continue

        escape_fail_counts: dict[int, int] = {}
        if {"choosing_reason", "lineage_step"}.issubset(history.columns):
            for _, row in history.iterrows():
                if str(row.get("choosing_reason", "")) == "escape_cycle_prompt":
                    try:
                        lineage_key = int(pd.to_numeric(row.get("lineage_step"), errors="coerce"))
                    except Exception:
                        continue
                    if lineage_key > 0:
                        escape_fail_counts[lineage_key] = escape_fail_counts.get(lineage_key, 0) + 1

        self._last_escape_blocked_steps = set(blocked_steps)

        lineage_series = history.get("lineage_step")
        if lineage_series is not None:
            try:
                lineage_counts = (
                    lineage_series.dropna()
                    .map(lambda value: int(value))
                    .loc[lambda series: series > 0]
                    .value_counts()
                    .to_dict()
                )
            except Exception:
                lineage_counts = {}
        else:
            lineage_counts = {}

        history["descendant_count"] = history["step_val"].map(lambda step: lineage_counts.get(int(step), 0))

        ranks = history["robustness_val"].rank(method="min", ascending=True, na_option="keep") - 1
        history["robustness_rank"] = ranks.fillna(len(history)).astype(float)

        generator_series = history.get("generator")
        if generator_series is not None:
            try:
                llm_mask = generator_series.map(is_llm_arm_label)
            except Exception:
                llm_mask = pd.Series(False, index=history.index)
        else:
            llm_mask = pd.Series(False, index=history.index)

        llm_rows = history[llm_mask]
        best_llm = llm_rows["robustness_val"].min() if not llm_rows.empty else np.inf
        stalled_row = llm_rows.iloc[-1] if not llm_rows.empty else history.iloc[-1]
        stalled_step = int(stalled_row["step_val"]) if "step_val" in stalled_row else None
        stalled_inputs = stalled_row.get("parsed_inputs")

        def mean_abs_distance(candidate: Dict[str, np.ndarray] | None, reference: Dict[str, np.ndarray] | None) -> float:
            if not isinstance(candidate, dict) or not isinstance(reference, dict):
                return float("inf")
            diffs: list[float] = []
            keys = self.input_keys if getattr(self, "input_keys", None) else candidate.keys()
            for key in keys:
                cand_arr = candidate.get(key)
                ref_arr = reference.get(key)
                if cand_arr is None or ref_arr is None:
                    continue
                if not isinstance(cand_arr, np.ndarray):
                    try:
                        cand_arr = np.asarray(cand_arr, dtype=float)
                    except Exception:
                        continue
                if not isinstance(ref_arr, np.ndarray):
                    try:
                        ref_arr = np.asarray(ref_arr, dtype=float)
                    except Exception:
                        continue
                if cand_arr.shape != ref_arr.shape or cand_arr.size == 0:
                    continue
                diffs.append(float(np.mean(np.abs(cand_arr - ref_arr))))
            if not diffs:
                return float("inf")
            return float(np.mean(diffs))

        history["mean_abs_diff"] = history["parsed_inputs"].apply(lambda cand: mean_abs_distance(cand, stalled_inputs))

        if self.escape_random_override and np.isfinite(best_llm):
            try:
                if generator_series is not None:
                    random_mask = generator_series.map(is_random_arm_label) & (
                        history["robustness_val"] <= best_llm - self.escape_random_tolerance
                    )
                else:
                    random_mask = pd.Series(False, index=history.index)
            except Exception:
                random_mask = pd.Series(False, index=history.index)
            random_candidates = history[random_mask]
            if not random_candidates.empty:
                try:
                    random_idx = random_candidates["robustness_val"].astype(float).idxmin()
                    random_override_row = history.loc[random_idx]
                    random_override_step = int(random_override_row.get("step_val", 0))
                except Exception:
                    random_override_step = None
                else:
                    if random_override_step > 0:
                        blocked_steps.discard(random_override_step)
                        self._last_escape_blocked_steps = set(blocked_steps)
                        return random_override_step

        if not blocked_steps and stalled_step is not None:
            enqueue_with_descendants(stalled_step)
            self._last_escape_blocked_steps = set(blocked_steps)

        if blocked_steps:
            try:
                history["escape_blocked"] = history["step_val"].isin(blocked_steps)
            except Exception:
                history["escape_blocked"] = False
        else:
            history["escape_blocked"] = False

        def _similarity_penalty(mean_diff: float) -> float:
            if not np.isfinite(mean_diff):
                return 0.0
            threshold = max(self.escape_similarity_threshold, 0.0)
            if mean_diff <= threshold:
                span = max(threshold, 1e-9)
                return self.escape_similarity_penalty * (1.0 - min(mean_diff / span, 1.0))
            return 0.0

        def compute_score(row: pd.Series) -> float:
            score = (
                self.escape_rank_weight * float(row.get("robustness_rank", 0.0))
                + self.escape_descendant_weight * float(row.get("descendant_count", 0.0))
                + self.escape_recency_weight * float(row.get("step_val", 0.0))
            )
            generator_name = row.get("generator")
            robustness_val = float(row.get("robustness_val", np.inf))
            if generator_name == "Random" and np.isfinite(best_llm):
                if robustness_val <= best_llm - self.escape_random_tolerance:
                    score += self.escape_random_bonus
            if stalled_step is not None and int(row.get("step_val", -1)) == stalled_step:
                score += self.escape_similarity_penalty
            retry_count = escape_fail_counts.get(int(row.get("step_val", 0)), 0)
            try:
                lineage_retry_key = int(pd.to_numeric(row.get("lineage_step"), errors="coerce"))
            except Exception:
                lineage_retry_key = 0
            if lineage_retry_key > 0:
                retry_count = max(retry_count, escape_fail_counts.get(lineage_retry_key, 0))
            score += self.escape_retry_penalty * float(retry_count)
            score += self.escape_no_improve_weight * float(row.get("no_improve_val", 0.0))
            score += _similarity_penalty(float(row.get("mean_abs_diff", np.inf)))
            return float(score)

        history["escape_score"] = history.apply(compute_score, axis=1)
        if history.get("escape_blocked") is not None and history["escape_blocked"].any():
            filtered_history = history[~history["escape_blocked"]]
            if filtered_history.empty:
                filtered_history = history
        else:
            filtered_history = history

        diversity_threshold = max(self.escape_similarity_threshold, 0.0)
        target_history = filtered_history
        try:
            diversity_mask = filtered_history["mean_abs_diff"] > diversity_threshold
        except Exception:
            diversity_mask = pd.Series(False, index=filtered_history.index)
        if diversity_mask.any():
            target_history = filtered_history[diversity_mask]
        else:
            random_subset = filtered_history[filtered_history.get("generator") == "Random"]
            if not random_subset.empty:
                target_history = random_subset

        if target_history.empty:
            target_history = filtered_history
        target_history = target_history.sort_values(by=["escape_score", "step_val"], ignore_index=False)
        best_row = target_history.iloc[0]

        try:
            best_step = int(best_row.get("step_val", 0))
        except Exception:
            best_step = 0

        if best_step > 0:
            enqueue_with_descendants(best_step)

        self._last_escape_blocked_steps = set(blocked_steps)

        return best_step


    def build_llm_as_generator_generation_prompt(
        self,
        internal_history: pd.DataFrame | None = None,
        *,
        prompt_track: str = LINEAGE_PROMPT_TRACK,
    ) -> str:
        # Assemble final prompt using YAML template
        prompt_track = (prompt_track or LINEAGE_PROMPT_TRACK).strip().lower()
        semantics_mode = prompt_track == SEMANTICS_PROMPT_TRACK
        header = self._build_prompt_header() or ""
        history_block, escape_required = self._build_prompt_body(internal_history)
        if semantics_mode:
            escape_required = False

        body_tmpl = self.templates.get("body") if (self.templates and isinstance(self.templates, dict)) else None
        if semantics_mode:
            exploitation_content = (
                self.templates.get("exploitationTrack3")
                if (self.templates and isinstance(self.templates, dict))
                else None
            )
        elif not escape_required:
            exploitation_content = (
                self.templates.get("exploitationTrack1")
                if (self.templates and isinstance(self.templates, dict))
                else None
            )
        else:
            exploitation_content = (
                self.templates.get("exploitationTrack2")
                if (self.templates and isinstance(self.templates, dict))
                else None
            )
        if not body_tmpl or not exploitation_content:
            raise ValueError("No template found in loaded templates.")
        total_critical, total_executions = self._process_limit_string(str(self.limit))
        if semantics_mode:
            exploitation_content_formatted = exploitation_content
        elif not escape_required:
            anchor_step = self._latest_llm_lineage_step(internal_history)
            lineage_step_value = anchor_step if anchor_step is not None else 0
            lineage_chain = self._format_lineage_chain(internal_history, lineage_step_value)
            try:
                exploitation_content_formatted = exploitation_content.format(
                    lineage_step=lineage_step_value,
                    lineage_chain=lineage_chain,
                )
            except Exception as exc:
                raise ValueError(
                    "Error formatting exploitation template with current lineage step and chain."
                ) from exc
        else:
            escape_lineage_step = self._calculate_escape_lineage_step(internal_history)
            escape_lineage_step = escape_lineage_step if escape_lineage_step is not None else 0
            lineage_chain = self._format_lineage_chain(internal_history, escape_lineage_step)
            old_lineage_chain = "0"
            if internal_history is not None and not internal_history.empty:
                try:
                    generation_rows = internal_history[internal_history["type"] == "generation"]
                except KeyError:
                    generation_rows = pd.DataFrame()
                if not generation_rows.empty:
                    generator_series = generation_rows.get("generator")
                    if generator_series is not None:
                        try:
                            llm_mask = generator_series.map(is_llm_arm_label)
                        except Exception:
                            llm_mask = pd.Series(False, index=generation_rows.index)
                    else:
                        llm_mask = pd.Series(False, index=generation_rows.index)
                    llm_rows = generation_rows[llm_mask]
                    if not llm_rows.empty:
                        try:
                            last_llm_step = int(pd.to_numeric(llm_rows.iloc[-1].get("step"), errors="coerce"))
                        except Exception:
                            last_llm_step = None
                        if last_llm_step is not None and last_llm_step > 0:
                            old_lineage_chain = self._format_lineage_chain(internal_history, last_llm_step)
            try:
                exploitation_content_formatted = exploitation_content.format(
                    escape_lineage_step=escape_lineage_step,
                    lineage_chain=lineage_chain,
                    old_lineage_chain=old_lineage_chain,
                )
            except Exception as exc:
                raise ValueError(
                    "Error formatting exploitation template with escape lineage details."
                ) from exc

        try:
            body = body_tmpl.format(
                history_block=history_block,
                exploitation_content=exploitation_content_formatted,
                total_executions=total_executions,
                no_of_candidates=self.no_of_candidates,
                input_keys_string=self.input_keys_string,
            )
        except Exception as exc:
            raise ValueError(
                "Error formatting generation template with provided parameters"
            ) from exc
        return header + '\n' + body

    def _format_lineage_chain(
        self,
        internal_history: pd.DataFrame | None,
        target_step: int | None,
    ) -> str:
        """Return a string representation of the ancestry chain ending at ``target_step``.

        The chain is ordered from the root ancestor (typically step 0) to the
        supplied target, and will always terminate with the target identifier
        when it is greater than zero. When no meaningful lineage is available,
        fall back to ``"0"`` so the prompt still conveys a valid root.
        """

        try:
            target = int(target_step) if target_step is not None else 0
        except (TypeError, ValueError):
            target = 0

        if target <= 0:
            return "0"

        if internal_history is None or internal_history.empty:
            return str(target)

        try:
            history = internal_history[internal_history["type"] == "generation"].copy()
        except KeyError:
            return str(target)

        if history.empty:
            return str(target)

        history["step_val"] = pd.to_numeric(history.get("step"), errors="coerce")
        history.dropna(subset=["step_val"], inplace=True)
        if history.empty:
            return str(target)

        try:
            history["step_int"] = history["step_val"].astype(int)
        except Exception:
            history["step_int"] = history["step_val"]

        if "lineage_chain" in history.columns:
            try:
                matched = history.loc[history["step_int"] == target]
            except Exception:
                matched = pd.DataFrame()
            if not matched.empty:
                chain_candidate = matched.iloc[-1].get("lineage_chain")
                if isinstance(chain_candidate, str) and chain_candidate.strip():
                    return chain_candidate.strip()

        parent_map: dict[int, int] = {}
        for _, row in history.iterrows():
            try:
                child_step = int(row.get("step_int"))
            except Exception:
                continue
            parent_value = pd.to_numeric(row.get("lineage_step"), errors="coerce")
            if pd.isna(parent_value):
                continue
            try:
                parent_step = int(parent_value)
            except Exception:
                continue
            parent_map[child_step] = parent_step

        chain: list[int] = []
        visited: set[int] = set()
        current = target

        while True:
            if current in visited:
                break
            visited.add(current)
            chain.append(current)

            parent_step = parent_map.get(current)
            if parent_step is None:
                break
            if parent_step <= 0:
                chain.append(0)
                break

            current = parent_step

        chain.reverse()

        if not chain:
            return "0"

        if chain[0] != 0:
            chain.insert(0, 0)

        return " -> ".join(str(step) for step in chain)

    @staticmethod
    def _latest_llm_lineage_step(internal_history: pd.DataFrame | None) -> int | None:
        """Return the exploitation anchor for the next LLM proposal.

        The anchor normally follows the strongest ancestor within the current
        LLM lineage. When a non-LLM evaluation (for example, a Random arm
        rollout) discovers a better candidate, pivot to that step instead so
        subsequent LLM refinements build on the globally best result.
        """

        if internal_history is None or internal_history.empty:
            return None

        try:
            generation_rows = internal_history[internal_history["type"] == "generation"].copy()
        except KeyError:
            return None

        if generation_rows.empty:
            return None

        generation_rows["step_val"] = pd.to_numeric(generation_rows.get("step"), errors="coerce")
        generation_rows.dropna(subset=["step_val"], inplace=True)
        if generation_rows.empty:
            return None

        try:
            generation_rows["step_int"] = generation_rows["step_val"].astype(int)
        except Exception:
            generation_rows["step_int"] = generation_rows["step_val"]

        generation_rows["robustness_val"] = pd.to_numeric(
            generation_rows.get("robustness"), errors="coerce"
        )
        generation_rows["robustness_val"] = generation_rows["robustness_val"].replace({np.nan: np.inf})

        def _robustness_value(row: pd.Series) -> float:
            try:
                value = pd.to_numeric(row.get("robustness_val"), errors="coerce")
                if pd.isna(value):
                    return float("inf")
                return float(value)
            except Exception:
                return float("inf")

        overall_best_step: int | None = None
        overall_best_robustness: float = float("inf")
        try:
            best_idx = generation_rows["robustness_val"].astype(float).idxmin()
        except Exception:
            best_idx = None
        if best_idx is not None:
            overall_row = generation_rows.loc[best_idx]
            overall_best_robustness = _robustness_value(overall_row)
            if np.isfinite(overall_best_robustness):
                try:
                    candidate_step = int(pd.to_numeric(overall_row.get("step_int"), errors="coerce"))
                except Exception:
                    candidate_step = None
                if candidate_step is not None and candidate_step > 0:
                    overall_best_step = candidate_step

        step_lookup: dict[int, pd.Series] = {}
        for _, row in generation_rows.iterrows():
            try:
                step_int = int(pd.to_numeric(row.get("step_int"), errors="coerce"))
            except Exception:
                continue
            step_lookup[step_int] = row

        generator_series = generation_rows.get("generator")
        if generator_series is not None:
            try:
                llm_mask = generator_series.map(is_llm_arm_label)
            except Exception:
                llm_mask = pd.Series(False, index=generation_rows.index)
            try:
                lineage_mask = generator_series.map(is_lineage_arm_label)
            except Exception:
                lineage_mask = pd.Series(False, index=generation_rows.index)
        else:
            llm_mask = pd.Series(False, index=generation_rows.index)
            lineage_mask = pd.Series(False, index=generation_rows.index)

        llm_rows = generation_rows[llm_mask]
        lineage_rows = generation_rows[lineage_mask]
        if llm_rows.empty:
            return overall_best_step

        last_llm = llm_rows.iloc[-1]

        escape_cycle_active = bool(last_llm.get("escape_cycle_active"))
        escape_cycle_needs_prompt = bool(last_llm.get("escape_cycle_needs_prompt"))
        start_row = last_llm
        if escape_cycle_active and not escape_cycle_needs_prompt:
            lineage_rows_candidate = lineage_rows
            try:
                last_cycle_id = float(pd.to_numeric(last_llm.get("escape_cycle_id"), errors="coerce"))
            except Exception:
                last_cycle_id = float("nan")
            if np.isfinite(last_cycle_id):
                try:
                    candidate_mask = pd.to_numeric(lineage_rows.get("escape_cycle_id"), errors="coerce") == last_cycle_id
                    lineage_rows_candidate = lineage_rows[candidate_mask]
                except Exception:
                    lineage_rows_candidate = lineage_rows
            if lineage_rows_candidate.empty:
                lineage_rows_candidate = lineage_rows
            if not lineage_rows_candidate.empty:
                start_row = lineage_rows_candidate.iloc[-1]

        try:
            current_step = int(pd.to_numeric(start_row.get("step"), errors="coerce"))
        except Exception:
            current_step = None
        if current_step is None or current_step <= 0:
            return overall_best_step

        current_row = start_row
        best_step = current_step
        best_robustness = _robustness_value(current_row)
        freeze_branch = escape_cycle_active and not escape_cycle_needs_prompt

        visited: set[int] = set()

        while True:
            if current_step in visited:
                break
            visited.add(current_step)

            parent_value = pd.to_numeric(current_row.get("lineage_step"), errors="coerce")
            if pd.isna(parent_value):
                break

            parent_step = int(parent_value)
            if parent_step <= 0:
                break

            parent_row = step_lookup.get(parent_step)
            if parent_row is None:
                break

            parent_robustness = _robustness_value(parent_row)
            if parent_robustness < best_robustness and not freeze_branch:
                best_robustness = parent_robustness
                best_step = parent_step

            current_row = parent_row
            current_step = parent_step

        allow_global_pivot = not (escape_cycle_active and not escape_cycle_needs_prompt)
        if (
            allow_global_pivot
            and overall_best_step is not None
            and overall_best_step > 0
            and overall_best_step != best_step
            and np.isfinite(overall_best_robustness)
            and (
                not np.isfinite(best_robustness)
                or overall_best_robustness < best_robustness - 1e-12
            )
        ):
            return overall_best_step

        return best_step





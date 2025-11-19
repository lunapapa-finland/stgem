import ast
import json
import math
import os
import random
import statistics
from collections import deque
from typing import Optional

from stgem import logging


def get_selector_rng(rng_manager) -> random.Random:
    """Return a deterministic selector RNG if available, otherwise Python's random."""
    rng = None
    try:
        rng = rng_manager.get_rng("selector")
    except Exception:  # pylint: disable=broad-except
        pass
    return rng or random


def distance_based_exploration_prob(
    *,
    min_robustness: float,
    robustness_threshold: float,
    eps_floor: float,
    eps_max: float,
    distance_ref: float,
    beta: float,
) -> float:
    tau = float(robustness_threshold)
    distance = max(float(min_robustness) - tau, 0.0)
    distance_ref = max(distance_ref, 1e-9)

    x = min(1.0, (distance / distance_ref) ** beta)
    eps = eps_floor + (eps_max - eps_floor) * x
    return max(0.0, min(1.0, eps))


class EXP3Controller:
    """Manage EXP3 arm selection state for the LLM test-suite generator."""

    def __init__(self):
        self.weights: list[float] | None = None
        self.last_selected_index: Optional[int] = None
        self.last_probability: Optional[float] = None
        self.last_selected_label: Optional[str] = None
        self.arm_names: list[str] | None = None
        self.gamma: float = 0.0
        self.epsilon: float = 0.0
        self.arm_count: int = 0
        self.reward_histories: list[list[float]] | None = None
        self.window_min: int = 1
        self.window_max: int | None = None
        self.use_dynamic_window = False
        self.window_shrink_target = None
        self.eta = 0.0
        self.auto_shrink_target = False
        self.distance_history = []
        self.reward_distance_ref = 0.02
        self.distance_history_limit = 100
        self.arm_stats = None
        self.arm_window_size = 50
        self.global_best_distance = math.inf
        self.stagnation_steps = 0
        self.stagnation_patience = 12
        self.stagnation_tol_factor = 0.02
        self.stagnation_min_tol = 1e-4
        self.stagnation_epsilon_boost = 0.25
        self.stagnation_reward_scale = 0.2
        self.stagnation_llm_best_distance = math.inf
        self.stagnation_force_random = False
        self.stagnation_active_flag = False
        self.stagnation_last_tolerance = None
        self.stagnation_force_random_enabled = True
        self.stagnation_patience_min = 5
        self.stagnation_patience_max = 30
        self.suggestion_interval = None
        self.step_count = 0
        self.escape_cycle_active = False
        self.escape_cycle_needs_prompt = False
        self.escape_cycle_id = 0
        self.escape_local_steps = 0
        self.escape_local_patience = 2
        self.escape_local_patience_min = 1
        self.escape_local_patience_max = 20
        self.escape_local_best_distance = math.inf
        self.stagnation_base_active = False
        self.auto_patch_threshold = 0.5
        self.escape_cycle_records = []
        self.current_escape_cycle_record = None
        self.escape_failure_window = 3
        self.escape_success_window = 3
        self.escape_success_threshold = 2
        self.lineage_plateau_records = {}
        self.lineage_plateau_delta = 1e-3
        self.lineage_plateau_limit = 5
        self.lineage_plateau_precision = 3
        self.lineage_plateau_cooldown_steps = 0
        self.lineage_plateau_enabled = True

    def initialize(self, owner) -> None:
        arm_names = list(getattr(owner, "exp3_arms", []) or [])
        if not arm_names:
            raise ValueError("EXP3 configuration requires at least one arm.")
        arm_count = len(arm_names)

        weights = list(getattr(owner, "exp3_weight", []) or [])
        if not weights:
            weights = [1.0 for _ in range(arm_count)]
        if len(weights) != arm_count:
            raise ValueError("Mismatch between number of exp3_arms and exp3_weight entries.")

        sanitized_weights: list[float] = []
        for weight in weights:
            w = float(weight)
            if not math.isfinite(w) or w <= 0.0:
                w = 1e-6
            sanitized_weights.append(w)

        gamma_param = getattr(owner, "exp3_gamma", None)
        if gamma_param is not None:
            try:
                gamma = float(gamma_param)
            except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
                raise ValueError("EXP3 gamma override must be a real number.") from exc
        else:
            gamma = math.sqrt(
                arm_count * math.log(arm_count)
                / max((math.e - 1.0) * max(int(owner.execution_budget), 1), 1.0)
            )
        gamma = min(1.0, max(0.0, gamma))

        epsilon = float(getattr(owner, "exp3_epsilon", 0.05))
        epsilon = min(1.0, max(0.0, epsilon))

        eta_param = getattr(owner, "exp3_eta", None)
        if eta_param is not None:
            try:
                eta = float(eta_param)
            except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
                raise ValueError("EXP3 eta override must be a real number.") from exc
            if not math.isfinite(eta) or eta <= 0.0:
                raise ValueError("EXP3 eta must be positive.")
        else:
            eta = 0.2

        window_min_param = getattr(owner, "exp3_window_min", 1)
        try:
            window_min = int(window_min_param)
        except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
            raise ValueError("EXP3 window minimum must be an integer") from exc
        window_min = max(1, window_min)

        window_max_param = getattr(owner, "exp3_window_max", None)
        if window_max_param is not None:
            try:
                window_max = int(window_max_param)
            except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
                raise ValueError("EXP3 window maximum must be an integer") from exc
            if window_max < window_min:
                window_max = window_min
        else:
            window_max = None

        shrink_target_param = getattr(owner, "exp3_window_shrink_target", None)
        auto_shrink = False
        if shrink_target_param == "auto":
            shrink_target = None
            auto_shrink = True
        elif shrink_target_param is not None:
            try:
                shrink_target = float(shrink_target_param)
            except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
                raise ValueError("EXP3 window shrink target must be a real number") from exc
            if shrink_target <= 0.0:
                raise ValueError("EXP3 window shrink target must be positive")
        else:
            shrink_target = None

        self.weights = sanitized_weights
        self.last_selected_index = None
        self.last_probability = None
        self.last_selected_label = None
        self.gamma = gamma
        self.eta = eta
        self.epsilon = epsilon
        self.arm_count = arm_count
        self.arm_names = arm_names
        self.window_min = window_min
        self.window_max = window_max
        self.window_shrink_target = shrink_target
        self.use_dynamic_window = window_min > 1 or window_max is not None or shrink_target is not None or auto_shrink
        self.reward_histories = (
            [[] for _ in range(arm_count)] if self.use_dynamic_window else None
        )
        self.auto_shrink_target = auto_shrink
        reward_distance_ref = getattr(owner, "exp3_reward_distance_ref", None)
        if reward_distance_ref is None:
            reward_distance_ref = getattr(owner, "selector_distance_ref", 0.02)
        try:
            self.reward_distance_ref = max(float(reward_distance_ref), 1e-9)
        except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
            raise ValueError("EXP3 distance reference must be numeric") from exc

        history_limit = getattr(owner, "exp3_distance_history", 100)
        try:
            self.distance_history_limit = max(10, int(history_limit))
        except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
            raise ValueError("EXP3 distance history limit must be an integer") from exc

        self.stagnation_patience_min = max(1, int(getattr(owner, "exp3_stagnation_patience_min", 5)))
        self.stagnation_patience_max = max(
            self.stagnation_patience_min,
            int(getattr(owner, "exp3_stagnation_patience_max", 30)),
        )

        stagnation_patience = getattr(owner, "exp3_stagnation_patience", 12)
        try:
            self.stagnation_patience = max(1, int(stagnation_patience))
        except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
            raise ValueError("EXP3 stagnation patience must be an integer") from exc
        self.stagnation_patience = max(
            self.stagnation_patience_min,
            min(self.stagnation_patience, self.stagnation_patience_max),
        )

        try:
            tol_factor = float(getattr(owner, "exp3_stagnation_tol_factor", 0.02))
        except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
            raise ValueError("EXP3 stagnation tolerance factor must be numeric") from exc
        self.stagnation_tol_factor = max(0.0, tol_factor)

        try:
            min_tol = float(getattr(owner, "exp3_stagnation_min_tol", 1e-4))
        except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
            raise ValueError("EXP3 stagnation minimum tolerance must be numeric") from exc
        self.stagnation_min_tol = max(1e-9, min_tol)

        try:
            eps_boost = float(getattr(owner, "exp3_stagnation_epsilon_boost", 0.25))
        except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
            raise ValueError("EXP3 stagnation epsilon boost must be numeric") from exc
        self.stagnation_epsilon_boost = min(1.0, max(0.0, eps_boost))

        try:
            reward_scale = float(getattr(owner, "exp3_stagnation_reward_scale", 0.2))
        except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
            raise ValueError("EXP3 stagnation reward scale must be numeric") from exc
        self.stagnation_reward_scale = min(1.0, max(0.0, reward_scale))

        suggestion_interval_attr = getattr(owner, "exp3_suggestion_interval", None)
        if suggestion_interval_attr is None:
            suggestion_interval = None
        else:
            try:
                suggestion_interval = int(suggestion_interval_attr)
            except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
                raise ValueError("EXP3 suggestion interval must be an integer") from exc
            if suggestion_interval < 1:
                suggestion_interval = None

        self.suggestion_interval = suggestion_interval

        try:
            self.auto_patch_threshold = max(
                0.0, float(getattr(owner, "exp3_auto_patch_threshold", self.auto_patch_threshold))
            )
        except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
            raise ValueError("EXP3 auto patch threshold must be numeric") from exc

        self.distance_history = []
        self.arm_stats = [
            {
                "count": 0,
                "mean": 0.0,
                "m2": 0.0,
                "min": math.inf,
                "max": -math.inf,
                "best": math.inf,
                "last": None,
                "window": deque(maxlen=self.arm_window_size),
            }
            for _ in range(arm_count)
        ]
        self.global_best_distance = math.inf
        self.stagnation_steps = 0
        self.stagnation_llm_best_distance = math.inf
        self.stagnation_force_random = False
        self.stagnation_active_flag = False
        self.stagnation_last_tolerance = None
        self.stagnation_force_random_enabled = bool(
            getattr(owner, "exp3_stagnation_force_random", True)
        )
        self.step_count = 0
        self.escape_local_patience_min = max(1, int(getattr(owner, "exp3_escape_local_patience_min", 1)))
        default_escape_cap = max(self.stagnation_patience // 2, 3)
        self.escape_local_patience_max = max(
            self.escape_local_patience_min,
            int(getattr(owner, "exp3_escape_local_patience_max", default_escape_cap)),
        )

        escape_patience_param = getattr(owner, "exp3_escape_local_patience", None)
        if escape_patience_param is None:
            escape_local_patience = max(1, self.stagnation_patience // 3 or 1)
        else:
            try:
                escape_local_patience = max(1, int(escape_patience_param))
            except (TypeError, ValueError) as exc:
                raise ValueError("EXP3 escape local patience must be an integer") from exc
        self.escape_local_patience = max(
            self.escape_local_patience_min,
            min(escape_local_patience, self.escape_local_patience_max),
        )
        self.escape_cycle_active = False
        self.escape_cycle_needs_prompt = False
        self.escape_cycle_id = 0
        self.escape_local_steps = 0
        self.escape_local_best_distance = math.inf
        self.stagnation_base_active = False

        self.escape_failure_window = max(1, int(getattr(owner, "exp3_escape_autotune_failure_window", 3)))
        self.escape_success_window = max(1, int(getattr(owner, "exp3_escape_autotune_success_window", 3)))
        self.escape_success_threshold = max(1, int(getattr(owner, "exp3_escape_autotune_success_threshold", 2)))

        self.lineage_plateau_records = {}
        try:
            self.lineage_plateau_delta = max(
                0.0,
                float(getattr(owner, "exp3_lineage_plateau_delta", self.lineage_plateau_delta)),
            )
        except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
            raise ValueError("EXP3 lineage plateau delta must be numeric") from exc

        try:
            self.lineage_plateau_limit = max(
                0,
                int(getattr(owner, "exp3_lineage_plateau_limit", self.lineage_plateau_limit)),
            )
        except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
            raise ValueError("EXP3 lineage plateau limit must be an integer") from exc

        try:
            self.lineage_plateau_precision = max(
                0,
                int(
                    getattr(owner, "exp3_lineage_plateau_precision", self.lineage_plateau_precision)
                ),
            )
        except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
            raise ValueError("EXP3 lineage plateau precision must be an integer") from exc

        try:
            self.lineage_plateau_cooldown_steps = max(
                0,
                int(
                    getattr(
                        owner,
                        "exp3_lineage_plateau_cooldown_steps",
                        self.lineage_plateau_cooldown_steps,
                    )
                ),
            )
        except (TypeError, ValueError) as exc:  # pylint: disable=raise-missing-from
            raise ValueError("EXP3 lineage plateau cooldown steps must be an integer") from exc

        self.lineage_plateau_enabled = bool(
            getattr(owner, "exp3_lineage_plateau_enabled", self.lineage_plateau_enabled)
        )

    def select_generator(self, owner, random_generator, llm_generator):
        if self.weights is None or self.arm_names is None:
            raise RuntimeError("EXP3 state not initialised before selection.")

        if self.escape_cycle_active and self.escape_cycle_needs_prompt:
            try:
                selected_index = self.arm_names.index("LLM_as_Generator")
            except ValueError:
                selected_index = 0
            selected_label = self.arm_names[selected_index]
            generator = self._lookup_generator(selected_label, random_generator, llm_generator)
            if generator is None:
                raise RuntimeError(
                    f"EXP3 escape-cycle selected generator '{selected_label}' is not available."
                )
            self.stagnation_force_random = False
            self.last_selected_index = selected_index
            self.last_selected_label = selected_label
            self.last_probability = 1.0
            self._record_escape_cycle_selection(label=selected_label, reason="escape_cycle_prompt")
            return generator, "escape_cycle_prompt"

        probabilities = self._compute_probabilities(owner)
        rng = get_selector_rng(owner.rng)

        if self.stagnation_force_random_enabled and self.stagnation_force_random:
            try:
                selected_index = self.arm_names.index("RandomGenerator")
            except ValueError:
                selected_index = 0
            selected_label = self.arm_names[selected_index]
            generator = self._lookup_generator(selected_label, random_generator, llm_generator)
            if generator is None:
                raise RuntimeError(f"EXP3 selected generator '{selected_label}' is not available.")
            self.stagnation_force_random = False
            self.last_selected_index = selected_index
            self.last_selected_label = selected_label
            self.last_probability = 1.0
            self._record_escape_cycle_selection(label=selected_label, reason="force_random_stagnation")
            return generator, "force_random_stagnation"

        eps = self.effective_epsilon(owner)
        if eps > 0.0 and rng.random() < eps:
            try:
                selected_index = self.arm_names.index("RandomGenerator")
            except ValueError:
                selected_index = 0
            choosing_reason = "epsilon_explore_random"
            p_mix = eps + (1.0 - eps) * probabilities[selected_index]
        else:
            draw = rng.random()
            cumulative = 0.0
            selected_index = self.arm_count - 1
            for idx, prob in enumerate(probabilities):
                cumulative += prob
                if draw <= cumulative:
                    selected_index = idx
                    break
            choosing_reason = "probability_draw"
            p_mix = (1.0 - eps) * probabilities[selected_index]

        selected_label = self.arm_names[selected_index]
        selected_probability = max(1e-12, float(p_mix))
        generator = self._lookup_generator(selected_label, random_generator, llm_generator)
        if generator is None:
            raise RuntimeError(f"EXP3 selected generator '{selected_label}' is not available.")

        self.last_selected_index = selected_index
        self.last_selected_label = selected_label
        self.last_probability = selected_probability
        self._record_escape_cycle_selection(label=selected_label, reason=choosing_reason)
        return generator, choosing_reason

    def mark_escape_prompt_consumed(self) -> dict | None:
        snapshot = None
        if self.escape_cycle_active and self.escape_cycle_needs_prompt:
            snapshot = {
                "escape_cycle_needs_prompt": self.escape_cycle_needs_prompt,
                "escape_local_steps": self.escape_local_steps,
                "escape_local_best_distance": self.escape_local_best_distance,
                "stagnation_active_flag": self.stagnation_active_flag,
            }
            self.escape_cycle_needs_prompt = False
            self.escape_local_steps = 0
            self.escape_local_best_distance = math.inf
        self._refresh_stagnation_flag()
        return snapshot

    def restore_escape_prompt_needed(self) -> None:
        """Roll back a prior consumption of the escape prompt when the LLM failed to respond.

        This sets `escape_cycle_needs_prompt` back to True only when an escape cycle is active.
        It avoids bumping the cycle id and leaves other counters intact.
        """
        if self.escape_cycle_active and not self.escape_cycle_needs_prompt:
            self.escape_cycle_needs_prompt = True
        self._refresh_stagnation_flag()

    def restore_escape_prompt_state(self, snapshot: dict | None) -> None:
        if not snapshot:
            return
        self.escape_cycle_needs_prompt = snapshot.get(
            "escape_cycle_needs_prompt", self.escape_cycle_needs_prompt
        )
        self.escape_local_steps = snapshot.get("escape_local_steps", self.escape_local_steps)
        self.escape_local_best_distance = snapshot.get(
            "escape_local_best_distance", self.escape_local_best_distance
        )
        self.stagnation_active_flag = snapshot.get(
            "stagnation_active_flag", self.stagnation_active_flag
        )

    def effective_epsilon(self, owner) -> float:
        base = float(self.epsilon)
        shrink_target = self._shrink_target(owner)
        if shrink_target is None:
            eps_value = base
        else:
            eps_min_close = float(getattr(owner, "exp3_epsilon_min_close", 0.01))
            distance = max(float(owner.min_robustness) - float(owner.robustness_threshold), 0.0)
            eps_value = min(base, eps_min_close) if distance < shrink_target else base
        if self._stagnation_active():
            eps_value = max(eps_value, self.stagnation_epsilon_boost)
        return min(1.0, max(0.0, eps_value))

    def compute_reward(self, owner, step_result: dict) -> float | None:
        if self.last_selected_index is None:
            return None

        self.step_count += 1
        robustness_value = step_result.get("robustness")
        if robustness_value is None:
            self._maybe_emit_suggestions(owner, None)
            return None

        robustness = float(robustness_value)
        tau = float(owner.robustness_threshold)
        distance = max(robustness - tau, 0.0)

        stats = self.arm_stats[self.last_selected_index] if self.arm_stats else None
        prev_distance = stats["last"] if stats else None

        global_scale = self._global_scale()

        tolerance = self._stagnation_tolerance(global_scale)
        significant = False

        improvement = 0.0
        if prev_distance is None:
            improvement = 0.5
        else:
            gain = prev_distance - distance
            if gain > tolerance:
                baseline = max(prev_distance, self.reward_distance_ref, global_scale, 1e-9)
                delta_component = max(0.0, min(1.0, gain / baseline))
                rank_component = 0.0
                if stats and stats["window"]:
                    better = sum(1 for value in stats["window"] if value > distance)
                    rank_component = better / len(stats["window"])
                improvement = 0.5 * delta_component + 0.5 * rank_component
                significant = True

        global_best = self.global_best_distance
        if not math.isfinite(global_best):
            global_best = distance

        if self.escape_cycle_active:
            self._record_escape_cycle_observation(distance, tolerance, significant)

        quality = max(
            0.0,
            min(
                1.0,
                1.0
                - max(distance - global_best, 0.0)
                / (global_scale + self.reward_distance_ref),
            ),
        )

        stability = self._stability_score(stats, global_scale)
        quality_weight = 0.5 + 0.5 * stability
        base = quality_weight * quality + (1.0 - quality_weight) * improvement
        base = max(0.0, min(1.0, base))

        if stats is not None:
            self._update_arm_stats(stats, distance)
        previous_global_best = self.global_best_distance
        self._register_progress(
            distance,
            tolerance,
            self.last_selected_label,
            previous_global_best,
        )
        self.global_best_distance = min(self.global_best_distance, distance)

        if self._is_llm_label(self.last_selected_label):
            self._update_lineage_plateau_guard(owner, step_result, robustness)

        if self._stagnation_active():
            base *= self.stagnation_reward_scale
            base = max(0.0, min(1.0, base))

        if math.isfinite(distance):
            self.distance_history.append(distance)
            if len(self.distance_history) > self.distance_history_limit:
                self.distance_history = self.distance_history[-self.distance_history_limit:]

        self.stagnation_last_tolerance = tolerance
        owner.exp3_no_improve_streak = self.stagnation_steps
        owner.exp3_stagnation_active = self.stagnation_active_flag
        owner.exp3_stagnation_tolerance = tolerance
        adjusted_reward = self._adjust_reward(owner, self.last_selected_index, base)
        self._maybe_emit_suggestions(owner, distance)
        return adjusted_reward

    def update_weights(self, reward: float, owner) -> None:
        if (
            self.weights is None
            or self.last_selected_index is None
            or self.last_probability is None
        ):
            return

        decay = float(getattr(owner, "exp3_weight_decay", 1.0))
        if decay <= 0.0:
            decay = 1.0
        if decay < 1.0:
            self.weights = [w * decay for w in self.weights]

        p_eff = max(float(self.last_probability), 1e-12)
        importance_clip = float(getattr(owner, "exp3_importance_clip", 5.0))
        estimate = reward / p_eff
        if importance_clip > 0:
            estimate = min(estimate, importance_clip)

        factor = math.exp((float(self.eta) * estimate) / max(int(self.arm_count), 1))
        self.weights[self.last_selected_index] *= factor

        max_weight = max(self.weights)
        if max_weight > 1e9:
            self.weights = [w / max_weight for w in self.weights]

        if getattr(owner, "debug_exp3", False):
            logging.debug(
                f"[EXP3] update arm={self.last_selected_label} "
                f"reward={reward:.4f} p_eff={p_eff:.4f} est={estimate:.4f} "
                f"eta={self.eta:.3f} weights={[round(w, 6) for w in self.weights]}"
            )

    def _compute_probabilities(self, owner) -> list[float]:
        if not self.weights or sum(self.weights) <= 0:
            self.weights = [1.0 for _ in range(self.arm_count)]

        total_weight = float(sum(self.weights))
        base = [w / total_weight for w in self.weights]

        if getattr(owner, "exp3_prior_enabled", True):
            shrink_target = self._shrink_target(owner)
            distance = max(float(owner.min_robustness) - float(owner.robustness_threshold), 0.0)
            if shrink_target is not None and distance < shrink_target:
                prior_llm_bias = float(getattr(owner, "exp3_prior_llm_bias", 0.7))
                prior = [0.0 for _ in base]
                try:
                    idx_random = self.arm_names.index("RandomGenerator")
                    idx_llm = self.arm_names.index("LLM_as_Generator")
                except ValueError:
                    idx_random, idx_llm = 0, len(base) - 1
                if len(base) == 2:
                    prior[idx_random] = 1.0 - prior_llm_bias
                    prior[idx_llm] = prior_llm_bias
                else:
                    remaining = 1.0 - prior_llm_bias
                    for idx in range(len(base)):
                        prior[idx] = remaining / (len(base) - 1)
                    prior[idx_llm] = prior_llm_bias

                alpha = float(getattr(owner, "exp3_prior_alpha", 0.2))
                base = [(1 - alpha) * b + alpha * q for b, q in zip(base, prior)]

        gamma = float(self.gamma)
        arm_count = float(self.arm_count)
        probabilities = [(1.0 - gamma) * b + gamma / arm_count for b in base]

        total = sum(probabilities)
        if total > 0:
            probabilities = [x / total for x in probabilities]
        else:
            probabilities = [1.0 / self.arm_count] * self.arm_count

        return probabilities

    def _global_scale(self) -> float:
        history = self.distance_history
        if len(history) >= 4:
            try:
                quartiles = statistics.quantiles(history, n=4, method="inclusive")
                spread = max(quartiles[2] - quartiles[0], 0.0)
            except (statistics.StatisticsError, ValueError):
                spread = 0.0
            if spread > 0.0 and math.isfinite(spread):
                return spread
        if len(history) >= 2:
            try:
                sigma = statistics.stdev(history)
            except statistics.StatisticsError:
                sigma = 0.0
            if sigma > 0.0 and math.isfinite(sigma):
                return sigma
        return self.reward_distance_ref

    def _stability_score(self, stats, global_scale: float) -> float:
        if stats is None or stats["count"] < 2:
            return 0.5
        variance = max(stats["m2"] / max(stats["count"] - 1, 1), 0.0)
        sigma = math.sqrt(variance)
        reference = max(global_scale, self.reward_distance_ref)
        return reference / (reference + sigma)

    def _update_arm_stats(self, stats, distance: float) -> None:
        stats["count"] += 1
        delta = distance - stats["mean"]
        stats["mean"] += delta / stats["count"]
        stats["m2"] += delta * (distance - stats["mean"])
        stats["min"] = min(stats["min"], distance)
        stats["max"] = max(stats["max"], distance)
        stats["best"] = min(stats["best"], distance)
        stats["last"] = distance
        stats["window"].append(distance)

    def _dynamic_window_size(self, owner, arm_index: int) -> int:
        if not self.use_dynamic_window or self.reward_histories is None:
            return 1

        history = self.reward_histories[arm_index]
        history_len = len(history)
        if history_len == 0:
            return 1

        window_max = self.window_max if self.window_max is not None else history_len
        window_max = max(1, min(window_max, history_len))
        window_min = max(1, min(self.window_min, window_max))

        shrink_target = self._shrink_target(owner)
        if shrink_target is None:
            return window_max

        distance = max(float(owner.min_robustness) - float(owner.robustness_threshold), 0.0)
        return window_min if distance < shrink_target else window_max

    def _adjust_reward(self, owner, arm_index: int, reward: float) -> float:
        clamped = max(0.0, min(1.0, reward))

        if not self.use_dynamic_window or self.reward_histories is None:
            return clamped

        history = self.reward_histories[arm_index]
        history.append(clamped)
        window_size = self._dynamic_window_size(owner, arm_index)

        if window_size <= 0:
            return clamped

        return sum(history[-window_size:]) / window_size

    def _lookup_generator(self, label: str, random_generator, llm_generator):
        candidate_map = {
            "randomgenerator": random_generator,
            "llm_as_generator": llm_generator,
        }
        generator = candidate_map.get(label.lower())
        if generator is None:
            raise ValueError(f"EXP3 generator lookup failed for label '{label}'.")
        return generator

    def _start_escape_cycle_record(self) -> None:
        self.current_escape_cycle_record = {
            "id": self.escape_cycle_id,
            "start_step": self.step_count,
            "start_global_best": self.global_best_distance,
            "start_tolerance": self.stagnation_last_tolerance,
            "llm_attempts": 0,
            "random_draws": 0,
            "prompt_requests": 0,
            "steps": 0,
            "best_distance": math.inf,
            "best_step_offset": None,
            "first_step_significant": False,
            "significant_steps": 0,
        }

    def _finalize_escape_cycle_record(self, *, success: bool, reason: str) -> None:
        record = self.current_escape_cycle_record
        if not record:
            return
        record["end_step"] = self.step_count
        record["duration"] = max(0, self.step_count - record.get("start_step", self.step_count))
        record["success"] = bool(success)
        record["reason"] = reason
        record["completed"] = True
        best_distance = record.get("best_distance", math.inf)
        record["best_distance"] = self._finite_or_none(best_distance)
        baseline = record.get("start_global_best")
        if record["best_distance"] is not None and baseline is not None and math.isfinite(baseline):
            record["best_delta"] = self._finite_or_none(baseline - best_distance)
        else:
            record["best_delta"] = None
        self.escape_cycle_records.append(record)
        if len(self.escape_cycle_records) > 50:
            self.escape_cycle_records = self.escape_cycle_records[-50:]
        self.current_escape_cycle_record = None

    def _record_escape_cycle_selection(self, *, label: str, reason: str) -> None:
        if not self.escape_cycle_active:
            return
        if self.current_escape_cycle_record is None:
            self._start_escape_cycle_record()
        record = self.current_escape_cycle_record
        if record is None:
            return
        if reason == "escape_cycle_prompt":
            record["prompt_requests"] = record.get("prompt_requests", 0) + 1
        lowered = (label or "").lower()
        if lowered == "llm_as_generator":
            record["llm_attempts"] = record.get("llm_attempts", 0) + 1
        elif lowered == "randomgenerator":
            record["random_draws"] = record.get("random_draws", 0) + 1

    def _record_escape_cycle_observation(self, distance: float, tolerance: float, significant: bool) -> None:
        if not self.escape_cycle_active:
            return
        if self.current_escape_cycle_record is None:
            self._start_escape_cycle_record()
        record = self.current_escape_cycle_record
        if record is None:
            return
        record["steps"] = record.get("steps", 0) + 1
        if significant:
            record["significant_steps"] = record.get("significant_steps", 0) + 1
            if record["steps"] == 1:
                record["first_step_significant"] = True
        if math.isfinite(distance):
            best_distance = record.get("best_distance", math.inf)
            if distance < best_distance:
                record["best_distance"] = distance
                record["best_step_offset"] = record["steps"]
        record["last_distance"] = distance
        record["last_tolerance"] = tolerance

    def _count_consecutive_cycle_failures(self) -> int:
        count = 0
        for record in reversed(self.escape_cycle_records):
            if record.get("success"):
                break
            count += 1
        return count

    def _escape_cycle_metrics(self) -> dict:
        total_records = len(self.escape_cycle_records)
        active_record = self.current_escape_cycle_record or {}
        if total_records == 0 and not active_record:
            return {}

        metrics = {
            "count": total_records,
            "active": self.escape_cycle_active,
            "failure_window": self.escape_failure_window,
            "success_window": self.escape_success_window,
            "consecutive_failures": self._count_consecutive_cycle_failures(),
        }

        window = max(self.escape_failure_window, self.escape_success_window)
        recent_cycles = self.escape_cycle_records[-window:] if window > 0 else []
        metrics["recent"] = len(recent_cycles)
        recent_successes = [rec for rec in recent_cycles if rec.get("success")]
        metrics["recent_successes"] = len(recent_successes)
        metrics["recent_failures"] = len(recent_cycles) - metrics["recent_successes"]
        metrics["first_step_successes_recent"] = sum(
            1 for rec in recent_successes if rec.get("first_step_significant")
        )

        failure_window_cycles = (
            self.escape_cycle_records[-self.escape_failure_window :]
            if self.escape_failure_window > 0
            else []
        )
        metrics["failure_window_count"] = len(failure_window_cycles)
        metrics["failures_in_window"] = sum(
            1 for rec in failure_window_cycles if not rec.get("success")
        )

        success_window_cycles = (
            self.escape_cycle_records[-self.escape_success_window :]
            if self.escape_success_window > 0
            else []
        )
        metrics["success_window_count"] = len(success_window_cycles)
        metrics["successes_window"] = sum(
            1 for rec in success_window_cycles if rec.get("success")
        )
        metrics["first_step_successes_window"] = sum(
            1
            for rec in success_window_cycles
            if rec.get("success") and rec.get("first_step_significant")
        )

        if recent_cycles:
            durations = [rec.get("duration") for rec in recent_cycles if rec.get("duration") is not None]
            if durations:
                metrics["avg_duration_recent"] = sum(durations) / len(durations)

        if active_record:
            metrics["active_steps"] = active_record.get("steps", 0)
            metrics["active_llm_attempts"] = active_record.get("llm_attempts", 0)

        return metrics

    def _stagnation_tolerance(self, global_scale: float) -> float:
        reference = max(global_scale, self.reward_distance_ref)
        return max(self.stagnation_min_tol, self.stagnation_tol_factor * reference)

    def _restart_escape_cycle(self) -> None:
        if self.escape_cycle_active and self.escape_cycle_needs_prompt:
            return
        if self.escape_cycle_active:
            self._finalize_escape_cycle_record(success=False, reason="restart")
        self.escape_cycle_active = True
        self.escape_cycle_needs_prompt = True
        self.escape_cycle_id += 1
        self.escape_local_steps = 0
        self.escape_local_best_distance = math.inf
        self.stagnation_steps = max(self.stagnation_steps, self.stagnation_patience)
        self.stagnation_base_active = self.stagnation_steps >= self.stagnation_patience
        self._start_escape_cycle_record()
        self._refresh_stagnation_flag()

    def _complete_escape_cycle(self, *, success: bool) -> None:
        self.escape_cycle_active = False
        self.escape_cycle_needs_prompt = False
        self.escape_local_steps = 0
        self.escape_local_best_distance = math.inf
        if success:
            self.stagnation_steps = 0
            self.stagnation_force_random = False
            self.stagnation_base_active = False
        self._finalize_escape_cycle_record(success=success, reason="success" if success else "closed")
        self._refresh_stagnation_flag()

    def _register_progress(
        self,
        distance: float,
        tolerance: float,
        arm_label: str | None,
        previous_global_best: float,
    ) -> None:
        global_improved = distance + tolerance < previous_global_best
        is_llm = self._is_llm_label(arm_label)

        llm_improved = False
        if is_llm:
            llm_improved = distance + tolerance < self.stagnation_llm_best_distance
            if llm_improved:
                self.stagnation_llm_best_distance = distance

        if global_improved and not llm_improved:
            # Sync LLM baseline to the new global minimum when another arm finds it.
            self.stagnation_llm_best_distance = min(
                distance,
                self.stagnation_llm_best_distance,
            )

        if llm_improved or global_improved:
            self.stagnation_steps = 0
            self.stagnation_force_random = False
            if self.escape_cycle_active:
                self._complete_escape_cycle(success=True)
        elif is_llm:
            self.stagnation_steps += 1
            if self.escape_cycle_active and not self.escape_cycle_needs_prompt:
                self.escape_local_steps += 1
                if distance < self.escape_local_best_distance:
                    self.escape_local_best_distance = distance
                if self.escape_local_steps >= self.escape_local_patience:
                    self._restart_escape_cycle()

        active = self.stagnation_steps >= self.stagnation_patience
        self.stagnation_base_active = active
        if active:
            if not self.escape_cycle_active:
                self._restart_escape_cycle()
        elif self.escape_cycle_active and not self.escape_cycle_needs_prompt:
            self._complete_escape_cycle(success=True)

        if self.stagnation_force_random_enabled:
            if self.escape_cycle_active and self.escape_cycle_needs_prompt:
                self.stagnation_force_random = True
            elif not self.stagnation_base_active:
                self.stagnation_force_random = False

        self._refresh_stagnation_flag()

    def _refresh_stagnation_flag(self) -> None:
        self.stagnation_active_flag = bool(self.stagnation_base_active)

    @staticmethod
    def _is_llm_label(label: str | None) -> bool:
        if label is None:
            return False
        return label.lower() == "llm_as_generator"

    def _update_lineage_plateau_guard(self, owner, step_result: dict, robustness: float) -> None:
        if not self.lineage_plateau_enabled or self.lineage_plateau_limit <= 0:
            return
        signature = self._extract_lineage_signature(step_result)
        if signature is None:
            return

        key, last_value = signature
        current_step = self.step_count
        record = self.lineage_plateau_records.get(key)

        if record is None:
            self.lineage_plateau_records[key] = {
                "best": float(robustness),
                "counter": 0,
                "last_step": current_step,
                "last_value": last_value,
                "cooldown_until": None,
            }
            return

        cooldown_until = record.get("cooldown_until")
        if cooldown_until is not None and current_step <= cooldown_until:
            if robustness < record.get("best", math.inf):
                record["best"] = float(robustness)
            record["last_step"] = current_step
            record["last_value"] = last_value
            return

        last_step = record.get("last_step")
        if last_step is None or current_step - last_step > 1:
            record["counter"] = 0

        best_value = record.get("best", math.inf)
        improvement = best_value - robustness
        if improvement >= self.lineage_plateau_delta:
            record["best"] = float(robustness)
            record["counter"] = 0
        else:
            record["counter"] = record.get("counter", 0) + 1

        record["last_step"] = current_step
        record["last_value"] = last_value

        if record.get("counter", 0) >= self.lineage_plateau_limit:
            self._mark_lineage_plateau_stagnating(owner, key, record, robustness)

    def _mark_lineage_plateau_stagnating(self, owner, key, record, robustness: float) -> None:
        if getattr(owner, "exp3_lineage_plateau_events", None) is None:
            owner.exp3_lineage_plateau_events = []
        owner.exp3_lineage_plateau_events.append(
            {
                "step": self.step_count,
                "signature": key,
                "best": record.get("best"),
                "last": float(robustness),
                "limit": self.lineage_plateau_limit,
                "delta": self.lineage_plateau_delta,
            }
        )

        if getattr(owner, "debug_exp3", False):
            logging.debug(
                "[EXP3] lineage plateau guard triggered for %s at step %s (best=%.6f, last=%.6f)",
                key,
                self.step_count,
                record.get("best", math.inf),
                float(robustness),
            )

        record["counter"] = 0
        cooldown_steps = max(0, int(self.lineage_plateau_cooldown_steps))
        record["cooldown_until"] = self.step_count + cooldown_steps if cooldown_steps > 0 else None
        record["best"] = min(record.get("best", math.inf), float(robustness))
        self.stagnation_steps = max(self.stagnation_steps, self.stagnation_patience)
        self._restart_escape_cycle()

    def _extract_lineage_signature(self, step_result: dict) -> tuple | None:
        if not isinstance(step_result, dict):
            return None

        generator_label = step_result.get("generator")
        if generator_label and not self._is_llm_label(generator_label):
            return None

        ref_values = None
        for key in ("REF", "ref"):
            if key in step_result:
                ref_values = step_result[key]
                break

        if ref_values is None:
            inputs = step_result.get("inputs")
            if isinstance(inputs, dict):
                for key in ("REF", "ref"):
                    if key in inputs:
                        ref_values = inputs[key]
                        break
            elif isinstance(inputs, str):
                try:
                    parsed_inputs = ast.literal_eval(inputs)
                except (ValueError, SyntaxError):
                    parsed_inputs = None
                if isinstance(parsed_inputs, dict):
                    for key in ("REF", "ref"):
                        if key in parsed_inputs:
                            ref_values = parsed_inputs[key]
                            break

        if ref_values is None:
            return None

        if isinstance(ref_values, (list, tuple)):
            raw_values = list(ref_values)
        else:
            try:
                raw_values = list(ref_values)
            except TypeError:
                return None

        float_values: list[float] = []
        for value in raw_values:
            try:
                float_values.append(float(value))
            except (TypeError, ValueError):
                return None

        if len(float_values) < 2:
            return None

        precision = max(0, int(self.lineage_plateau_precision))
        base_signature = tuple(round(val, precision) for val in float_values[:-1])
        key = ("REF", len(float_values), base_signature)
        last_value = float_values[-1]
        return key, last_value

    def _stagnation_active(self) -> bool:
        return self.stagnation_active_flag

    def stagnation_state(self) -> dict:
        return {
            "steps": self.stagnation_steps,
            "patience": self.stagnation_patience,
            "active": self.stagnation_active_flag,
            "tolerance": self.stagnation_last_tolerance,
            "reward_distance_ref": self.reward_distance_ref,
            "tolerance_floor": self.stagnation_min_tol,
            "escape_cycle_active": self.escape_cycle_active,
            "escape_cycle_needs_prompt": self.escape_cycle_needs_prompt,
            "escape_cycle_id": self.escape_cycle_id,
            "escape_local_steps": self.escape_local_steps,
            "escape_local_patience": self.escape_local_patience,
            "base_active": self.stagnation_base_active,
        }

    def _shrink_target(self, owner) -> float:
        if not self.auto_shrink_target:
            return self.window_shrink_target

        if not self.distance_history:
            return max(self.reward_distance_ref, 1e-4)

        slice_len = max(10, len(self.distance_history) // 2)
        history = self.distance_history[-slice_len:]
        if len(history) < 3:
            return max(self.reward_distance_ref, 1e-4)

        try:
            quartiles = statistics.quantiles(history, n=4, method="inclusive")
            q1, q3 = quartiles[0], quartiles[2]
            scale = max(q3 - q1, 0.0)
        except (statistics.StatisticsError, ValueError):
            scale = 0.0

        if scale <= 0.0 or not math.isfinite(scale):
            try:
                scale = statistics.stdev(history)
            except statistics.StatisticsError:
                scale = 0.0

        fallback = max(self.reward_distance_ref, 1e-4)
        if not math.isfinite(scale) or scale <= 0.0:
            return fallback

        cap_attr = getattr(owner, "exp3_window_shrink_cap", 0.5)
        try:
            cap = float(cap_attr)
        except (TypeError, ValueError):
            cap = 0.5
        cap = max(fallback, cap)
        return min(max(scale, fallback), cap)

    def _maybe_emit_suggestions(self, owner, _latest_distance: float | None) -> None:
        if self.suggestion_interval is None:
            return
        if self.step_count % self.suggestion_interval != 0:
            return

        metrics = self._collect_suggestion_metrics(owner)
        suggestions = self._build_suggestions(owner, metrics)

        payload = {
            "step": self.step_count,
            "metrics": metrics,
            "suggestions": suggestions,
        }

        if getattr(owner, "exp3_parameter_suggestions", None) is None:
            owner.exp3_parameter_suggestions = []
        owner.exp3_parameter_suggestions.append(payload)

        payload_json = json.dumps(payload, sort_keys=True)

        suggestion_path = self._suggestion_file_path(owner)
        if suggestion_path is not None:
            try:
                os.makedirs(os.path.dirname(suggestion_path), exist_ok=True)
                with open(suggestion_path, "a", encoding="utf-8") as handle:
                    handle.write(payload_json)
                    handle.write("\n")
            except OSError:
                pass

        self._apply_suggestions(owner, suggestions)

    def _suggestion_file_path(self, owner) -> Optional[str]:
        cached = getattr(owner, "exp3_suggestion_file", None)
        if cached:
            return cached

        run_path = None
        try:
            generator = getattr(owner, "llm_generator", None)
            client = getattr(generator, "client", None) if generator else None
            parameters = getattr(client, "parameters", None) if client else None
            if parameters is not None:
                run_path = parameters.get("log_jsonl_path")
        except AttributeError:
            run_path = None

        if not run_path:
            return None

        base_dir = os.path.dirname(run_path)
        if not base_dir:
            return None

        suggestion_path = os.path.join(base_dir, "exp3_suggestions.jsonl")
        setattr(owner, "exp3_suggestion_file", suggestion_path)
        return suggestion_path

    def _apply_suggestions(self, owner, suggestions: list[dict]) -> None:
        if not suggestions:
            return

        threshold = self.auto_patch_threshold
        override = getattr(owner, "exp3_auto_patch_threshold", None)
        if override is not None:
            try:
                threshold = float(override)
            except (TypeError, ValueError):
                threshold = self.auto_patch_threshold
        threshold = max(0.0, threshold)

        handlers = {
            "exp3_reward_distance_ref": self._apply_reward_distance_ref,
            "exp3_stagnation_tol_factor": self._apply_stagnation_tol_factor,
            "exp3_epsilon": self._apply_epsilon_value,
            "exp3_gamma": self._apply_gamma_value,
            "exp3_stagnation_patience": self._apply_stagnation_patience,
            "exp3_escape_local_patience": self._apply_escape_local_patience,
        }

        for suggestion in suggestions:
            parameter = suggestion.get("parameter")
            handler = handlers.get(parameter)
            if handler is None:
                continue

            suggested = suggestion.get("suggested")
            current_reported = suggestion.get("current")
            if suggested is None:
                continue

            try:
                target_val = float(suggested)
            except (TypeError, ValueError):
                continue

            # prefer owner attribute if available, otherwise fall back to reported current
            current_val = getattr(owner, parameter, current_reported)
            if current_val is None:
                current_val = current_reported

            try:
                current_val = float(current_val)
            except (TypeError, ValueError):
                continue

            denom = max(abs(current_val), 1e-12)
            if abs(target_val - current_val) / denom <= threshold:
                continue

            handler(owner, target_val)
            try:
                logging.info(
                    "EXP3 auto-patched %s: %.6g -> %.6g (threshold %.3g)",
                    parameter,
                    current_val,
                    target_val,
                    threshold,
                )
            except Exception:  # pylint: disable=broad-except
                pass

    def _apply_reward_distance_ref(self, owner, value: float) -> None:
        value = max(float(value), 1e-9)
        # Avoid expanding the reference scale far beyond the best observed distance.
        if math.isfinite(self.global_best_distance) and value > 10 * self.global_best_distance:
            return
        setattr(owner, "exp3_reward_distance_ref", value)
        self.reward_distance_ref = value

    def _apply_stagnation_tol_factor(self, owner, value: float) -> None:
        value = max(float(value), 0.0)
        # Cap the tolerance factor so MCP cannot inflate the progress window excessively.
        value = min(value, 0.01)
        setattr(owner, "exp3_stagnation_tol_factor", value)
        self.stagnation_tol_factor = value

    def _apply_epsilon_value(self, owner, value: float) -> None:
        value = max(0.0, min(float(value), 1.0))
        setattr(owner, "exp3_epsilon", value)
        self.epsilon = value

    def _apply_gamma_value(self, owner, value: float) -> None:
        value = max(0.0, min(float(value), 1.0))
        setattr(owner, "exp3_gamma", value)
        self.gamma = value

    def _apply_stagnation_patience(self, owner, value: float) -> None:
        try:
            candidate = int(round(float(value)))
        except (TypeError, ValueError):
            return
        clamped = max(
            self.stagnation_patience_min,
            min(candidate, self.stagnation_patience_max),
        )
        setattr(owner, "exp3_stagnation_patience", clamped)
        self.stagnation_patience = clamped
        if self.escape_local_patience > clamped:
            adjusted_local = max(
                self.escape_local_patience_min,
                min(clamped, self.escape_local_patience_max),
            )
            self.escape_local_patience = adjusted_local
            setattr(owner, "exp3_escape_local_patience", adjusted_local)

    def _apply_escape_local_patience(self, owner, value: float) -> None:
        try:
            candidate = int(round(float(value)))
        except (TypeError, ValueError):
            return
        max_allowed = min(self.escape_local_patience_max, self.stagnation_patience)
        clamped = max(self.escape_local_patience_min, min(candidate, max_allowed))
        setattr(owner, "exp3_escape_local_patience", clamped)
        self.escape_local_patience = clamped

    def _collect_suggestion_metrics(self, owner) -> dict:
        history = self.distance_history
        samples = len(history)
        full_median, full_iqr = self._median_and_iqr(history)
        if self.suggestion_interval is None:
            recent_history = []
        else:
            recent_window = max(self.suggestion_interval, 20)
            recent_history = history[-recent_window:]
        recent_median, recent_iqr = self._median_and_iqr(recent_history)

        probabilities = self._compute_probabilities(owner)
        weight_sum = sum(self.weights) if self.weights else 0.0
        normalized = []
        if weight_sum > 0.0:
            normalized = [w / weight_sum for w in self.weights]
        entropy = None
        if normalized:
            entropy = -sum(p * math.log(p) for p in normalized if p > 0.0)

        stats_snapshot = {}
        if self.arm_stats and self.arm_names:
            for label, stat in zip(self.arm_names, self.arm_stats):
                stats_snapshot[label] = {
                    "best": self._finite_or_none(stat.get("best")),
                    "mean": self._finite_or_none(stat.get("mean")),
                    "last": self._finite_or_none(stat.get("last")),
                    "count": stat.get("count"),
                }

        probability_map = {}
        if self.arm_names:
            for label, prob in zip(self.arm_names, probabilities):
                probability_map[label] = prob

        metrics = {
            "distance": {
                "samples": samples,
                "median_full": self._finite_or_none(full_median),
                "iqr_full": self._finite_or_none(full_iqr),
                "median_recent": self._finite_or_none(recent_median),
                "iqr_recent": self._finite_or_none(recent_iqr),
            },
            "weights": {
                "probabilities": probability_map,
                "entropy": self._finite_or_none(entropy),
            },
            "stagnation": {
                "steps": self.stagnation_steps,
                "active": self.stagnation_active_flag,
            },
            "global_best_distance": self._finite_or_none(self.global_best_distance),
            "epsilon_effective": self.effective_epsilon(owner),
            "gamma": self.gamma,
            "eta": self.eta,
            "reward_distance_ref": self.reward_distance_ref,
            "stagnation_tol_factor": self.stagnation_tol_factor,
            "stagnation_min_tol": self.stagnation_min_tol,
            "epsilon": self.epsilon,
            "weight_decay": float(getattr(owner, "exp3_weight_decay", 1.0)),
            "arm_stats": stats_snapshot,
        }

        escape_metrics = self._escape_cycle_metrics()
        if escape_metrics:
            metrics["escape_cycles"] = escape_metrics

        return metrics

    def _build_suggestions(self, owner, metrics: dict) -> list[dict]:
        suggestions: list[dict] = []

        median_full = metrics["distance"].get("median_full")
        if median_full is not None:
            target_ref = max(1e-4, median_full)
            current_ref = self.reward_distance_ref
            if current_ref <= 0.0 or abs(target_ref - current_ref) / max(current_ref, 1e-12) > 0.2:
                suggestions.append(
                    {
                        "parameter": "exp3_reward_distance_ref",
                        "current": current_ref,
                        "suggested": target_ref,
                        "reason": "Median robustness distance drift",
                    }
                )

        iqr_full = metrics["distance"].get("iqr_full")
        reference_scale = max(self._global_scale(), self.reward_distance_ref, 1e-9)
        if iqr_full is not None and reference_scale > 0.0:
            target_tol = max(self.stagnation_min_tol, 0.5 * iqr_full)
            target_factor = target_tol / reference_scale
            current_factor = self.stagnation_tol_factor
            if abs(target_factor - current_factor) / max(current_factor, 1e-12) > 0.2:
                suggestions.append(
                    {
                        "parameter": "exp3_stagnation_tol_factor",
                        "current": current_factor,
                        "suggested": target_factor,
                        "reason": "Align tolerance with IQR",
                    }
                )

        probabilities = metrics["weights"].get("probabilities", {})
        stats_snapshot = metrics.get("arm_stats", {})
        try:
            idx_random = self.arm_names.index("RandomGenerator")
            idx_llm = self.arm_names.index("LLM_as_Generator")
        except ValueError:
            idx_random = idx_llm = None

        if idx_random is not None and idx_llm is not None:
            prob_random = probabilities.get("RandomGenerator")
            prob_llm = probabilities.get("LLM_as_Generator")
            best_random = stats_snapshot.get("RandomGenerator", {}).get("best")
            best_llm = stats_snapshot.get("LLM_as_Generator", {}).get("best")

            if (
                prob_random is not None
                and prob_llm is not None
                and best_random is not None
                and best_llm is not None
            ):
                if best_llm < best_random * 0.99 and prob_llm < prob_random - 0.05:
                    suggested_eps = max(0.01, self.epsilon * 0.8)
                    suggestions.append(
                        {
                            "parameter": "exp3_epsilon",
                            "current": self.epsilon,
                            "suggested": suggested_eps,
                            "reason": "LLM outperforming but under-selected",
                        }
                    )
                elif best_random < best_llm * 0.99 and prob_random < prob_llm - 0.05:
                    suggested_eps = min(1.0, self.epsilon * 1.2)
                    suggestions.append(
                        {
                            "parameter": "exp3_epsilon",
                            "current": self.epsilon,
                            "suggested": suggested_eps,
                            "reason": "Random arm leading, boost exploration",
                        }
                    )

        entropy = metrics["weights"].get("entropy")
        if entropy is not None and self.arm_count > 1:
            entropy_ratio = entropy / math.log(self.arm_count)
            if entropy_ratio < 0.3 and self.stagnation_active_flag:
                suggested_gamma = min(1.0, self.gamma + 0.05)
                suggestions.append(
                    {
                        "parameter": "exp3_gamma",
                        "current": self.gamma,
                        "suggested": suggested_gamma,
                        "reason": "Weights collapsed during stagnation",
                    }
                )

        escape_metrics = metrics.get("escape_cycles", {}) or {}
        if escape_metrics:
            consecutive_failures = escape_metrics.get("consecutive_failures", 0)
            failures_in_window = escape_metrics.get("failures_in_window", 0)
            failure_window = max(1, self.escape_failure_window)
            if (
                consecutive_failures >= failure_window
                or failures_in_window >= failure_window
            ):
                current_patience = self.stagnation_patience
                if current_patience < self.stagnation_patience_max:
                    increment = max(1, int(round(current_patience * 0.25)))
                    target_patience = min(
                        self.stagnation_patience_max,
                        current_patience + increment,
                    )
                    if target_patience > current_patience:
                        suggestions.append(
                            {
                                "parameter": "exp3_stagnation_patience",
                                "current": current_patience,
                                "suggested": target_patience,
                                "reason": (
                                    f"{failures_in_window} recent escape cycles closed without improvement"
                                ),
                            }
                        )

            successes_window = escape_metrics.get("successes_window", 0)
            first_step_successes = escape_metrics.get("first_step_successes_window", 0)
            if (
                successes_window >= self.escape_success_threshold
                and first_step_successes >= self.escape_success_threshold
                and self.escape_local_patience > self.escape_local_patience_min
            ):
                suggested_local = max(
                    self.escape_local_patience_min,
                    self.escape_local_patience - 1,
                )
                if suggested_local < self.escape_local_patience:
                    suggestions.append(
                        {
                            "parameter": "exp3_escape_local_patience",
                            "current": self.escape_local_patience,
                            "suggested": suggested_local,
                            "reason": (
                                "Escape cycles resolve on first step; tightening local patience"
                            ),
                        }
                    )

        return suggestions

    @staticmethod
    def _median_and_iqr(values: list[float]) -> tuple[float | None, float | None]:
        if not values:
            return None, None
        median = statistics.median(values)
        iqr = None
        if len(values) >= 4:
            try:
                quartiles = statistics.quantiles(values, n=4, method="inclusive")
                iqr = quartiles[2] - quartiles[0]
            except (statistics.StatisticsError, ValueError):
                iqr = None
        return float(median), (float(iqr) if iqr is not None else None)

    @staticmethod
    def _finite_or_none(value):
        if value is None:
            return None
        try:
            return float(value) if math.isfinite(float(value)) else None
        except (TypeError, ValueError):
            return None

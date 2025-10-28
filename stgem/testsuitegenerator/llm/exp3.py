import math
import random
import statistics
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
        self.last_distance_per_arm = None
        self.auto_shrink_target = False
        self.distance_history = []
        self.reward_distance_ref = 0.02
        self.distance_history_limit = 100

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
        self.last_distance_per_arm = [None for _ in range(arm_count)]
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

        self.distance_history = []

    def select_generator(self, owner, random_generator, llm_generator):
        if self.weights is None or self.arm_names is None:
            raise RuntimeError("EXP3 state not initialised before selection.")

        probabilities = self._compute_probabilities(owner)
        rng = get_selector_rng(owner.rng)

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
        return generator, choosing_reason

    def effective_epsilon(self, owner) -> float:
        base = float(self.epsilon)
        shrink_target = self._shrink_target(owner)
        if shrink_target is None:
            return base
        eps_min_close = float(getattr(owner, "exp3_epsilon_min_close", 0.01))
        distance = max(float(owner.min_robustness) - float(owner.robustness_threshold), 0.0)
        return min(base, eps_min_close) if distance < shrink_target else base

    def compute_reward(self, owner, step_result: dict) -> float | None:
        if self.last_selected_index is None:
            return None

        robustness_value = step_result.get("robustness")
        if robustness_value is None:
            return None

        robustness = float(robustness_value)
        tau = float(owner.robustness_threshold)
        D = max(1e-9, 1.0 - tau)
        distance = max(robustness - tau, 0.0)

        prev_distance = None
        if self.last_distance_per_arm is not None:
            prev_distance = self.last_distance_per_arm[self.last_selected_index]
            self.last_distance_per_arm[self.last_selected_index] = distance

        if prev_distance is None:
            base = 1.0 - (distance / D)
        else:
            delta = prev_distance - distance
            baseline = max(prev_distance, self.reward_distance_ref, 1e-9)
            normalized = delta / baseline
            base = max(0.0, min(1.0, normalized))

        if math.isfinite(distance):
            self.distance_history.append(distance)
            if len(self.distance_history) > self.distance_history_limit:
                self.distance_history = self.distance_history[-self.distance_history_limit:]
        return self._adjust_reward(owner, self.last_selected_index, base)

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

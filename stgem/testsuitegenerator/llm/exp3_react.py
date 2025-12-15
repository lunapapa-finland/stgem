"""Simple EXP3 selector for the ReAct refactor."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, Iterable, List


class Exp3SelectorReact:
    """Minimal EXP3 implementation supporting one or two arms."""

    def __init__(
        self,
        arms: Iterable[str],
        *,
        gamma: float,
        learning_rate: float,
        reward_clip: List[float],
        seed: int,
        mode: str = "advantage",
        baseline_decay: float = 0.1,
        prior_distribution: Dict[str, float] | None = None,
        prior_strength: float = 0.0,
    ) -> None:
        arm_list = list(arms) or ["UNIFORM"]
        self.arms = arm_list
        self.gamma = max(0.0, min(1.0, gamma))
        self.learning_rate = max(1e-6, learning_rate)
        self.reward_clip = reward_clip if reward_clip else [0.0, 1.0]
        self.rng = random.Random(seed)
        self.weights: Dict[str, float] = {arm: 1.0 for arm in self.arms}
        self.last_probs: Dict[str, float] = {arm: 1.0 / len(self.arms) for arm in self.arms}
        self.last_selected: str | None = None
        self.mode = mode.lower() if isinstance(mode, str) else "advantage"
        self.baseline_decay = max(1e-6, min(1.0, float(baseline_decay)))
        self._baselines: Dict[str, float] = {}
        self._global_best_reward: float | None = None
        self.prior_strength = max(0.0, min(1.0, float(prior_strength)))
        self._prior_distribution = self._sanitize_prior(prior_distribution)

    def select_arm(self) -> str:
        probs = self._compute_probabilities()
        roll = self.rng.random()
        cumulative = 0.0
        for arm, prob in probs.items():
            cumulative += prob
            if roll <= cumulative:
                self.last_selected = arm
                self.last_probs = probs
                return arm
        # fallback because of float precision
        arm = self.arms[-1]
        self.last_selected = arm
        self.last_probs = probs
        return arm

    def update(self, arm: str, reward: float) -> None:
        if arm not in self.weights:
            return
        low, high = self.reward_clip if len(self.reward_clip) == 2 else (0.0, 1.0)
        clipped_reward = max(low, min(high, reward))
        prob = max(1e-6, self.last_probs.get(arm, 1.0 / len(self.arms)))
        if self.mode == "advantage":
            baseline = self._baselines.get(arm, clipped_reward)
            # Treat advantage as delta from baseline; clamp to keep exponent stable.
            advantage = clipped_reward - baseline
            advantage = max(-1.0, min(1.0, advantage))
            growth = math.exp(self.learning_rate * advantage / prob)
            self.weights[arm] *= growth
            updated_baseline = (1.0 - self.baseline_decay) * baseline + self.baseline_decay * clipped_reward
            self._baselines[arm] = updated_baseline
        elif self.mode == "best":
            previous_best = self._global_best_reward
            if previous_best is None:
                previous_best = clipped_reward
            advantage = clipped_reward - previous_best
            if abs(advantage) < 1e-6:
                advantage = 0.0
            advantage = max(-1.0, min(1.0, advantage))
            growth = math.exp(self.learning_rate * advantage / prob)
            self.weights[arm] *= growth

            if self._global_best_reward is None or clipped_reward > self._global_best_reward:
                self._global_best_reward = clipped_reward

            global_baseline = self._global_best_reward if self._global_best_reward is not None else previous_best
            for label in self.arms:
                # Mirror the run-wide best reward so telemetry spells out the threshold every arm must beat.
                self._baselines[label] = global_baseline
        else:
            growth = math.exp(self.learning_rate * clipped_reward / prob)
            self.weights[arm] *= growth

    def _compute_probabilities(self) -> Dict[str, float]:
        total_weight = sum(self.weights.values())
        if total_weight <= 0:
            total_weight = len(self.arms)
            self.weights = {arm: 1.0 for arm in self.arms}
        probs: Dict[str, float] = {}
        for arm, weight in self.weights.items():
            exploit = (1 - self.gamma) * (weight / total_weight)
            explore = self.gamma / len(self.arms)
            probs[arm] = exploit + explore

        if self._prior_distribution and self.prior_strength > 0.0:
            strength = self.prior_strength
            for arm in probs:
                prior_value = self._prior_distribution.get(arm, 0.0)
                probs[arm] = (1.0 - strength) * probs[arm] + strength * prior_value

            total = sum(probs.values())
            if total > 0:
                probs = {arm: value / total for arm, value in probs.items()}
        return probs

    def snapshot(self) -> Dict[str, Any]:
        """Return the latest internal state for telemetry logging."""

        return {
            "arms": list(self.arms),
            "weights": dict(self.weights),
            "last_probs": dict(self.last_probs),
            "last_selected": self.last_selected,
            "mode": self.mode,
            "baselines": dict(self._baselines),
            "global_best_reward": self._global_best_reward,
            "prior_strength": self.prior_strength,
            "prior_distribution": dict(self._prior_distribution) if self._prior_distribution else None,
        }

    def _sanitize_prior(self, prior: Dict[str, float] | None) -> Dict[str, float] | None:
        if not prior:
            return None
        total = 0.0
        sanitized: Dict[str, float] = {}
        for arm, value in prior.items():
            if arm not in self.arms:
                continue
            try:
                weight = float(value)
            except (TypeError, ValueError):
                continue
            if weight <= 0.0 or not math.isfinite(weight):
                continue
            sanitized[arm] = weight
            total += weight
        if not sanitized or total <= 0.0:
            return None
        return {arm: weight / total for arm, weight in sanitized.items()}
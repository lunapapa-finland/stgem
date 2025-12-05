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
        return probs

    def snapshot(self) -> Dict[str, Any]:
        """Return the latest internal state for telemetry logging."""

        return {
            "arms": list(self.arms),
            "weights": dict(self.weights),
            "last_probs": dict(self.last_probs),
            "last_selected": self.last_selected,
        }
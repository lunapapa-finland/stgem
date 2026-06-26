"""Scheduler policy for LLM vs stochastic proposal selection."""

from __future__ import annotations

import math
import random
from typing import Any


class Scheduler:
    def __init__(
        self,
        *,
        initial_weights: dict[str, Any],
        q_min: float,
        eta: float,
    ) -> None:
        self.weights = dict(initial_weights or {"LLM": 1.0, "Stochastic": 1.0})
        self.q_min = float(q_min)
        self.eta = float(eta)
        self.q_l = float(self.compute_q_l())

    def compute_q_l(self) -> float:
        w_l = float(self.weights.get("LLM", 1.0))
        w_s = float(self.weights.get("Stochastic", 1.0))
        if w_l + w_s <= 0:
            return float(self.q_min)
        return float(self.q_min + (1 - self.q_min) * (w_l / (w_l + w_s)))

    def choose(self, rng: random.Random) -> tuple[str, float]:
        draw = rng.random()
        proposer = "LLM" if draw <= self.q_l else "Stochastic"
        return proposer, draw

    def update(self, proposer: str, reward: float) -> None:
        prev = float(self.weights.get(proposer, 1.0))
        self.weights[proposer] = prev * math.exp(self.eta * reward)
        self.q_l = float(self.compute_q_l())


__all__ = ["Scheduler"]

"""Run-level statistics for the ReAct refactor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping


def _default_counter() -> Dict[str, int]:
    return {"UNIFORM": 0, "LLM": 0}


@dataclass
class ReActRunStats:
    """Accumulates per-run counters for budgeting and retry analysis."""

    budget: int | None = None
    reasoner_attempts: int = 0
    reasoner_failures: int = 0
    generator_attempts: Dict[str, int] = field(default_factory=_default_counter)
    generator_failures: Dict[str, int] = field(default_factory=_default_counter)
    generator_successes: Dict[str, int] = field(default_factory=_default_counter)
    sut_calls: int = 0
    monitor_calls: int = 0
    observer_calls: int = 0
    llm_calls: int = 0
    llm_failures: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_cache_read: int = 0
    llm_cache_write: int = 0
    llm_cost_usd: float = 0.0

    def _bump(self, bucket: Dict[str, int], name: str, amount: int = 1) -> None:
        key = name.upper()
        bucket[key] = bucket.get(key, 0) + amount

    def note_reasoner_attempt(self) -> None:
        self.reasoner_attempts += 1

    def note_reasoner_failure(self) -> None:
        self.reasoner_failures += 1

    def note_generator_attempt(self, name: str) -> None:
        self._bump(self.generator_attempts, name)

    def note_generator_failure(self, name: str) -> None:
        self._bump(self.generator_failures, name)

    def note_generator_success(self, name: str) -> None:
        self._bump(self.generator_successes, name)

    def note_sut_call(self, count: int = 1) -> None:
        self.sut_calls += max(0, int(count))

    def note_monitor_call(self, count: int = 1) -> None:
        self.monitor_calls += max(0, int(count))

    def note_observer_call(self) -> None:
        self.observer_calls += 1

    def update_llm_totals(self, totals: Mapping[str, Any]) -> None:
        self.llm_calls = int(totals.get("calls", self.llm_calls))
        self.llm_failures = int(totals.get("failures", self.llm_failures))
        self.llm_input_tokens = int(totals.get("input_tokens", self.llm_input_tokens))
        self.llm_output_tokens = int(totals.get("output_tokens", self.llm_output_tokens))
        self.llm_cache_read = int(totals.get("cache_read", self.llm_cache_read))
        self.llm_cache_write = int(totals.get("cache_write", self.llm_cache_write))
        try:
            self.llm_cost_usd = float(totals.get("cost_usd", self.llm_cost_usd))
        except (TypeError, ValueError):  # pragma: no cover - defensive fallback
            pass

    def total_generator_attempts(self) -> int:
        return sum(self.generator_attempts.values())

    def total_generator_failures(self) -> int:
        return sum(self.generator_failures.values())

    def total_generator_successes(self) -> int:
        return sum(self.generator_successes.values())

    def as_row(
        self,
        *,
        run_id: str | None,
        method_id: str | None,
        executed_steps: int,
    ) -> Dict[str, Any]:
        return {
            "run_id": run_id or "",
            "method_id": method_id or "",
            "budget": self.budget,
            "executed_steps": executed_steps,
            "reasoner_attempts": self.reasoner_attempts,
            "reasoner_failures": self.reasoner_failures,
            "generator_total_attempts": self.total_generator_attempts(),
            "generator_total_failures": self.total_generator_failures(),
            "generator_total_successes": self.total_generator_successes(),
            "generator_uniform_attempts": self.generator_attempts.get("UNIFORM", 0),
            "generator_uniform_failures": self.generator_failures.get("UNIFORM", 0),
            "generator_uniform_successes": self.generator_successes.get("UNIFORM", 0),
            "generator_llm_attempts": self.generator_attempts.get("LLM", 0),
            "generator_llm_failures": self.generator_failures.get("LLM", 0),
            "generator_llm_successes": self.generator_successes.get("LLM", 0),
            "sut_calls": self.sut_calls,
            "monitor_calls": self.monitor_calls,
            "observer_calls": self.observer_calls,
            "llm_total_calls": self.llm_calls,
            "llm_successful_calls": max(self.llm_calls - self.llm_failures, 0),
            "llm_failed_calls": self.llm_failures,
            "llm_input_tokens": self.llm_input_tokens,
            "llm_output_tokens": self.llm_output_tokens,
            "llm_cache_read": self.llm_cache_read,
            "llm_cache_write": self.llm_cache_write,
            "llm_cost_usd": round(self.llm_cost_usd, 6),
        }


__all__ = ["ReActRunStats"]

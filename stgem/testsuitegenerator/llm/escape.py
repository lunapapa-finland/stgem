"""Escape cycle state management for the EXP3 controller."""

from __future__ import annotations

import math
from typing import Any

from .constants import is_lineage_arm_label, is_random_arm_label


class EscapeCycleManager:
    """Encapsulate escape-cycle bookkeeping for the EXP3 controller."""

    _RECORD_LIMIT = 50

    def __init__(self) -> None:
        self.active: bool = False
        self.needs_prompt: bool = False
        self.cycle_id: int = 0
        self.local_steps: int = 0
        self.local_patience: int = 2
        self.local_patience_min: int = 1
        self.local_patience_max: int = 20
        self.local_best_distance: float = math.inf
        self.records: list[dict[str, Any]] = []
        self.current_record: dict[str, Any] | None = None
        self.failure_window: int = 3
        self.success_window: int = 3
        self.success_threshold: int = 2

    def configure(self, owner, *, stagnation_patience: int) -> None:
        """Load configuration from the owning generator and reset runtime state."""
        self.local_patience_min = max(1, int(getattr(owner, "exp3_escape_local_patience_min", 1)))
        default_escape_cap = max(stagnation_patience // 2, 3)
        self.local_patience_max = max(
            self.local_patience_min,
            int(getattr(owner, "exp3_escape_local_patience_max", default_escape_cap)),
        )

        patience_param = getattr(owner, "exp3_escape_local_patience", None)
        if patience_param is None:
            candidate = max(1, stagnation_patience // 3 or 1)
        else:
            candidate = max(1, int(patience_param))
        self.local_patience = max(
            self.local_patience_min,
            min(candidate, self.local_patience_max),
        )

        self.failure_window = max(1, int(getattr(owner, "exp3_escape_autotune_failure_window", 3)))
        self.success_window = max(1, int(getattr(owner, "exp3_escape_autotune_success_window", 3)))
        self.success_threshold = max(1, int(getattr(owner, "exp3_escape_autotune_success_threshold", 2)))

        self.cycle_id = 0
        self.records = []
        self.current_record = None
        self.reset_runtime_state()

    def reset_runtime_state(self) -> None:
        self.active = False
        self.needs_prompt = False
        self.local_steps = 0
        self.local_best_distance = math.inf
        self.current_record = None

    def mark_prompt_consumed(self) -> dict[str, Any] | None:
        if not self.active or not self.needs_prompt:
            return None
        snapshot = {
            "escape_cycle_needs_prompt": self.needs_prompt,
            "escape_local_steps": self.local_steps,
            "escape_local_best_distance": self.local_best_distance,
        }
        self.needs_prompt = False
        self.local_steps = 0
        self.local_best_distance = math.inf
        return snapshot

    def restore_prompt_needed(self) -> None:
        if self.active and not self.needs_prompt:
            self.needs_prompt = True

    def restore_prompt_state(self, snapshot: dict[str, Any] | None) -> None:
        if not snapshot:
            return
        self.needs_prompt = snapshot.get("escape_cycle_needs_prompt", self.needs_prompt)
        self.local_steps = snapshot.get("escape_local_steps", self.local_steps)
        self.local_best_distance = snapshot.get(
            "escape_local_best_distance", self.local_best_distance
        )

    def record_selection(
        self,
        *,
        label: str,
        reason: str,
        step_count: int,
        global_best_distance: float,
        last_tolerance: float | None,
    ) -> None:
        if not self.active:
            return
        self._ensure_record(
            step_count=step_count,
            global_best_distance=global_best_distance,
            last_tolerance=last_tolerance,
        )
        record = self.current_record
        if record is None:
            return
        if reason == "escape_cycle_prompt":
            record["prompt_requests"] = record.get("prompt_requests", 0) + 1

        if is_lineage_arm_label(label):
            record["llm_attempts"] = record.get("llm_attempts", 0) + 1
        elif is_random_arm_label(label):
            record["random_draws"] = record.get("random_draws", 0) + 1

    def record_observation(
        self,
        *,
        step_count: int,
        distance: float,
        tolerance: float,
        significant: bool,
    ) -> None:
        if not self.active:
            return
        self._ensure_record(step_count=step_count)
        record = self.current_record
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

    def start_cycle(
        self,
        *,
        step_count: int,
        global_best_distance: float,
        last_tolerance: float | None,
    ) -> bool:
        if self.active and self.needs_prompt:
            return False
        if self.active:
            self._finalize_record(step_count=step_count, success=False, reason="restart")
        self.active = True
        self.needs_prompt = True
        self.cycle_id += 1
        self.local_steps = 0
        self.local_best_distance = math.inf
        self._ensure_record(
            step_count=step_count,
            global_best_distance=global_best_distance,
            last_tolerance=last_tolerance,
            reset=True,
        )
        return True

    def complete_cycle(self, *, step_count: int, success: bool) -> None:
        if not self.active:
            return
        self.active = False
        self.needs_prompt = False
        self.local_steps = 0
        self.local_best_distance = math.inf
        reason = "success" if success else "closed"
        self._finalize_record(step_count=step_count, success=success, reason=reason)

    def increment_local_progress(self, distance: float) -> None:
        if not self.active or self.needs_prompt:
            return
        self.local_steps += 1
        if distance < self.local_best_distance:
            self.local_best_distance = distance

    def count_consecutive_failures(self) -> int:
        count = 0
        for record in reversed(self.records):
            if record.get("success"):
                break
            count += 1
        return count

    def metrics(self) -> dict[str, Any]:
        total_records = len(self.records)
        active_record = self.current_record or {}
        if total_records == 0 and not active_record:
            return {}

        metrics: dict[str, Any] = {
            "count": total_records,
            "active": self.active,
            "failure_window": self.failure_window,
            "success_window": self.success_window,
            "consecutive_failures": self.count_consecutive_failures(),
        }

        window = max(self.failure_window, self.success_window)
        recent_cycles = self.records[-window:] if window > 0 else []
        metrics["recent"] = len(recent_cycles)
        recent_successes = [rec for rec in recent_cycles if rec.get("success")]
        metrics["recent_successes"] = len(recent_successes)
        metrics["recent_failures"] = len(recent_cycles) - metrics["recent_successes"]
        metrics["first_step_successes_recent"] = sum(
            1 for rec in recent_successes if rec.get("first_step_significant")
        )

        failure_window_cycles = (
            self.records[-self.failure_window :]
            if self.failure_window > 0
            else []
        )
        metrics["failure_window_count"] = len(failure_window_cycles)
        metrics["failures_in_window"] = sum(
            1 for rec in failure_window_cycles if not rec.get("success")
        )

        success_window_cycles = (
            self.records[-self.success_window :]
            if self.success_window > 0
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
            durations = [
                rec.get("duration")
                for rec in recent_cycles
                if rec.get("duration") is not None
            ]
            if durations:
                metrics["avg_duration_recent"] = sum(durations) / len(durations)

        if active_record:
            metrics["active_steps"] = active_record.get("steps", 0)
            metrics["active_llm_attempts"] = active_record.get("llm_attempts", 0)

        return metrics

    def apply_local_patience(self, owner, value: float, *, stagnation_patience: int) -> None:
        try:
            candidate = int(round(float(value)))
        except (TypeError, ValueError):
            return
        max_allowed = min(self.local_patience_max, stagnation_patience)
        clamped = max(self.local_patience_min, min(candidate, max_allowed))
        setattr(owner, "exp3_escape_local_patience", clamped)
        self.local_patience = clamped

    def _ensure_record(
        self,
        *,
        step_count: int | None = None,
        global_best_distance: float | None = None,
        last_tolerance: float | None = None,
        reset: bool = False,
    ) -> None:
        if reset or self.current_record is None:
            self.current_record = {
                "id": self.cycle_id,
                "start_step": step_count,
                "start_global_best": global_best_distance,
                "start_tolerance": last_tolerance,
                "llm_attempts": 0,
                "random_draws": 0,
                "prompt_requests": 0,
                "steps": 0,
                "best_distance": math.inf,
                "best_step_offset": None,
                "first_step_significant": False,
                "significant_steps": 0,
            }
            return

        record = self.current_record
        if record is None:
            return
        if step_count is not None and record.get("start_step") is None:
            record["start_step"] = step_count
        if (
            global_best_distance is not None
            and record.get("start_global_best") is None
        ):
            record["start_global_best"] = global_best_distance
        if last_tolerance is not None and record.get("start_tolerance") is None:
            record["start_tolerance"] = last_tolerance

    def _finalize_record(self, *, step_count: int, success: bool, reason: str) -> None:
        record = self.current_record
        if not record:
            return
        record["end_step"] = step_count
        start_step = record.get("start_step", step_count)
        record["duration"] = max(0, step_count - start_step)
        record["success"] = bool(success)
        record["reason"] = reason
        record["completed"] = True
        best_distance = record.get("best_distance", math.inf)
        record["best_distance"] = self._finite_or_none(best_distance)
        baseline = record.get("start_global_best")
        if (
            record["best_distance"] is not None
            and baseline is not None
            and math.isfinite(baseline)
        ):
            record["best_delta"] = self._finite_or_none(baseline - best_distance)
        else:
            record["best_delta"] = None
        self.records.append(record)
        if len(self.records) > self._RECORD_LIMIT:
            self.records = self.records[-self._RECORD_LIMIT :]
        self.current_record = None

    @staticmethod
    def _finite_or_none(value):
        if value is None:
            return None
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        return numeric if math.isfinite(numeric) else None

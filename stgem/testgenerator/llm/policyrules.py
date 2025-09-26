from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Any, Optional
import re
import numpy as np


@dataclass
class PolicyRules:
    """
    Encapsulates domain/policy rules that couple inputs across time and by name.

    Goals:
    - Provide a single, independent place to define relationships (time smoothness,
      monotonicity, cross-feature couplings) that the policy updater and local sampler
      should respect.
    - Keep defaults conservative (no-op) so behavior is backwards compatible.

    Configuration keys (all optional):
    - group_by_prefix: bool (default True)
      If True, features that share an alphabetic prefix and differ only by trailing
      digits (e.g., x1..x5, throttle1..4) are treated as a time-ordered group.
    - max_step_change: float in [0, 2] (default None)
      In normalized units, maximum allowed change between consecutive elements in a group.
      If provided, candidates are repaired to satisfy |x[i]-x[i-1]| <= max_step_change.
        - monotonic: bool (default False)
            Whether to apply monotonic trend enforcement.
        - monotonic_trend: None | "increasing" | "decreasing"
            If set and monotonic is True, enforce trend within each time group.
        - monotonic_hard: bool (default True)
            If True, perform hard projection; if False, apply soft nudging toward feasibility.
    - positive_correlation_prefixes: List[Tuple[str, str]]
      Softly nudge listed prefix pairs to move together (averaging step during repair).
    - negative_correlation_prefixes: List[Tuple[str, str]]
      Softly nudge listed prefix pairs to move oppositely (negating/averaging).

    Limitations: These are generic rules. Project-specific constraints can be added by
    extending this class or providing a richer configuration.
    """

    config: Dict[str, Any] = field(default_factory=dict)
    feature_names: List[str] = field(default_factory=list)
    goal_str: str | None = None

    # Derived
    groups: Dict[str, List[int]] = field(default_factory=dict)  # prefix -> indices in feature_names order
    name_to_index: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        self.name_to_index = {n: i for i, n in enumerate(self.feature_names)}
        if self.config.get("group_by_prefix", True):
            self.groups = self._infer_groups_by_prefix(self.feature_names)
        else:
            self.groups = {}

    @staticmethod
    def _infer_groups_by_prefix(names: List[str]) -> Dict[str, List[int]]:
        groups: Dict[str, List[int]] = {}
        for idx, name in enumerate(names):
            m = re.match(r"([A-Za-z_]+)(\d+)$", name)
            prefix = m.group(1) if m else re.sub(r"\d+$", "", name)
            groups.setdefault(prefix, []).append(idx)
        # preserve order within groups by numeric suffix if present
        def sort_key(i: int) -> Tuple[int, str]:
            m = re.search(r"(\d+)$", names[i])
            return (int(m.group(1)) if m else i, names[i])
        for p in list(groups.keys()):
            groups[p] = sorted(groups[p], key=sort_key)
        return groups

    # ---------------------- Public API ----------------------
    def describe(self) -> str:
        parts: List[str] = []
        if self.groups:
            parts.append(f"time-groups={ {k: [self.feature_names[i] for i in v] for k, v in self.groups.items()} }")
        msc = self.config.get("max_step_change")
        if msc is not None:
            parts.append(f"max_step_change={msc}")
        mt = self.config.get("monotonic_trend")
        if mt:
            parts.append(f"monotonic_trend={mt}")
        pc = self.config.get("positive_correlation_prefixes")
        if pc:
            parts.append(f"positive_corr={pc}")
        nc = self.config.get("negative_correlation_prefixes")
        if nc:
            parts.append(f"negative_corr={nc}")
        return "; ".join(parts) if parts else "(no additional coupling rules)"

    def repair_candidate(self, x: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Project/repair candidate to satisfy soft constraints.

        Returns (x_repaired, info) where info holds any adjustments made.
        """
        xr = np.array(x, dtype=float).copy()
        xr = np.clip(xr, -1.0, 1.0)
        info: Dict[str, Any] = {"changed": False, "edits": []}

        # Time group smoothing and monotonic trend
        msc: Optional[float] = self._bounded_float(self.config.get("max_step_change"), lo=0.0, hi=2.0)
        apply_monotonic: bool = bool(self.config.get("monotonic", False))
        mt: Optional[str] = self.config.get("monotonic_trend") if apply_monotonic else None
        hard: bool = bool(self.config.get("monotonic_hard", True))
        if self.groups:
            for prefix, idxs in self.groups.items():
                if not idxs:
                    continue
                # Enforce monotonic trend first if requested
                if mt in ("increasing", "decreasing"):
                    for j in range(1, len(idxs)):
                        i_prev, i_cur = idxs[j - 1], idxs[j]
                        if mt == "increasing":
                            if xr[i_cur] < xr[i_prev]:
                                if hard:
                                    xr[i_cur] = xr[i_prev]
                                    info["edits"].append(("monotonic_inc_hard", self.feature_names[i_cur]))
                                else:
                                    xr[i_cur] = 0.5 * (xr[i_cur] + xr[i_prev])
                                    info["edits"].append(("monotonic_inc_soft", self.feature_names[i_cur]))
                                info["changed"] = True
                        else:  # decreasing
                            if xr[i_cur] > xr[i_prev]:
                                if hard:
                                    xr[i_cur] = xr[i_prev]
                                    info["edits"].append(("monotonic_dec_hard", self.feature_names[i_cur]))
                                else:
                                    xr[i_cur] = 0.5 * (xr[i_cur] + xr[i_prev])
                                    info["edits"].append(("monotonic_dec_soft", self.feature_names[i_cur]))
                                info["changed"] = True
                # Then cap step-to-step changes
                if msc is not None and msc >= 0:
                    for j in range(1, len(idxs)):
                        i_prev, i_cur = idxs[j - 1], idxs[j]
                        diff = xr[i_cur] - xr[i_prev]
                        if abs(diff) > msc:
                            xr[i_cur] = xr[i_prev] + np.sign(diff) * msc
                            info["changed"] = True
                            info["edits"].append(("max_step_change", self.feature_names[i_cur]))

        # Cross-feature correlations (soft)
        xr = self._apply_correlation_soft_constraints(xr, info)

        xr = np.clip(xr, -1.0, 1.0)
        return xr, info

    # ---------------------- Helpers ----------------------
    def _apply_correlation_soft_constraints(self, x: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
        xr = x
        pc: List[Tuple[str, str]] = self.config.get("positive_correlation_prefixes") or []
        nc: List[Tuple[str, str]] = self.config.get("negative_correlation_prefixes") or []
        # Simple single-pass soft coupling using group means of prefixes
        if pc:
            for p1, p2 in pc:
                g1 = self._prefix_indices(p1)
                g2 = self._prefix_indices(p2)
                if g1 and g2:
                    m = 0.5 * (np.mean(xr[g1]) + np.mean(xr[g2]))
                    xr[g1] = 0.5 * (xr[g1] + m)
                    xr[g2] = 0.5 * (xr[g2] + m)
                    info["changed"] = True
                    info["edits"].append(("positive_corr", (p1, p2)))
        if nc:
            for p1, p2 in nc:
                g1 = self._prefix_indices(p1)
                g2 = self._prefix_indices(p2)
                if g1 and g2:
                    m = 0.5 * (np.mean(xr[g1]) - np.mean(xr[g2]))
                    xr[g1] = 0.5 * (xr[g1] + m)
                    xr[g2] = 0.5 * (xr[g2] - m)
                    info["changed"] = True
                    info["edits"].append(("negative_corr", (p1, p2)))
        return xr

    def _prefix_indices(self, prefix: str) -> List[int]:
        # Try exact group match first
        if prefix in self.groups:
            return self.groups[prefix]
        # Fallback: any feature that starts with prefix
        return [i for i, n in enumerate(self.feature_names) if n.startswith(prefix)]

    @staticmethod
    def _bounded_float(val: Any, lo: float, hi: float) -> Optional[float]:
        try:
            if val is None:
                return None
            f = float(val)
            return max(lo, min(hi, f))
        except Exception:
            return None

    # ------------- Factories -------------
    @classmethod
    def from_context(cls, config: Dict[str, Any] | None, feature_names: List[str], goal_str: Optional[str] = None) -> "PolicyRules":
        return cls(config=config or {}, feature_names=feature_names, goal_str=goal_str)

import math
from typing import Any

import numpy as np


SignalEntry = tuple[tuple[str, ...], np.ndarray, np.ndarray]


def resample_output_signals(feature_dict: dict, frequency: float | None) -> dict:
    """Resample signal entries using STL-style zero-order hold on a uniform grid."""

    entries: dict[str, SignalEntry] = {}
    _collect_signal_entries(feature_dict, tuple(), entries)
    if not entries:
        return feature_dict

    period = _resolve_sampling_period(frequency, entries)
    if period is None:
        return feature_dict

    resampled = _resample_signals(entries, period)
    if not resampled:
        return feature_dict

    return _rebuild_feature_dict(feature_dict, tuple(), resampled)


def feature_dicts_equal(first: dict, second: dict) -> bool:
    """Return True when both nested feature dictionaries match exactly."""
    if first.keys() != second.keys():
        return False

    for key in first:
        left = first[key]
        right = second[key]

        if isinstance(left, dict) and isinstance(right, dict):
            if not feature_dicts_equal(left, right):
                return False
            continue

        left_arr = np.asarray(left)
        right_arr = np.asarray(right)

        if left_arr.shape == right_arr.shape and left_arr.ndim >= 1:
            if not np.array_equal(left_arr, right_arr):
                return False
            continue

        if isinstance(left, (float, int)) and isinstance(right, (float, int)):
            if not math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12):
                return False
            continue

        if left != right:
            return False

    return True


def _collect_signal_entries(
    node: Any,
    path: tuple[str, ...],
    entries: dict[str, SignalEntry],
) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            _collect_signal_entries(value, path + (key,), entries)
        return

    array = np.asarray(node)
    if array.ndim != 2 or array.shape[0] != 2:
        return

    times = np.asarray(array[0], dtype=float)
    values = np.asarray(array[1], dtype=float)
    sort_idx = np.argsort(times, kind="mergesort")
    name = ".".join(path)
    entries[name] = (path, times[sort_idx], values[sort_idx])


def _resolve_sampling_period(
    frequency: float | None,
    entries: dict[str, SignalEntry],
) -> float | None:
    sampling_period: float | None
    if frequency is None:
        sampling_period = None
    else:
        try:
            freq = float(frequency)
        except (TypeError, ValueError):
            return None
        if freq <= 0:
            return None
        sampling_period = 1.0 / freq

    if sampling_period is None:
        sampling_period = _default_sampling_period(entries)

    if sampling_period is None:
        return None
    if not math.isfinite(sampling_period) or sampling_period <= 0:
        return None
    return float(sampling_period)


def _default_sampling_period(entries: dict[str, SignalEntry]) -> float | None:
    minimum = float("inf")
    for _, (_, times, _) in entries.items():
        if times.size > 1:
            diffs = np.diff(times)
            if diffs.size:
                minimum = min(minimum, float(np.mean(diffs)))
        else:
            minimum = min(minimum, 1.0)

    if not math.isfinite(minimum) or minimum <= 0:
        return 1.0

    magnitude = round(math.log10(minimum), 0)
    return 10 ** magnitude


def _resample_signals(
    entries: dict[str, SignalEntry],
    period: float,
) -> dict[str, np.ndarray]:
    try:
        max_time = max(
            (times[-1] if times.size else 0.0)
            for _, (_, times, _) in entries.items()
        )
        max_time = max(max_time, 0.0)
        steps = int(max_time / period)
        uniform_times = np.array([i * period for i in range(steps + 1)], dtype=float)
        if uniform_times.size == 0:
            uniform_times = np.array([0.0], dtype=float)

        eps = 1e-5
        resampled: dict[str, np.ndarray] = {}

        for name, (_, times, values) in entries.items():
            if times.size == 0:
                continue

            working_times = times
            working_values = values

            if working_times[0] > eps:
                working_times = np.insert(working_times, 0, 0.0)
                working_values = np.insert(working_values, 0, working_values[0])

            pos = 0
            samples = np.empty_like(uniform_times)
            for idx, t in enumerate(uniform_times):
                while pos < working_times.size and working_times[pos] <= t + eps:
                    pos += 1
                src_idx = max(min(pos - 1, working_times.size - 1), 0)
                samples[idx] = working_values[src_idx]

            resampled[name] = np.vstack((uniform_times, samples))

        return resampled
    except Exception:  # pylint: disable=broad-except
        return {}


def _rebuild_feature_dict(
    node: Any, path: tuple[str, ...], resampled: dict[str, np.ndarray]
) -> Any:
    if isinstance(node, dict):
        return {
            key: _rebuild_feature_dict(value, path + (key,), resampled)
            for key, value in node.items()
        }

    name = ".".join(path)
    return resampled.get(name, node)

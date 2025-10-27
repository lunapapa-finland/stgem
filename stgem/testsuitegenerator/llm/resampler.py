import math
from typing import Any, Dict, Tuple

import numpy as np


def resample_output_signals(feature_dict: dict, frequency: float | None) -> dict:
    """Resample signal entries using STL-style zero-order hold on a uniform grid."""
    if frequency is None:
        sampling_period = None
    else:
        try:
            frequency = float(frequency)
        except (TypeError, ValueError):
            return feature_dict
        if frequency <= 0:
            return feature_dict
        sampling_period = 1.0 / frequency

    signal_entries: Dict[str, Tuple[Tuple[str, ...], np.ndarray, np.ndarray]] = {}

    def _collect(value: Any, path: Tuple[str, ...]):
        if isinstance(value, dict):
            return {k: _collect(v, path + (k,)) for k, v in value.items()}

        array = np.asarray(value)
        if isinstance(array, np.ndarray) and array.ndim == 2 and array.shape[0] == 2:
            name = ".".join(path)
            times = np.asarray(array[0], dtype=float)
            values = np.asarray(array[1], dtype=float)
            sort_idx = np.argsort(times, kind="mergesort")
            times = times[sort_idx]
            values = values[sort_idx]
            signal_entries[name] = (path, times, values)
        return value

    _collect(feature_dict, tuple())

    if not signal_entries:
        return feature_dict

    def _default_sampling_period() -> float:
        m = float("inf")
        for _, (_, times, _) in signal_entries.items():
            if times.size > 1:
                diffs = np.diff(times)
                if diffs.size:
                    m = min(m, float(np.mean(diffs)))
            else:
                m = min(m, 1.0)
        if not math.isfinite(m) or m <= 0:
            return 1.0
        return 10 ** (round(math.log10(m), 0))

    period = sampling_period if sampling_period is not None else _default_sampling_period()
    if period is None or not math.isfinite(period) or period <= 0:
        return feature_dict

    try:
        max_time = max(times[-1] for _, (_, times, _) in signal_entries.items())
        if max_time < 0:
            max_time = 0.0
        steps = int(max_time / period)
        uniform_times = np.array([i * period for i in range(steps + 1)], dtype=float)
        if uniform_times.size == 0:
            uniform_times = np.array([0.0], dtype=float)

        eps = 1e-5
        resampled_signals: Dict[str, np.ndarray] = {}

        for name, (_, times, values) in signal_entries.items():
            if times.size == 0:
                continue
            if times[0] > eps:
                times = np.insert(times, 0, 0.0)
                values = np.insert(values, 0, values[0])

            pos = 0
            samples = np.empty_like(uniform_times)
            for idx, t in enumerate(uniform_times):
                while pos < times.size and times[pos] <= t + eps:
                    pos += 1
                src_idx = max(min(pos - 1, times.size - 1), 0)
                samples[idx] = values[src_idx]

            resampled_signals[name] = np.vstack((uniform_times, samples))

    except Exception:  # pylint: disable=broad-except
        return feature_dict

    def _rebuild(value: Any, path: Tuple[str, ...]):
        if isinstance(value, dict):
            return {k: _rebuild(v, path + (k,)) for k, v in value.items()}

        name = ".".join(path)
        if name in resampled_signals:
            return resampled_signals[name]
        return value

    return _rebuild(feature_dict, tuple())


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

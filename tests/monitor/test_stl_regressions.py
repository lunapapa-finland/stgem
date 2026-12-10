"""Regression tests for STL monitor bugs found in the December 2026 code review.

Expected values follow the standard quantitative STL semantics; each case is
small enough to check by hand.
"""
import numpy as np
import pytest

from stgem.features import FeatureVector, Signal
from stgem.monitor.stl import STLRobustness


def fv(**signals):
    """FeatureVector from name=(timestamps, values) or name=(timestamps, values, (min, max))."""
    features, values = [], []
    for name, spec in signals.items():
        ts, vs = spec[0], spec[1]
        lo, hi = spec[2] if len(spec) > 2 else (-10, 10)
        features.append(Signal(name=name, min_value=lo, max_value=hi))
        values.append([list(map(float, ts)), list(map(float, vs))])
    return FeatureVector(features=features).set(values)


def rob(formula, data, **kwargs):
    return STLRobustness(formula)(data, **kwargs)


# --- Parsing ------------------------------------------------------------------

@pytest.mark.parametrize("formula", [
    "x > 0 andd y > 0",  # misspelled operator: used to keep only "x > 0"
    "x >",
    "always[0,1] (x > 0",
    "x > 0 $ y",
])
def test_syntax_errors_raise_instead_of_monitoring_a_different_formula(formula):
    with pytest.raises(ValueError, match="(?i)syntax error"):
        STLRobustness(formula)


@pytest.mark.parametrize("formula, expected", [
    ("x-1 > 0", -1.0),       # used to parse as just "x" and return 0.0
    ("x - 1 > 0", -1.0),
    ("x-1.5 > 0", -1.5),
    ("(x)-1 > 0", -1.0),
    ("|x-2|-1 > 0", 1.0),
    ("x > -1", 1.0),          # negative literals still work
    ("x*-1 > -1", 1.0),
    ("x+-1 > -2", 1.0),
    ("|-1| > x", 1.0),
])
def test_subtraction_without_spaces(formula, expected):
    data = fv(x=([0, 1, 2], [0, 0, 0]))
    assert rob(formula, data) == pytest.approx(expected)


# --- Time bounds and sampling ------------------------------------------------

def test_interval_endpoint_is_not_dropped_by_float_truncation():
    # 1.2 / 0.1 == 11.999999999999998: the sample at t = 1.2 used to be skipped.
    ts = np.round(np.arange(0, 2.01, 0.1), 10)
    vs = np.ones_like(ts)
    vs[12] = -1  # x(1.2) = -1
    assert rob("always[0,1.2] x > 0", fv(x=(ts, vs))) == -1.0
    assert rob("always[0,0.7] x > 0", fv(x=(ts, np.where(np.isclose(ts, 0.7), -1, 1))), sampling_period=0.1) == -1.0


def test_last_sample_of_the_signal_is_kept():
    # Default sampling period 0.03; 0.3 / 0.03 == 9.999999999999998.
    data = fv(x=([0, 0.1, 0.2, 0.3], [-1, -1, -1, 1]))
    assert rob("eventually[0,0.3] x > 0", data) == 1.0


def test_finely_sampled_signals_are_monitored_at_their_own_resolution():
    ts = np.round(np.arange(0, 2.001, 0.01), 10)
    assert rob("always[0,1] x > 0", fv(x=(ts, np.ones_like(ts)))) == 1.0
    # A violation between two 0.1-spaced samples must not be missed.
    dip = np.where(np.isclose(ts, 0.05), -1.0, 1.0)
    assert rob("always[0,1] x > 0", fv(x=(ts, dip))) == -1.0


def test_explicitly_requested_coarse_sampling_period_is_still_rejected():
    ts = np.round(np.arange(0, 2.001, 0.01), 10)
    with pytest.raises(ValueError, match="differs significantly"):
        rob("always[0,1] x > 0", fv(x=(ts, np.ones_like(ts))), sampling_period=0.1)


def test_unbounded_interval():
    ts = np.arange(0, 5.0)
    assert rob("always[0,inf] x > 0", fv(x=(ts, [1, 1, 1, 1, 1])), strict_horizon_check=False) == 1.0
    assert rob("always[0,inf] x > 0", fv(x=(ts, [1, 1, 1, 1, -2])), strict_horizon_check=False) == -2.0
    with pytest.raises(ValueError, match="horizon"):
        rob("always[0,inf] x > 0", fv(x=(ts, [1, 1, 1, 1, 1])))


def test_single_sample_trace():
    assert rob("always[0,0] x > 0", fv(x=([0], [2]))) == 2.0
    assert rob("eventually[0,0] x > 0", fv(x=([0], [2]))) == 2.0


# --- Operators ------------------------------------------------------------------

def test_next_combined_with_other_operators():
    ts = np.arange(0, 5.0)
    data = fv(x=(ts, [1, 2, 3, 4, 5]))
    assert rob("x > 0 and next x > 0", data) == 1.0
    assert rob("always[0,2] next x > 0", data) == 2.0


def test_next_refers_to_one_time_unit_later():
    # The formula horizon counts next as 1 time unit; so does its value.
    data = fv(x=([0, 1, 2], [0, -1, 0]))
    assert rob("next x > -0.5", data) == pytest.approx(-0.5)


def test_scaled_robustness_of_a_product_with_negative_ranges():
    # x in [0, 10], y in [-2, -1]: x*y in [-20, 0], so x*y + 25 in [5, 25].
    data = fv(x=([0, 1], [5, 5], (0, 10)), y=([0, 1], [-1, -1], (-2, -1)))
    assert rob("x*y > -25", data, scale=True) == pytest.approx(20 / 25)


def test_scaled_robustness_of_a_quotient_with_negative_ranges():
    # x in [-4, 2], y in [1, 2]: x/y in [-4, 2], so x/y + 5 in [1, 7].
    data = fv(x=([0, 1], [-2, -2], (-4, 2)), y=([0, 1], [1, 1], (1, 2)))
    assert rob("x/y > -5", data, scale=True) == pytest.approx(3 / 7)


def test_division_by_a_range_containing_zero_cannot_be_scaled():
    data = fv(x=([0, 1], [1, 1], (0, 1)), y=([0, 1], [1, 1], (-1, 1)))
    with pytest.raises(ZeroDivisionError):
        rob("x/y > 0", data, scale=True)


def test_monitor_is_reusable_after_an_error():
    ts = np.arange(0, 3.0)
    monitor = STLRobustness("always[0,1] x/y > 0")
    bad = fv(x=(ts, [1, 1, 1], (0, 1)), y=(ts, [1, 1, 1], (-1, 1)))
    with pytest.raises(ZeroDivisionError):
        monitor(bad, scale=True)
    good = fv(x=(ts, [1, 1, -3], (0, 1)), y=(ts, [1, 1, 1], (1, 2)))
    # If the time bounds were left scaled, the window would cover t=2 too.
    assert monitor(good) == 1.0

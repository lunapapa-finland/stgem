"""Regression tests for STLRobustness with formula trees and per-call sampling periods."""

import subprocess
import sys

import numpy as np

import stgem.monitor.pystl.robustness as STL
from stgem.monitor.stl import STLRobustness


def test_importing_the_monitor_does_not_import_the_parser():
    # Formula trees must be usable without the ANTLR runtime the parser was
    # generated with, so the parser is imported only for string formulas.
    code = (
        "import sys\n"
        "import stgem.monitor.pystl.robustness as STL\n"
        "from stgem.monitor.stl import STLRobustness\n"
        "m = STLRobustness(STL.Global(0, 2, STL.GreaterThan(STL.Signal('x'), 0)))\n"
        "assert m({'x': [[0, 1, 2], [3.0, 1.0, 2.0]]}) == 1.0\n"
        "assert 'stgem.monitor.pystl.parser' not in sys.modules\n"
        "assert 'antlr4' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_string_formulas_still_use_the_parser():
    m = STLRobustness("always[0,2] (x > 0)")
    assert m({"x": [[0, 1, 2], [3.0, 1.0, 2.0]]}) == 1.0


def _signal():
    # A window [t, t + 2] sees the negative value at time 3 only from time 1 on.
    t = list(range(11))
    x = [5.0, 5.0, 5.0, -1.0] + [5.0] * 7
    return {"x": [t, x, [-1.0, 5.0]]}


def test_per_call_sampling_period_is_used_for_time_bounds():
    # The default sampling period is a tenth of the smallest time bound (0.1).
    # A sampling period given to the call must also be used to rescale the
    # time bounds, not only to resample the signals.
    formula = STL.Global(0, 2, STL.GreaterThan(STL.Signal("x"), 0))
    m = STLRobustness(formula)
    assert m.default_sampling_period == 0.1

    expected = m(_signal())  # default sampling period
    assert expected == 5.0
    # Before the fix, the bounds were rescaled by 0.1 while the signal was
    # sampled every 1.0, so the window spanned 20 time units (horizon error
    # with the strict check, robustness -1 without it).
    assert m(_signal(), sampling_period=1.0) == expected
    assert m(_signal(), sampling_period=1.0, strict_horizon_check=False) == expected
    assert m(_signal(), sampling_period=0.5) == expected


def test_per_call_sampling_period_robustness_signal_and_scaling():
    formula = STL.Global(0, 2, STL.GreaterThan(STL.Signal("x"), 0))
    m = STLRobustness(formula, default_strict_horizon_check=False)
    timestamps, rho, _, _ = m.robustness(_signal(), sampling_period=1.0)
    assert list(timestamps) == list(range(11))
    assert list(rho[:4]) == [5.0, -1.0, -1.0, -1.0]
    # Effective-range scaling: x has range [-1, 5], so x > 0 has range [-1, 5].
    assert m(_signal(), sampling_period=1.0, scale=True) == 1.0
    assert np.isclose(m({"x": [list(range(11)), [2.5] * 11, [-1.0, 5.0]]}, sampling_period=1.0, scale=True), 0.5)
    # Time bounds are restored after every call.
    assert (formula.lower_time_bound, formula.upper_time_bound) == (0, 2)

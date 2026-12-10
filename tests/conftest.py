"""Shared fixtures for the stgem test suite.

Layout: tests/<area>/ mirrors the stgem package (core, monitor, system,
testgenerator, testsuitegenerator, task, examples). Markers (declared in
pyproject.toml) let you pick a subset, e.g. ``pytest -m "not slow"``.
"""
import math

import pytest

from stgem.features import Real


def _f1(
        x1: Real(min_value=0, max_value=2 * math.pi),
        x2: Real(min_value=0, max_value=2 * math.pi),
        x3: Real(min_value=0, max_value=2 * math.pi)) \
        -> Real("result", min_value=-10, max_value=610):
    """An arbitrary but complicated function of three reals, used as a toy SUT."""
    return 300 - 101 * (math.sin(x1) + math.sin(x2 * 2) + math.sin(x3 * 3))


@pytest.fixture
def f1():
    return _f1

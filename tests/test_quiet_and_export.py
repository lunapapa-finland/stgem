import ast

import numpy as np
import pandas as pd

from stgem import logging
from stgem.features import FeatureVector, PiecewiseConstantSignal, Real, Signal
from stgem.limit import ExecutionCount
from stgem.monitor.stl import as_robustness_monitor
from stgem.sut import SystemUnderTest, as_SystemUnderTest
from stgem.testgenerator.random import RandomGenerator
from stgem.testsuitegenerator import ExploreExploitOneGoal, run, save_to_file


def f(x: Real(min_value=0, max_value=1)) -> Real("y", min_value=0, max_value=1):  # noqa: F821
    return x


class LongSignalSUT(SystemUnderTest):
    """Signal input and a 2001-sample signal output: long enough for numpy to
    truncate the array when it is converted with str()."""

    def new_ifv(self):
        return FeatureVector(features=[PiecewiseConstantSignal([2.5] * 4, sampling_period=0.005,
                                                               min_value=0, max_value=1, name="u")])

    def new_ofv(self):
        return FeatureVector(features=[Signal("y", min_value=0, max_value=1, sampling_period=0.005)])

    def from_ifv_to_testinput(self, input_fv):
        return input_fv.feature("u").synthesize_signal()

    def execute_test(self, test_input):
        t = np.linspace(0, 10, 2001)
        return [t, np.interp(t, test_input[0], test_input[1])], {}

    def from_testouput_to_ofv(self, output):
        return self.new_ofv().set([output])


def _tsg(sut, formula, n):
    sut = as_SystemUnderTest(sut)
    tsg = ExploreExploitOneGoal(explore_generator=RandomGenerator(), exploit_generator=None,
                                resources_for_exploration=1)
    tsg.setup(sut=sut, goal=as_robustness_monitor(formula, input_fv=sut.new_ifv()),
              limit=ExecutionCount(n), seed=1)
    return tsg


def test_run_quiet(capsys):
    data = run(_tsg(f, "y > -1", 5), seed=1, quiet=True)
    assert len(data) == 5
    assert capsys.readouterr().out == ""


def test_run_above_info_level():
    previous = logging.level
    logging.basicConfig(logging.WARNING)
    try:
        data = run(_tsg(f, "y > -1", 5), seed=1)
    finally:
        logging.basicConfig(previous)
    assert len(data) == 5


def test_null_bar_interface():
    with logging.NullBar() as bar:
        bar(0.5)
        bar.text("progress")


def test_save_to_file_writes_full_arrays(tmp_path):
    data = run(_tsg(LongSignalSUT(), "always[0,10](y > -1)", 3), seed=1, quiet=True)
    filename = tmp_path / "results.csv"
    save_to_file(str(filename), data)
    text = filename.read_text()
    assert "..." not in text
    assert "array(" not in text

    loaded = pd.read_csv(filename)
    for i, (_, row) in enumerate(loaded.iterrows()):
        u = ast.literal_eval(row["u"])
        y = ast.literal_eval(row["y"])
        assert np.allclose(u, data.iloc[i]["u"][0])
        assert np.array(y).shape == (2, 2001)
        assert np.allclose(y, data.iloc[i]["y"][0])


def test_save_dict_to_file(tmp_path):
    filename = tmp_path / "row.csv"
    save_to_file(str(filename), {"a": np.float64(1.5), "b": np.arange(2000.0)})
    lines = filename.read_text().splitlines()
    assert lines[0] == "a,b"
    assert ast.literal_eval(pd.read_csv(filename)["b"][0]) == list(np.arange(2000.0))

"""Checkpoint files: resume only the run that wrote them, survive a run killed
mid-write, and fail clearly on damaged or foreign files."""

import math

import pytest

import stgem.testsuitegenerator as tsg_module
from stgem.features import Real
from stgem.limit import ExecutionCount
from stgem.task import generate_critical_tests
from stgem.testsuitegenerator import CheckpointMismatchError, TestSuiteGenerator


class SUTCalls:
    count = 0
    fail_after = None


def response(x1: Real(min_value=0, max_value=2 * math.pi),
             x2: Real(min_value=0, max_value=2 * math.pi)) \
        -> Real('result', min_value=-10, max_value=610):
    SUTCalls.count += 1
    if SUTCalls.fail_after is not None and SUTCalls.count > SUTCalls.fail_after:
        raise RuntimeError("SUT died")
    return 300 - 101 * (math.sin(x1) + math.sin(2 * x2))


@pytest.fixture
def interrupted_run(tmp_path, monkeypatch):
    """A 'result > 0' run of 30 tests whose SUT dies after 8 tests, leaving a
    checkpoint behind."""
    monkeypatch.chdir(tmp_path)
    SUTCalls.count, SUTCalls.fail_after = 0, 8
    with pytest.raises(RuntimeError, match="SUT died"):
        generate_critical_tests(sut=response, formula="result > 0",
                                limit=ExecutionCount(30), checkpoint_name="run.ckpt")
    SUTCalls.count, SUTCalls.fail_after = 0, None
    assert (tmp_path / "run.ckpt").exists()
    return tmp_path / "run.ckpt"


def test_resume_same_run(interrupted_run):
    _, all_tests, _ = generate_critical_tests(sut=response, formula="result > 0",
                                              limit=ExecutionCount(30), checkpoint_name="run.ckpt")
    assert len(all_tests) == 30
    # Only the remaining tests were executed.
    assert SUTCalls.count == 22
    assert not interrupted_run.exists()


@pytest.mark.parametrize("formula, limit, field", [
    ("result > 500", ExecutionCount(30), "goal"),
    ("result > 0", ExecutionCount(5), "limit"),
])
def test_resume_different_run_is_refused(interrupted_run, formula, limit, field):
    # Regression: a leftover checkpoint replaced the caller's goal and limit
    # (a 5-test 'result > 500' run ran 30 tests of 'result > 0').
    with pytest.raises(CheckpointMismatchError, match=field):
        generate_critical_tests(sut=response, formula=formula, limit=limit,
                                checkpoint_name="run.ckpt")
    assert SUTCalls.count == 0
    # The checkpoint is kept for the run it belongs to.
    assert interrupted_run.exists()


def test_damaged_checkpoint_gives_clear_error(tmp_path, monkeypatch):
    # Regression: a truncated file failed with a bare UnpicklingError.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "run.ckpt").write_bytes(b"\x80\x04\x95\x10\x00")
    with pytest.raises(CheckpointMismatchError, match="damaged"):
        generate_critical_tests(sut=response, formula="result > 0",
                                limit=ExecutionCount(5), checkpoint_name="run.ckpt")


def test_checkpoint_survives_failed_write(interrupted_run, monkeypatch):
    # Regression: the checkpoint was rewritten in place, so a run killed
    # mid-write left a truncated file. Fail the next write half-way.
    real_dump = tsg_module.pickle.dump

    def failing_dump(obj, file, *args, **kwargs):
        if isinstance(obj, TestSuiteGenerator):
            raise KeyboardInterrupt("killed mid-write")
        return real_dump(obj, file, *args, **kwargs)

    monkeypatch.setattr(tsg_module.pickle, "dump", failing_dump)
    with pytest.raises(KeyboardInterrupt):
        generate_critical_tests(sut=response, formula="result > 0",
                                limit=ExecutionCount(30), checkpoint_name="run.ckpt")
    monkeypatch.setattr(tsg_module.pickle, "dump", real_dump)

    # The previous complete checkpoint is intact and resumes.
    SUTCalls.count = 0
    _, all_tests, _ = generate_critical_tests(sut=response, formula="result > 0",
                                              limit=ExecutionCount(30), checkpoint_name="run.ckpt")
    assert len(all_tests) == 30
    assert SUTCalls.count == 22

from stgem.limit import ExecutionCount
from stgem.system.mo3d import MO3D
from stgem.task import falsify
from stgem.testsuitegenerator.wogan import WOGAN_TestSuiteGenerator


def test_falsify_WOGAN():
    # Test falsify with a WOGAN generator.
    falsify(MO3D(), "y1 > 10", 30, exploit_generator="WOGAN")


def test_WOGAN():
    # Test falsify with the WOGAN test suite generator.
    falsify(
        sut=MO3D(),
        formula="y1 > 10",
        limit=ExecutionCount(30),
        test_suite_generator=WOGAN_TestSuiteGenerator()
    )

from stgem.generator.wogan import WOGANAlgorithm
from stgem.limit import ExecutionCount
from stgem.systems.mo3d import MO3D
from stgem.task import falsify

def test_falsify_WOGAN():
    # Test falsify with a WOGAN generator.
    falsify(MO3D(), "y1 > 10", 30, exploit_generator="WOGAN")

def test_WOGAN():
    # Test falsify with the WOGAN test heuristic.
    falsify(
        sut=MO3D(),
        formula="y1 > 10",
        limit=ExecutionCount(30),
        test_heuristic=WOGANAlgorithm
    )
    
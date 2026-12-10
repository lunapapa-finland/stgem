from stgem.limit import ExecutionCount
from stgem.system.mo3d import MO3D
from stgem.task import falsify, generate_critical_tests
from stgem.testsuitegenerator.diffusion.diffusion import DiffusionAlgorithm
from stgem.testsuitegenerator.parameters import get_DIFFUSION_parameters


def test_falsify_Diffusion():
    # Test falsify with a Diffusion generator.
    falsify(MO3D(), "y1 > 10", limit=30, exploit_generator="Diffusion")


def test_Diffusion():
    # Test falsify with the diffusion test heuristic.
    falsify(
        sut=MO3D(),
        formula="y1 > 10",
        limit=ExecutionCount(30),
        test_suite_generator=DiffusionAlgorithm(),
    )


def test_Diffusion_lhs_preset():
    # Regression: the '_lhs' preset built LHS() without a sample count and
    # failed at setup.
    _, all_tests, _ = generate_critical_tests(
        sut=MO3D(),
        formula="y1 > -100000",
        limit=ExecutionCount(12),
        test_suite_generator=DiffusionAlgorithm(parameters=get_DIFFUSION_parameters("default_lhs")),
    )
    assert len(all_tests) == 12

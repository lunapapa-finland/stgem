"""Toy example for CF-OGAN transfer across simple MO3D revisions. 
Check https://gitlab.abo.fi/stc/experiments/cf-ogan for a more comprehensive example."""

import os
import tempfile

from stgem.limit import CriticalTestCount, ExecutionCount
from stgem.monitor.stl import as_robustness_monitor
from stgem.system.mo3d import MO3D
from stgem.testsuitegenerator import run
from stgem.testsuitegenerator import parameters
from stgem.testsuitegenerator.cfogan import (
    ContinousFalsificationAlgorithm,
    build_transfer_parameters,
    pretrained_weight_paths,
)


class MO3DRev2(MO3D):
    def execute_test(self, test_input):
        outputs, info = super().execute_test(test_input)
        mutated_outputs = [outputs[0] + 5.0, outputs[1], outputs[2]]
        return mutated_outputs, info


class MO3DRev3(MO3D):
    def execute_test(self, test_input):
        outputs, info = super().execute_test(test_input)
        mutated_outputs = [outputs[0] + 10.0, outputs[1] - 5.0, outputs[2]]
        return mutated_outputs, info


def _run_revision(tsg, sut, formula, limit, seed):
    goal = as_robustness_monitor(formula, input_fv=sut.new_ifv(), strict_horizon_check=True)
    tsg.setup(sut=sut, goal=goal, limit=limit, seed=seed)
    run(tsg)


def test_cfogan_revisions():
    formula = "y1 > 10"
    limit = ExecutionCount(100) & CriticalTestCount(1)
    seed = 0
    base_parameters = parameters.get_parameters(
        identifier="cf",
        execution_budget=100,
        network_type="dense",
        random_search_proportion=0.1,
        theta_constant=0.25,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tsg = ContinousFalsificationAlgorithm(
            parameters=base_parameters,
            pretrained_root=tmpdir,
            replica_idx=0,
            formula_idx=0,
            model_idx=0,
        )
        _run_revision(tsg, MO3D(), formula, limit, seed)
        gen_path, disc_path = pretrained_weight_paths(
            pretrained_root=tmpdir,
            replica_idx=0,
            formula_idx=0,
            model_idx=0,
        )
        assert os.path.exists(gen_path)
        assert os.path.exists(disc_path)

        rev2_parameters = build_transfer_parameters(
            base_parameters=base_parameters,
            model_idx=1,
            replica_idx=0,
            formula_idx=0,
            shrink_factor=0.9,
            adaptation_mode="both",
            pretrained_root=tmpdir,
        )
        tsg = ContinousFalsificationAlgorithm(
            parameters=rev2_parameters,
            adaptation_mode="both",
            freeze_except_last=True,
            pretrained_root=tmpdir,
            replica_idx=0,
            formula_idx=0,
            model_idx=1,
        )
        _run_revision(tsg, MO3DRev2(), formula, limit, seed)
        gen_path, disc_path = pretrained_weight_paths(
            pretrained_root=tmpdir,
            replica_idx=0,
            formula_idx=0,
            model_idx=1,
        )
        assert os.path.exists(gen_path)
        assert os.path.exists(disc_path)

        rev3_parameters = build_transfer_parameters(
            base_parameters=base_parameters,
            model_idx=2,
            replica_idx=0,
            formula_idx=0,
            shrink_factor=0.9,
            adaptation_mode="both",
            pretrained_root=tmpdir,
        )
        tsg = ContinousFalsificationAlgorithm(
            parameters=rev3_parameters,
            adaptation_mode="both",
            freeze_except_last=True,
            pretrained_root=tmpdir,
            replica_idx=0,
            formula_idx=0,
            model_idx=2,
        )
        _run_revision(tsg, MO3DRev3(), formula, limit, seed)
        gen_path, disc_path = pretrained_weight_paths(
            pretrained_root=tmpdir,
            replica_idx=0,
            formula_idx=0,
            model_idx=2,
        )
        assert os.path.exists(gen_path)
        assert os.path.exists(disc_path)

"""Toy example for CF-OGAN transfer across simple MO3D revisions. 
Check https://gitlab.abo.fi/stc/experiments/cf-ogan for a more comprehensive example."""

import os
import tempfile

import pytest
import torch

from stgem.limit import CriticalTestCount, ExecutionCount
from stgem.monitor.stl import as_robustness_monitor
from stgem.system.mo3d import MO3D
from stgem.testsuitegenerator import run
from stgem.testsuitegenerator import parameters
from stgem.testsuitegenerator.cfogan import (
    ContinousFalsificationAlgorithm,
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


def _assert_state_loaded(current_state, saved_state):
    matched = 0
    for key, value in saved_state.items():
        if key in current_state and value.shape == current_state[key].shape:
            matched += 1
            assert torch.equal(current_state[key], value)
    assert matched > 0


def _assert_all_trainable(model):
    for param in model.parameters():
        assert param.requires_grad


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
        base_hidden = base_parameters["model_parameters"]["generator_mlm_parameters"]["hidden_neurons"]

        gen_state = torch.load(gen_path, map_location="cpu")
        disc_state = torch.load(disc_path, map_location="cpu")
        tsg = ContinousFalsificationAlgorithm(
            parameters=base_parameters,
            adaptation_mode="both",
            freeze_except_last=True,
            pretrained_root=tmpdir,
            replica_idx=0,
            formula_idx=0,
            model_idx=1,
        )
        goal = as_robustness_monitor(
            formula,
            input_fv=MO3DRev2().new_ifv(),
            strict_horizon_check=True,
        )
        tsg.setup(sut=MO3DRev2(), goal=goal, limit=limit, seed=seed)
        tsg.initialize()
        model = tsg.get_generator().get_models()[0]
        assert len(model.generator_mlm_parameters["hidden_neurons"]) > len(base_hidden)
        base_disc_hidden = base_parameters["model_parameters"]["discriminator_mlm_parameters"]["hidden_neurons"]
        adapted_disc_hidden = model.discriminator_mlm_parameters["hidden_neurons"]
        assert len(adapted_disc_hidden) > len(base_disc_hidden)
        assert adapted_disc_hidden[-1] <= base_disc_hidden[-1]
        adapted_gen_hidden = model.generator_mlm_parameters["hidden_neurons"]
        assert adapted_gen_hidden[-1] <= base_hidden[-1]
        _assert_state_loaded(model.modelG.state_dict(), gen_state)
        _assert_state_loaded(model.modelD.state_dict(), disc_state)
        _run_revision(tsg, MO3DRev2(), formula, limit, seed)
        gen_path, disc_path = pretrained_weight_paths(
            pretrained_root=tmpdir,
            replica_idx=0,
            formula_idx=0,
            model_idx=1,
        )
        assert os.path.exists(gen_path)
        assert os.path.exists(disc_path)

        tsg = ContinousFalsificationAlgorithm(
            parameters=base_parameters,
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


def test_cfogan_baseline_not_frozen():
    formula = "y1 > 10"
    limit = ExecutionCount(10)
    seed = 0
    params = parameters.get_parameters(
        identifier="cf",
        execution_budget=10,
        network_type="dense",
    )
    params["random_search"] = "uniform"
    tsg = ContinousFalsificationAlgorithm(
        parameters=params,
        model_idx=0,
    )
    goal = as_robustness_monitor(formula, input_fv=MO3D().new_ifv(), strict_horizon_check=True)
    tsg.setup(sut=MO3D(), goal=goal, limit=limit, seed=seed)
    tsg.initialize()
    model = tsg.get_generator().get_models()[0]
    _assert_all_trainable(model.modelG)
    _assert_all_trainable(model.modelD)


def test_cfogan_transfer_requires_weights(capsys):
    params = parameters.get_parameters(
        identifier="cf",
        execution_budget=10,
        network_type="dense",
    )
    params["random_search"] = "uniform"
    tsg = ContinousFalsificationAlgorithm(
        parameters=params,
        model_idx=1,
        pretrained_root="nonexistent_pretrained_root",
    )
    goal = as_robustness_monitor("y1 > 10", input_fv=MO3D().new_ifv(), strict_horizon_check=True)
    with pytest.raises(RuntimeError, match="pretrained weights"):
        tsg.setup(sut=MO3D(), goal=goal, limit=ExecutionCount(10), seed=0)
    output = capsys.readouterr().out
    assert "No pretrained weights found for transfer model_idx > 0." in output

"""The OGAN "MSE,Logit" and "L1,Logit" losses stay finite when the discriminator saturates."""

import pytest
import torch

from stgem.search import SearchSpace
from stgem.testgenerator.ogan.model import OGAN_Model
from stgem.testsuitegenerator.parameters import get_OGAN_parameters


def _losses(loss_name):
    parameters = get_OGAN_parameters("default", network_type="dense")["model_parameters"]
    parameters["generator_loss"] = loss_name
    parameters["discriminator_loss"] = loss_name
    model = OGAN_Model(parameters)
    model.setup(SearchSpace(input_dimension=3))
    return model.lossG, model.lossD


@pytest.mark.parametrize("loss_name", ["MSE,Logit", "L1,Logit"])
def test_loss_is_finite_for_saturated_outputs(loss_name):
    # A sigmoid output is exactly 0 or 1 in float32 for large inputs; with the
    # target at the other end, the penalty term used to be logit(0) or logit(1).
    assert torch.sigmoid(torch.tensor(20.0)) == 1.0
    for loss in _losses(loss_name):
        X = torch.tensor([[1.0], [0.0], [1.0]], requires_grad=True)
        Y = torch.tensor([[0.0], [1.0], [1.0]])
        value = loss(X, Y)
        value.backward()
        assert torch.isfinite(value)
        assert torch.isfinite(X.grad).all()


@pytest.mark.parametrize("loss_name", ["MSE,Logit", "L1,Logit"])
def test_loss_is_unchanged_away_from_saturation(loss_name):
    g, L = torch.logit, 0.001
    X = torch.tensor([[0.2], [0.9], [0.5], [0.999]])
    Y = torch.tensor([[0.0], [1.0], [0.3], [0.0]])
    if loss_name == "MSE,Logit":
        expected = ((g(0.98*X + 0.01) - g(0.98*Y + 0.01))**2 + L * g((1 + X - Y) / 2)**2).mean()
    else:
        expected = (torch.abs(g(0.98*X + 0.01) - g(0.98*Y + 0.01)) + L * torch.abs(g((1 + X - Y) / 2))).mean()
    for loss in _losses(loss_name):
        assert torch.equal(loss(X, Y), expected)

"""Output metadata and scalar aliases reach LLM prompts without changing the SUT."""

import pytest

from stgem.features import PiecewiseConstantSignal, Real, Signal
from stgem.monitor.stl import STLRobustness
from stgem.sut import as_SystemUnderTest
from stgem.testsuitegenerator.gllmpro import LLMTestSuiteGenerator
from stgem.testsuitegenerator.gllmpro.llm_tsg import _build_output_features
from stgem.testsuitegenerator.parameters import get_LLM_parameters


def _sut_with_outputs(*outputs):
    def sut(x: Real(min_value=0, max_value=1)) -> outputs:
        raise AssertionError("Output metadata does not require executing the SUT")

    return as_SystemUnderTest(sut)


@pytest.mark.parametrize("minimum,maximum,expected_minimum,expected_maximum", [
    (-8, 12, -8.0, 12.0),
    (None, None, None, None),
    (-8, None, -8.0, None),
    (None, 12, None, 12.0),
    (float("-inf"), float("inf"), None, None),
    (float("-inf"), 12, None, 12.0),
    (-8, float("nan"), -8.0, None),
    pytest.param(0, 10**400, 0.0, None, id="unrepresentable-bound"),
])
def test_real_output_bounds_are_preserved_individually(
    minimum, maximum, expected_minimum, expected_maximum,
):
    output = Real("Response", min_value=minimum, max_value=maximum)

    metadata = _build_output_features(_sut_with_outputs(output))

    assert metadata == {
        "Response": {"type": "Real", "min": expected_minimum, "max": expected_maximum},
    }
    for bound in ("min", "max"):
        assert metadata["Response"][bound] is None or isinstance(metadata["Response"][bound], float)


def test_unbounded_signal_does_not_hide_later_scalar_outputs():
    sut = _sut_with_outputs(Signal("Trace"), Real("Response", min_value=-8, max_value=12))

    assert _build_output_features(sut) == {
        "Trace": {"type": "Signal", "min": None, "max": None},
        "Response": {"type": "Real", "min": -8.0, "max": 12.0},
    }


@pytest.mark.parametrize("minimum,maximum,expected_minimum,expected_maximum", [
    (-3, 7, -3.0, 7.0),
    (None, 7, None, 7.0),
    (-3, float("inf"), -3.0, None),
])
def test_signal_output_bounds_remain_available(
    minimum, maximum, expected_minimum, expected_maximum,
):
    sut = _sut_with_outputs(Signal("Trace", min_value=minimum, max_value=maximum))

    assert _build_output_features(sut) == {
        "Trace": {"type": "Signal", "min": expected_minimum, "max": expected_maximum},
    }


@pytest.mark.parametrize("minimum,maximum,expected_minimum,expected_maximum", [
    (-3, 7, -3.0, 7.0),
    (None, None, None, None),
])
def test_piecewise_output_keeps_control_points_and_durations(
    minimum, maximum, expected_minimum, expected_maximum,
):
    output = PiecewiseConstantSignal(
        name="Trace", piece_durations=[1, 2, 3], min_value=minimum, max_value=maximum,
    )

    assert _build_output_features(_sut_with_outputs(output)) == {
        "Trace": {
            "type": "PiecewiseConstantSignal",
            "min": expected_minimum,
            "max": expected_maximum,
            "control_point": 3,
            "duration": 6,
            "piece_durations": [1, 2, 3],
        },
    }


@pytest.mark.parametrize("alpha_renaming", [False, True])
def test_scalar_output_range_and_goal_use_the_selected_prompt_names(tmp_path, alpha_renaming):
    def scalar_system(Stimulus: Real(min_value=0, max_value=10)) -> Real(
        "Response", min_value=-8, max_value=12,
    ):
        raise AssertionError("Prompt construction does not require executing the SUT")

    sut = as_SystemUnderTest(scalar_system)
    formula = "(Response > -5) and (Stimulus < 10)"
    goal = STLRobustness(formula)
    original_formula = goal.formula
    original_variables = list(goal.formula_variables)
    parameters = get_LLM_parameters()
    parameters["client_parameters"].update({"model_type": "mock", "log_base_dir": str(tmp_path)})
    parameters["interface_aliasing"]["enabled"] = alpha_renaming
    tsg = LLMTestSuiteGenerator(sut=sut, goal=goal, parameters=parameters)

    tsg.initialize()
    prompt, _ = tsg.llm_loop.generator.prompt_builder.build_prompt(
        history=[], rejected=[], batch_size=1, run_seed=1,
        truncate_k=10, truncate_k_prime=0, total_budget=10, budget_remaining=10,
    )

    output_name = "OUT_1" if alpha_renaming else "Response"
    input_name = "IN_1" if alpha_renaming else "Stimulus"
    assert f"- {output_name}: type=Real min=-8.0 max=12.0" in prompt
    assert "(none provided)" not in prompt
    assert f"({output_name} > -5) and ({input_name} < 10)" in prompt
    output_explanations = prompt.split("Output explanations and usages:", 1)[1].split("Safety Property", 1)[0]
    assert "Real" in output_explanations and "scalar" in output_explanations
    assert "Signal" in output_explanations and "PiecewiseConstantSignal" in output_explanations
    assert f"Outputs in ({output_name})" in output_explanations
    if alpha_renaming:
        assert "Response" not in prompt
        assert "Stimulus" not in prompt
    else:
        assert "OUT_1" not in prompt
        assert "IN_1" not in prompt

    assert tsg.sut is sut
    assert tsg.goal is goal
    assert goal.formula is original_formula
    assert str(goal) == formula
    assert goal.formula_variables == original_variables
    assert sut.new_ifv().names == ["Stimulus"]
    assert sut.new_ofv().names == ["Response"]
    assert sut.new_ofv().feature("Response").range == [-8, 12]
    assert scalar_system.__annotations__["return"].name == "Response"

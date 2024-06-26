import math

from stgem.features import *
from stgem.task import as_ZeroLevelGenerator
from stgem.sut import as_SystemUnderTest
from stgem.generator.ogan import OGAN, OGAN_Model, ogan_parameters, ogan_model_parameters
from stgem.generator.wogan import WOGAN, WOGAN_Model, wogan_parameters, wogan_model_parameters
import json
from  stgem.util import merge_dictionary
from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal


def f1(
        x1: Real(min_value=0, max_value=2 * math.pi),
        x2: Real(min_value=0, max_value=2 * math.pi),
        x3: Real(min_value=0, max_value=2 * math.pi)) \
        -> Real("result", min_value=-10, max_value=300):
    result = 300 - 101 * (math.sin(x1) + math.sin(x2 * 2) + math.sin(x3 * 3))
    return result

def f2(
        x1: PiecewiseConstantSignal(min_value=0, max_value=1, piece_durations=[5] * 4, sampling_period=0.01),
        x2: PiecewiseConstantSignal(min_value=0, max_value=1, piece_durations=[5] * 4, sampling_period=0.01),
        x3: PiecewiseConstantSignal(min_value=0, max_value=1, piece_durations=[5] * 4, sampling_period=0.01)) \
        -> Real("result", min_value=-10, max_value=300):
    result = 0
    return result

def f3(
        x1: PiecewiseConstantSignal(min_value=0, max_value=1, piece_durations=[5] * 4, sampling_period=0.01),
        x2: FeatureVector(features=[
                  Signal(name='x21', min_value=0, max_value=10),
                  Signal(name='x22', min_value=0, max_value=10)
              ]),
        x3: PiecewiseConstantSignal(min_value=0, max_value=1, piece_durations=[5] * 4, sampling_period=0.01)) \
        -> Real("result", min_value=-10, max_value=300):
    result = 0
    return result



def test_case_nonsignal():
    sut = as_SystemUnderTest(f1)
    generator_ogan = 'OGAN'
    generator_ogan = as_ZeroLevelGenerator(generator_ogan, sut)

    assert generator_ogan.parameters == merge_dictionary(ogan_parameters["nonsignal"], OGAN.default_parameters), "Parameters do not match"
    assert generator_ogan.models[0].parameters == merge_dictionary(ogan_model_parameters["nonsignal"]["dense"], OGAN_Model.default_parameters), "Parameters do not match"

    generator_wogan = 'WOGAN'
    generator_wogan = as_ZeroLevelGenerator(generator_wogan, sut)

    assert generator_wogan.parameters == merge_dictionary(wogan_parameters["nonsignal"], WOGAN.default_parameters), "Parameters do not match"
    assert generator_wogan.models[0].parameters == merge_dictionary(wogan_model_parameters["nonsignal"], WOGAN_Model.default_parameters), "Parameters do not match"


def test_case_signal():
    sut = as_SystemUnderTest(f2)
    generator_ogan = 'OGAN'
    generator_ogan = as_ZeroLevelGenerator(generator_ogan, sut)

    assert generator_ogan.parameters == merge_dictionary(ogan_parameters["signal"], OGAN.default_parameters), "Parameters do not match"
    assert generator_ogan.models[0].parameters == merge_dictionary(ogan_model_parameters["signal"]["convolution"], OGAN_Model.default_parameters), "Parameters do not match"

    generator_wogan = 'WOGAN'
    generator_wogan = as_ZeroLevelGenerator(generator_wogan, sut)

    assert generator_wogan.parameters == merge_dictionary(wogan_parameters["signal"], WOGAN.default_parameters), "Parameters do not match"
    assert generator_wogan.models[0].parameters == merge_dictionary(wogan_model_parameters["signal"], WOGAN_Model.default_parameters), "Parameters do not match"


def test_case_mixed():
    sut = as_SystemUnderTest(f3)
    generator_ogan = 'OGAN'
    generator_ogan = as_ZeroLevelGenerator(generator_ogan, sut)

    assert generator_ogan.parameters == merge_dictionary(ogan_parameters["nonsignal"], OGAN.default_parameters), "Parameters do not match"
    assert generator_ogan.models[0].parameters == merge_dictionary(ogan_model_parameters["nonsignal"]["dense"], OGAN_Model.default_parameters), "Parameters do not match"

    generator_wogan = 'WOGAN'
    generator_wogan = as_ZeroLevelGenerator(generator_wogan, sut)

    assert generator_wogan.parameters == merge_dictionary(wogan_parameters["nonsignal"], WOGAN.default_parameters), "Parameters do not match"
    assert generator_wogan.models[0].parameters == merge_dictionary(wogan_model_parameters["nonsignal"], WOGAN_Model.default_parameters), "Parameters do not match"

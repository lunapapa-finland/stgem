from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal
from stgem.systems.fmu import FMU, extract_fmu_features
from stgem.task import falsify, generate_critical_tests


def test_fmu():
    sut = FMU(model_file='CoupledClutches.fmu',
              inputs=FeatureVector(features=[
                  PiecewiseConstantSignal(min_value=0, max_value=1, piece_durations=[5]*4,
                                          sampling_period=0.01)
                  ]),
              outputs=FeatureVector(features=[
                  Signal(name='o1', min_value=0, max_value=10),
                  Signal(name='o2', min_value=0, max_value=10),
                  Signal(name='o3', min_value=0, max_value=10),
                  Signal(name='o4', min_value=0, max_value=10)
                  ]))
    ce, all, tester = generate_critical_tests(
        sut=sut,
        formula='o1>0',
        n=10,
        generator='Random'
        # exploit_generator='Random'
    )
    print(all)

def test_extract_features():
    inputs, outputs = extract_fmu_features('CoupledClutches.fmu')
    print(inputs)
    print(outputs)
    assert len(inputs) == 1
    assert len(outputs) == 4
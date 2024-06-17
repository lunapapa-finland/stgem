from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal
from stgem.limit import ExecutionCount
from stgem.systems.apros import Apros
from stgem.task import generate_critical_tests

def test_apros():
    inputs = FeatureVector(features=[
        PiecewiseConstantSignal(name='PO08#PO11_TEMPERATURE', min_value=50, max_value=100, piece_durations=[5]*4, sampling_period=1),
        PiecewiseConstantSignal(name='PO08#PO11_PRESSURE', min_value=0, max_value=1, piece_durations=[5]*4, sampling_period=1),
    ])
    outputs = FeatureVector(features=[
        Signal(name='PO05#PO11_TEMPERATURE', min_value=0, max_value=150),
        Signal(name='PO05#PO11_PRESSURE', min_value=0, max_value=10),
    ])
    sut = Apros(inputs=inputs, outputs=outputs,model='Engine Cooling', apros_grpc_address='itlab07.abo.fi:11111')

    critical_tests, all_tests, tester = generate_critical_tests(
        sut=sut,
        formula='PO05#PO11_TEMPERATURE < 100',
        limit=ExecutionCount(10),
        generator='Random'
    )

if __name__ == '__main__':
    test_apros()
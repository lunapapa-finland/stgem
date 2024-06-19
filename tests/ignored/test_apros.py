import os

from stgem.features import FeatureVector, PiecewiseConstantSignal, Signal
from stgem.limit import ExecutionCount
from stgem.systems.apros import Apros
from stgem.task import generate_critical_tests


def test_apros():
    if os.getenv('APROS_GRPC_ADDRESS', "") == "":
        print("Set the enviroment variable APROS_GRPC_ADDRESS before running this test.")
        return

    inputs = FeatureVector(features=[
        PiecewiseConstantSignal(name='PO08#PO11_TEMPERATURE', min_value=50, max_value=100,
                                piece_durations=[6] * 5,
                                sampling_period=1),
        PiecewiseConstantSignal(name='PO08#PO11_PRESSURE', min_value=0.2, max_value=0.8,
                                piece_durations=[6] * 5,
                                sampling_period=1),
    ])
    outputs = FeatureVector(features=[
        Signal(name='PO05#PO11_TEMPERATURE', min_value=0, max_value=150),
        Signal(name='PO05#PO11_PRESSURE', min_value=0, max_value=10),
    ])
    sut = Apros(inputs=inputs, outputs=outputs, model='Engine Cooling', apros_grpc_address='itlab07.abo.fi:11111')

    critical_tests, all_tests, tester = generate_critical_tests(
        sut=sut,
        formula='always[0, 25] (eventually[0,5] (PO05#PO11_TEMPERATURE < 65))',
        limit=ExecutionCount(10),
        generator='WOGAN'
    )

    print(all_tests)

if __name__ == '__main__':
    test_apros()

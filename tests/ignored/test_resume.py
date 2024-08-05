import os
import random
import math

from stgem.features import FeatureVector, PiecewiseConstantSignal, Real, Signal
from stgem.limit import ExecutionCount
from stgem.systems.fmu import FMU
from stgem.task import generate_critical_tests
from tests.test_fmu import download_files

# def f(x1: Real(min_value=0, max_value=2 * math.pi),
#       x2: Real(min_value=0, max_value=2 * math.pi),
#       x3: Real(min_value=0, max_value=2 * math.pi)) \
#           -> Real('result', min_value=-10, max_value=300):
#     return 300 - 101 * (math.sin(x1) + math.sin(x2 * 2) + math.sin(x3 * 3))

def test_resume():
    files = list(filter(lambda x: x.endswith('.stgem'), os.listdir('partial')))
    file: str = random.choice(files)
    id = file.split('-')[0]

    download_files("data", [
        "https://github.com/modelica/fmi-cross-check/raw/master/fmus/2.0/cs/c-code/MapleSim/2018/CoupledClutches/CoupledClutches.fmu"])
    sut = FMU(model_file='data/CoupledClutches.fmu',
              inputs=FeatureVector(features=[
                  PiecewiseConstantSignal(name='input', min_value=0, max_value=1, piece_durations=[5] * 4,
                                          sampling_period=0.01)
              ]),
              outputs=FeatureVector(features=[
                  Signal(name='o1', min_value=0, max_value=10),
                  Signal(name='o2', min_value=0, max_value=10),
                  Signal(name='o3', min_value=0, max_value=10),
                  Signal(name='o4', min_value=0, max_value=10)
              ]))

    critical, all, tester = generate_critical_tests(
        sut=sut,
        formula='o1>0',
        limit=ExecutionCount(10),
        # generator='Random',
        resume=id,
    )
    print('\n\nAll results:')
    print(all)

if __name__ == '__main__':
    test_resume()
import time
import random
import math

from stgem.features import FeatureVector, PiecewiseConstantSignal, Real, Signal
from stgem.limit import ExecutionCount
from stgem.systems.fmu import FMU
from stgem.task import generate_critical_tests
from tests.test_fmu import download_files

def f1(x1: Real(min_value=0, max_value=2 * math.pi),
      x2: Real(min_value=0, max_value=2 * math.pi),
      x3: Real(min_value=0, max_value=2 * math.pi)) \
          -> Real('result', min_value=-10, max_value=300):
    if random.random() < 0.5:
        raise Exception('Whoops')
    return 300 - 101 * (math.sin(x1) + math.sin(x2 * 2) + math.sin(x3 * 3))

def f2(x1: Real(min_value=0, max_value=2 * math.pi),
      x2: Real(min_value=0, max_value=2 * math.pi),
      x3: Real(min_value=0, max_value=2 * math.pi)) \
          -> Real('result', min_value=-10, max_value=300):
    return 300 - 101 * (math.sin(x1) + math.sin(x2 * 2) + math.sin(x3 * 3))

def test_resume():
    try:
        critical, all, tester = generate_critical_tests(
            sut=f1,
            formula='result>0',
            limit=ExecutionCount(25)
        )
    except:
        print('Whoops')

    critical, all, tester = generate_critical_tests(
        sut=f2,
        formula='result>0',
        limit=ExecutionCount(25)
    )

    print('\n\nAll results:')
    print(all)

if __name__ == '__main__':
    test_resume()
import pandas as pd
from models.config import get_requirement, get_sut, benchmarks, requirements

from stgem.monitor.stl import STLRobustness
from stgem.task import falsify

def test_arch():
    # Test that all ARCH-COMP benchmarks work.
    for benchmark in benchmarks:
        if benchmark in ["AFC", "AT", "CC", "F16", "NN"]: continue
        for requirement in requirements[benchmark]:
            print(benchmark, requirement)
            formulas, strict_horizon_check, sampling_period, mode = get_requirement(benchmark, requirement)
            sut = get_sut(benchmark, mode)
            ce, all, tester = falsify(
                sut=sut,
                formula=formulas[0],
                limit=10,
                exploit_generator="Random",
                strict_horizon_check=strict_horizon_check,
                sampling_period=sampling_period
            )
        pd.set_option("display.max_rows", None)
        print(all)

def test_matlab():
    # Just test the Matlab class.
    formulas, strict_horizon_check, sampling_period, mode = get_requirement("AT", "AT1")
    sut = get_sut("AT")
    ce, all, tester = falsify(
        sut=sut,
        formula=formulas[0],
        limit=10,
        exploit_generator="Random",
        strict_horizon_check=strict_horizon_check,
        sampling_period=sampling_period
    )
    print(all)

if __name__ == "__main__":
    test_arch()
    test_matlab()

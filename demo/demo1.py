import math

from stgem.features import Real
from stgem.limit import ExecutionCount
from stgem.task import falsify


def f1(
        x1: Real(min_value=0, max_value=2 * math.pi),
        x2: Real(min_value=0, max_value=2 * math.pi),
        x3: Real(min_value=0, max_value=2 * math.pi)) \
        -> Real("result", min_value=-10, max_value=300): # noqa: F821
    result = 300 - 101 * (math.sin(x1) + math.sin(x2 * 2) + math.sin(x3 * 3))
    return result


falsify(f1, "result>0", limit=ExecutionCount(250))

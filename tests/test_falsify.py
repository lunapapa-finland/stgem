import math

from stgem.budget import WallTime, Executions
from stgem.features import Real
from stgem.task import falsify


def f1(
        x1: Real(min_value=0, max_value=2 * math.pi),
        x2: Real(min_value=0, max_value=2 * math.pi),
        x3: Real(min_value=0, max_value=2 * math.pi)) \
        -> Real("result", min_value=-10, max_value=300):
    result = 300 - 101 * (math.sin(x1) + math.sin(x2 * 2) + math.sin(x3 * 3))
    return result


def test_falsify():
    # run for 10 seconds
    falsify(f1, "result>0", budget=WallTime(10) & Executions(1000))


def test_falsifyUsingRandom():
    falsify(f1, "result>0", 100, exploit_generator="Random")


def test_falsifyUsingOGAN():
    falsify(f1, "result>0", 200, exploit_generator="OGAN")


def test_falsifyUsingWOGAN():
    falsify(f1, "result>0", 100, exploit_generator="WOGAN")

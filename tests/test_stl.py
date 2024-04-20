from stgem.features import FeatureVector, Real, Signal
from stgem.monitor.stl import robustness
import pandas as pd
import numpy as np

def test_1():
    d = {
        "x1": 0,
        "x2": 10,
        "x3": 20
    }

    assert robustness(d, "x1 > -10 and x2 < 15") == 5.0

def test_2():
    f=  FeatureVector(features=[
        Real("x1", min_value=0, max_value=10),
        Real("x2", min_value=0, max_value=20),
        Real("x3",  min_value=0, max_value=30)
        ])._set([5,3,10])

    assert robustness(f, "x1>-10 and x2 < 15", scale= True) == 0.8
    assert robustness(f, "not (x1>-10 and x2 < 15)", scale= True) == 0

    assert robustness(f, "x1>-10 and x2 < 15", scale= False) == 12.0
    assert robustness(f, "not (x1>-10 and x2 < 15)", scale= False) == -12.0

def test_s1():
    f=  FeatureVector(features=[
        Signal(name="x1", min_value=0, max_value=10),
        Signal(name="x2", min_value=0, max_value=10),
        ])._set([ [0,1,2,3,4,5], [5,4,3,2,1,0]])

    assert robustness(f, "always[0,2] (x1 <= 4 ) and (x2>3)") == 0.5

def test_s2():
        d = {
            "s1": [[4.0, 6.0, 2.0, 8.0, -1.0], [0.0, 0.5, 1.0, 1.5, 2.0]],
            "s2": [[3.0, 6.0, 1.0, 0.5,  3.0], [0.0, 0.5, 1.0, 1.5, 2.0]]
        }
        assert robustness(d, "always[0,1] (s1 >= 0 and s2 >= 0)") == 1.0


def test_s3():
    d = {
        "s1": [4.0, 6.0, 2.0, 8.0, -1.0],
        "s2": [3.0, 6.0, 1.0, 0.5, 3.0]
    }
    assert robustness(d, "always[0,1] (s1 >= 0 and s2 >= 0)") == 3.0

def test_s4():
    data = pd.read_csv("data/stl_at.csv")
    time = data["time"].tolist()
    speed = data["SPEED"].tolist()
    rpm = data["RPM"].tolist()

    d = {
        "SPEED": [speed,time],
        "RPM":  [rpm,time],
    }

    specification = "(always[0,30] RPM <= 3000) -> (always[0,4] SPEED <= 35)"
    correct_robustness = -4.55048
    assert abs(robustness(d, specification) - correct_robustness) < 1e-5

    specification = "(always[0,30] RPM <= 3000) -> (always[0,8] SPEED < 50)"
    correct_robustness = 4.936960098864567
    assert abs(robustness(d, specification) - correct_robustness) < 1e-5

    specification = "(always[0,30] RPM <= 3000) -> (always[0,20] SPEED < 65)"
    correct_robustness = 19.936958
    assert abs(robustness(d, specification) - correct_robustness) < 1e-5

    specification = "SPEED < 2.10 until[0.1,0.2] RPM > 2000"
    correct_robustness = 0.0033535970602489584
    assert abs(robustness(d, specification) - correct_robustness) < 1e-5

    s3 = 10000 * np.ones_like(speed)

    d = {
        "SPEED": [speed, time],
        "RPM": [rpm, time],
        "VERUM" : [s3, time]
    }
    specification = "(not (VERUM until[0,30] RPM > 3000)) -> (not (VERUM until[0,4] SPEED > 35))"
    correct_robustness = -4.55048

    assert abs(robustness(d, specification) - correct_robustness) < 1e-5

from stgem.task import falsify

def test_s5():
    def f1( x: Signal(samples=6, min_value=0, max_value=10) ) \
            -> Signal(name="y",min_value=0, max_value=20):
        return np.array(x)*2

    f = falsify(f1,"always[0,4] y<19", n=50)

from stgem.features import FeatureVector, Real, Signal
from stgem.monitor.stl import robustness
import pandas as pd
import numpy as np

def test_1():
    d = {
        "x1": 0,
        "x2": 10,
        "x3": 20
    }

    assert robustness(d, "x1 > -10 and x2 < 15") == 5.0

def test_2():
    f=  FeatureVector(features=[
        Real("x1", min_value=0, max_value=10),
        Real("x2", min_value=0, max_value=20),
        Real("x3",  min_value=0, max_value=30)
        ])._set([5,3,10])

    assert robustness(f, "x1>-10 and x2 < 15", scale= True) == 0.8
    assert robustness(f, "not (x1>-10 and x2 < 15)", scale= True) == 0

    assert robustness(f, "x1>-10 and x2 < 15", scale= False) == 12.0
    assert robustness(f, "not (x1>-10 and x2 < 15)", scale= False) == -12.0

def test_s1():
    f=  FeatureVector(features=[
        Signal(name="x1", min_value=0, max_value=10),
        Signal(name="x2", min_value=0, max_value=10),
        ])._set([ [0,1,2,3,4,5], [5,4,3,2,1,0]])

    assert robustness(f, "always[0,2] (x1 <= 4 ) and (x2>3)") == 0.5

def test_s2():
        d = {
            "s1": [[4.0, 6.0, 2.0, 8.0, -1.0], [0.0, 0.5, 1.0, 1.5, 2.0]],
            "s2": [[3.0, 6.0, 1.0, 0.5,  3.0], [0.0, 0.5, 1.0, 1.5, 2.0]]
        }
        assert robustness(d, "always[0,1] (s1 >= 0 and s2 >= 0)") == 1.0


def test_s3():
    d = {
        "s1": [4.0, 6.0, 2.0, 8.0, -1.0],
        "s2": [3.0, 6.0, 1.0, 0.5, 3.0]
    }
    assert robustness(d, "always[0,1] (s1 >= 0 and s2 >= 0)") == 3.0

def test_s4():
    data = pd.read_csv("data/stl_at.csv")
    time = data["time"].tolist()
    speed = data["SPEED"].tolist()
    rpm = data["RPM"].tolist()

    d = {
        "SPEED": [speed,time],
        "RPM":  [rpm,time],
    }

    specification = "(always[0,30] RPM <= 3000) -> (always[0,4] SPEED <= 35)"
    correct_robustness = -4.55048
    assert abs(robustness(d, specification) - correct_robustness) < 1e-5

    specification = "(always[0,30] RPM <= 3000) -> (always[0,8] SPEED < 50)"
    correct_robustness = 4.936960098864567
    assert abs(robustness(d, specification) - correct_robustness) < 1e-5

    specification = "(always[0,30] RPM <= 3000) -> (always[0,20] SPEED < 65)"
    correct_robustness = 19.936958
    assert abs(robustness(d, specification) - correct_robustness) < 1e-5

    specification = "SPEED < 2.10 until[0.1,0.2] RPM > 2000"
    correct_robustness = 0.0033535970602489584
    assert abs(robustness(d, specification) - correct_robustness) < 1e-5

    s3 = 10000 * np.ones_like(speed)

    d = {
        "SPEED": [speed, time],
        "RPM": [rpm, time],
        "VERUM" : [s3, time]
    }
    specification = "(not (VERUM until[0,30] RPM > 3000)) -> (not (VERUM until[0,4] SPEED > 35))"
    correct_robustness = -4.55048

    assert abs(robustness(d, specification) - correct_robustness) < 1e-5

from stgem.task import falsify

def test_s5():
    def f1( x: Signal(samples=6, min_value=0, max_value=10) ) \
            -> Signal(name="y",min_value=0, max_value=20):
        return np.array(x)*2

    f = falsify(f1,"always[0,4] y<19", n=50)


def test_s6():
    def f1( x: Signal(samples=6, min_value=0, max_value=10) ) \
            -> FeatureVector(features=[
                 Signal(name="y",min_value=0, max_value=20),
                 Signal(name="z", min_value=0, max_value=30)
                             ]):
        return [np.array(x)*2, np.array(x*3)]

    f = falsify(f1,"always[0,4] y<19 and z < 25", n=50)


def test_s7():
    def f1( x: Signal(samples=6, min_value=0, max_value=10) ) \
            -> Signal(name="y",min_value=0, max_value=20):
        r=[]
        for e in x:
            r.append(e*2)
        return r

    f = falsify(f1,"always[0,4] y<19", n=50)


def test_s8():
    def f1( x: Signal(samples=6, min_value=0, max_value=10) ) \
            -> FeatureVector(features=[
                 Signal(name="y",min_value=0, max_value=20),
                 Signal(name="z", min_value=0, max_value=30)
                             ]):
        r1 = []
        r2= []
        for e in x:
            r1.append(e * 2)
            r2.append(e*3)
        return [r1,r2]

    f = falsify(f1,"always[0,4] y<19 and z < 25", n=50)

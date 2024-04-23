import copy, unittest, traceback

import numpy as np
import pandas as pd

from stgem.features import FeatureVector, Real, Signal
from stgem.monitor.stl import STLRobustness, robustness
import stgem.monitor.pystl.robustness as STL

class TestSTL(unittest.TestCase):

    def test_moving_window(self):
        # Test the moving window from pystl.
        # ---------------------------------------------------------------------
        sequence = [2, 1, 2, 3, 4, 5, 6, 7, 0, 9]
        window = STL.Window(sequence)
        assert window.update(10, 15) == -1
        assert window.update(-5, -2) == -1
        assert window.update(9, 15) == 9
        assert window.update(8, 14) == 8
        assert window.update(7, 10) == 8
        assert window.update(7, 8) == 7
        assert window.update(4, 6) == 4
        assert window.update(0, 5) == 1
        assert window.update(0, 4) == 1
        assert window.update(2, 4) == 2
        assert window.update(1, 6) == 1
        assert window.update(3, 8) == 3
        assert window.update(1, 9) == 8
        assert window.update(2, 8) == 2

    def test_dict(self):
        # Test robustness computation with dictionaries.
        # ---------------------------------------------------------------------
        # Conversion from scalar, no ranges.
        d = {
            "x1": 0,
            "x2": 10,
            "x3": 20
        }
        formula = "x1 > -10 and x2 < 15"
        monitor = STLRobustness(formula)
        assert monitor(d) == 5.0
        try:
            monitor(d, scale=True) == 5.0
        except Exception as E:
            if not E.args[0] == "Scaling of robustness values requested but no scale available.":
                traceback.print_exc()
                raise

        # ---------------------------------------------------------------------
        # No conversion, no ranges.
        d = {
            "s1": [[0.0, 0.5, 1.0, 1.5, 2.0], [4.0, 6.0, 2.0, 8.0, -1.0]],
            "s2": [[0.0, 0.5, 1.0, 1.5, 2.0], [3.0, 6.0, 1.0, 0.5, 3.0]]
        }
        formula = "always[0,1] (s1 >= 0 and s2 >= 0)"
        monitor = STLRobustness(formula)
        assert monitor(d) == 1.0

        # ---------------------------------------------------------------------
        # No conversion, scaled.
        d = {
            "s1": [[0.0, 0.5, 1.0, 1.5, 2.0], [4.0, 6.0, 2.0, 8.0, -1.0], [-1, 8]],
            "s2": [[0.0, 0.5, 1.0, 1.5, 2.0], [3.0, 6.0, 1.0, 0.5, 3.0], [0, 8]]
        }
        formula = "always[0,1] (s1 >= 0 and s2 >= 0)"
        monitor = STLRobustness(formula)
        assert monitor(d, scale=False) == 1.0
        assert monitor(d, scale=True) == 0.125

        # ---------------------------------------------------------------------
        # One monitor, changing ranges.
        d1 = {
            "s1": [[0.0, 0.5, 1.0, 1.5, 2.0], [4.0, 6.0, 2.0, 8.0, -1.0], [-1, 8]],
            "s2": [[0.0, 0.5, 1.0, 1.5, 2.0], [3.0, 6.0, 1.0, 0.5, 3.0], [0, 8]]
        }
        d2 = copy.deepcopy(d1)
        d2["s2"][2] = [0, 16]
        formula = "always[0,1] (s1 >= 0 and s2 >= 0)"
        monitor = STLRobustness(formula)
        assert monitor(d1, scale=False) == 1.0
        assert monitor(d1, scale=True) == 0.125
        assert monitor(d2, scale=False) == 1.0
        assert monitor(d2, scale=True) == 0.0625

    def test_feature_vectors(self):
        # Test robustness computation with feature vectors.
        # ---------------------------------------------------------------------
        # No signals.
        f = FeatureVector(features=[
            Real("x1", min_value=0, max_value=10),
            Real("x2", min_value=0, max_value=20),
            Real("x3", min_value=0, max_value=30)
        ])._set([5, 3, 10])

        formula = "x1 > -10 and x2 < 15"
        monitor = STLRobustness(formula)
        assert monitor(f, scale=False) == 12
        assert monitor(f, scale=True) == 0.8
        monitor = STLRobustness("not ({})".format(formula))
        assert monitor(f, scale=False) == -12
        assert monitor(f, scale=True) == 0

        # ---------------------------------------------------------------------
        # Signals.
        f = FeatureVector(features=[
            Signal(name="x1", min_value=0, max_value=10),
            Signal(name="x2", min_value=0, max_value=10),
        ])._set([[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]])

        formula = "always[0,2] ( (x1 <= 4) and (x2 > 3) )"
        monitor = STLRobustness(formula)
        assert monitor(f, scale=False) == 0.0
        assert monitor(f, scale=True) == 0.0

    def test_stl(self):
        # Test the STL implementation with more complicated precomputed data.
        # ---------------------------------------------------------------------
        data = pd.read_csv("data/stl_at.csv")
        time = data["time"].tolist()
        speed = data["SPEED"].tolist()
        rpm = data["RPM"].tolist()

        d = {
            "SPEED": [time, speed],
            "RPM": [time, rpm]
        }

        # Error tolerance.
        eps = 1e-5

        formula = "(always[0,30] RPM <= 3000) -> (always[0,4] SPEED <= 35)"
        correct_robustness = -4.55048
        monitor = STLRobustness(formula)
        assert abs(monitor(d) - correct_robustness) < eps

        formula = "(always[0,30] RPM <= 3000) -> (always[0,8] SPEED < 50)"
        correct_robustness = 4.936960098864567
        monitor = STLRobustness(formula)
        assert abs(monitor(d) - correct_robustness) < eps

        formula = "(always[0,30] RPM <= 3000) -> (always[0,20] SPEED < 65)"
        correct_robustness = 19.936958
        monitor = STLRobustness(formula)
        assert abs(monitor(d) - correct_robustness) < eps

        formula = "SPEED < 2.10 until[0.1,0.2] RPM > 2000"
        correct_robustness = 0.0033535970602489584
        monitor = STLRobustness(formula)
        assert abs(monitor(d) - correct_robustness) < eps

        s3 = 10000*np.ones_like(speed)

        d = {
            "SPEED": [time, speed],
            "RPM": [time, rpm],
            "VERUM": [time, s3]
        }

        formula = "(not (VERUM until[0,30] RPM > 3000)) -> (not (VERUM until[0,4] SPEED > 35))"
        correct_robustness = -4.55048
        monitor = STLRobustness(formula)
        assert abs(monitor(d) - correct_robustness) < eps

if __name__ == "__main__":
    unittest.main()


import traceback
import unittest

from stgem.features import *


class TestSTL(unittest.TestCase):

    def test_fv(self):
        fv = FeatureVector(name="FV",
                           features=[
                               Real("e1", -100, 100),
                               Real("e2", 100, 200),
                               FeatureVector(name="e3",
                                             features=[
                                                 Real("d1", -100, 100),
                                                 Real("d2", 100, 200),
                                             ]),
                               Real("e4", 0, 500),
                           ])

        # TODO: Test what happens when no values have been set.
        # TODO: Test for setting values outside of the designated ranges.

        fv._set([-100, 150, [50, 175], 250])

        # Check for feature existence.
        assert "e1" in fv
        assert "foo" not in fv

        # Check for feature values.
        assert fv.e1 == -100
        assert fv["e1"] == -100
        assert fv.e3.d1 == 50
        assert fv["e3.d1"] == 50
        try:
            fv[0]
        except Exception as E:
            if not E.args[0] == "Feature names should be strings.":
                traceback.print_exc()
                raise

        # Check setting feature values.


def test_features1():
    vt = FeatureVector(values=[-100, 150, 500], features=[
        Real("e1", -100, 100),
        Real("e2", 100, 200),
        Real("e3", 0, 500),
    ])

    assert vt._dimension == 3

    assert np.array_equal(vt._as_normalized_array(), np.array([-1, 0, 1]))


def test_features2():
    v2 = FeatureVector(name="V", features=[
        Real("e1", -100, 100),
        Real("e2", 100, 200),
        FeatureVector(name="e3", features=[
            Real("e3e1", -100, 100),
            Real("e3e2", 100, 200),
        ]),
        Real("e4", 0, 500),
    ])

    assert v2._dimension == 5
    v2._set([-100, 150, [50, 175], 250])
    print(v2._as_normalized_array())
    assert np.array_equal(v2._as_normalized_array(), np.array([-1, 0, 0.5, 0.5, 0]))

    assert v2.e1 == -100
    assert v2.e3.e3e1 == 50

    v2.e1 = 100
    assert v2.e1 == 100
    print(v2._as_normalized_array())
    assert np.array_equal(v2._as_normalized_array(), np.array([1, 0, 0.5, 0.5, 0]))

    v2.e3.e3e1 = -100
    assert v2.e3.e3e1 == -100
    print(v2._as_normalized_array())
    assert np.array_equal(v2._as_normalized_array(), np.array([1, 0, -1, 0.5, 0]))

    v2["e1"] = 110
    # clipping!
    assert v2["e1"] == 100
    v2.e1 = -500
    # clipping!
    assert v2.e1 == -100

    v2["e3.e3e1"] = -90
    assert v2["e3.e3e1"] == -90


def test_features3():
    Obstacle = FeatureVector(features=[
        Real("x", -100, 100),
        Real("y", -100, 100),
        Real("length", 0, 200),
        Real("angle", 0, 360),
    ])

    fvuav = FeatureVector(features=[
        Obstacle("obstacle1"),
        Obstacle("obstacle2"),
        Obstacle("obstacle3")

    ])

    assert fvuav._dimension == 12
    fvuav.obstacle1.x = 100
    fvuav.obstacle1.y = 100
    fvuav.obstacle2.x = 0
    fvuav.obstacle2.y = 0
    print()
    expect = np.array([1., 1., -1., -1., 0., 0., -1., -1., -1., -1., -1., -1.])
    print(fvuav._as_normalized_array(), "==")
    print(expect, end="")
    assert np.array_equal(fvuav._as_normalized_array(), expect)


# TODO: Test categorial and integer features

def test_signal1():
    # TODO Implement Signals

    v3 = FeatureVector(name="V", features=[
        Real("e1", -100, 100),
        Real("e2", 100, 200),
        Signal(name="e3", N_control_points=2, min_value=-100, max_value=100),
        Real("e4", 0, 500),
    ])._set([-100, 150, [[1, 2], [50, 50]], 250])

    print(v3._values)
    assert np.array_equal(v3._as_normalized_array(), np.array([-1, 0, 0.5, 0.5, 0]))

    v3._set(v3._from_normalized_value([-1, 0, 1, 1, 0]))
    assert np.array_equal(v3._as_normalized_array(), np.array([-1, 0, 1, 1, 0]))

    assert v3.e1 == -100
    v3.e1 = 21
    assert v3.e1 == 21
    assert v3[0] == 21

    print(v3.e1, v3.e2, v3.e3, v3.e3[0], v3.e4)


def test_signal2():
    fvt = FeatureVector(name="car", features=[
        Signal(name="GAS", min_value=0, max_value=5, N_control_points=10),
        Signal(name="BREAK", min_value=0, max_value=5, N_control_points=10),
    ])

    print(fvt._as_normalized_array())


def test_synthesize():
    fv = FeatureVector(
        name="inputs",
        features=[
            PiecewiseConstantSignal(
                name="THROTTLE",
                min_value=0,
                max_value=100,
                piece_durations=[5]*6,
                sampling_period=0.01
                ),
            PiecewiseConstantSignal(
                name="BRAKE",
                min_value=0,
                max_value=325,
                piece_durations=[5]*6,
                sampling_period=0.1
                )
        ]
    )
    fv._set([[1,2,3,4,5,6], [6,5,4,3,2,1]])

    t, v = fv.feature("THROTTLE").synthesize_raw_signal(fv["THROTTLE"])
    assert len(t) == int(30 / 0.01) + 1
    assert t[0] == 0
    assert t[-1] == 30
    for i in range(6):
        assert v[int(i*5/0.01)] == i + 1
    return

    t, v = fv.feature("BRAKE").synthesize_raw_signal(fv["BRAKE"])
    assert len(t) == int(30 / 0.1) + 1
    assert t[0] == 0
    assert t[-1] == 30
    for i in range(6):
        assert v[int(i*5/0.01)] == 6 - i

def test_iteration():
    fv = FeatureVector(features=[
        Real('v1'),
        Real('v2')
    ])
    for feature in fv:
        assert isinstance(feature, Real)

def test_integer():
    fv = FeatureVector(features=[
        Integer('v1', 10),
        Integer('v2', 10),
        Integer('v3', 10),
        Integer('v4', 10),
    ])
    fv._set([5, 0, -1, 11])

    assert fv.v1 == 5
    assert fv.v2 == 0
    assert fv.v3 == 0
    assert fv.v4 == 10

    assert np.array_equal(fv._as_normalized_array(), np.array([0, -1, -1, 1]))

    fv._set([0.5, 1.25, 0, 25])
    assert fv.v1 == 0
    assert fv.v2 == 1
    assert fv.v3 == 0
    assert fv.v4 == 10

def test_categorical():
    cat = Categorical(['ONE', 'TWO', 'THREE'])
    fv = FeatureVector(features=[
        Categorical(['ONE', 'TWO', 'THREE']),
        Categorical([1, 2, 3]),
        Categorical([-1, 0, 1]),
    ])
    fv._set(['ONE', 2, 1])

    assert fv[0] == 'ONE'
    assert np.array_equal(fv._as_normalized_array(), np.array([-1, 0, 1]))

    try:
        fv._set(['ONE', 3, 'FOUR'])
        assert False, 'FOUR should not be a valid value'
    except ValueError:
        pass

    assert cat._from_normalized_value(0.5) == 'TWO'

if __name__ == "__main__":
    unittest.main()


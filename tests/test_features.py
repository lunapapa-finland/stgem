from stgem.features import *


def test_features1():
    vt = FeatureVector(values=[-100, 150, 500], features=[
        Real("e1", -100, 100),
        Real("e2", 100, 200),
        Real("e3", 0, 500),
    ])

    assert vt._dimension ==3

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

def test_features3():
    Obstacle= FeatureVector(features=[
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
    expect=np.array([1., 1., -1., -1., 0., 0., -1., -1., -1., -1., -1., -1.])
    print(fvuav._as_normalized_array(), "==")
    print(expect, end="")
    assert np.array_equal(fvuav._as_normalized_array(),expect)
    print(" OK")

# TODO: Test categorial and integer features

# TODO: Test Feature Vector as Python Function parameter
def todo_stest_features2():
    # TODO Implement Signals

    vt3 = FeatureVector(name="V", components=[
        Real("e1", -100, 100),
        Real("e2", 100, 200),
        SignalType(name="e3", samples=2, min_value=-100, max_value=100),
        Real("e4", 0, 500),
    ])

    v3 = VectorValue(values=[-100, 150, SignalValue([50, 50], [1, 1]), 250], vtype=vt3)

    assert np.array_equal(v3.as_normalized_array(), np.array([-1, 0, 0.5, 0.5, 0]))

    assert v3.e1 == -100
    v3.e1=21
    assert v3.e1 == 21
    assert v3[0] == 21

    print(v3.e1, v3.e2, v3.e3, v3.e3[0], v3.e4)

    fvt = Vector(name="car", components=[
        SignalType("GAS", 5, 0, 200),
        SignalType("BREAK", 5, 0, 200),
    ])

    ObstacleType = Vector(components=[
                        Real("x", -100, 100),
                        Real("y", -100, 100),
                        Real("length", 0, 200),
                        Real("angle", 0, 360),
                    ])

    fvt_uav = Vector(name="uav_test", components=[
        ObstacleType("obstacle1"),
        ObstacleType("obstacle2"),
        ObstacleType("obstacle3")

    ])

    v=VectorValue(vtype=fvt_uav)
    v.obstacle1.x=100


    vt.dimension_normalized_array()

    v.from_normalized_aray()

    v.as_normalized_array()

    fv = Vector(name="uav_test", components=[
        Real("x1", -100, 100),
        Real("y1", -100, 100),
        Real("length1", 0, 200),
        Real("x2", -100, 100),
        Real("y2", -100, 100),
        Real("length2", 0, 200),
        Real("x3", -100, 100),
        Real("y3", -100, 100),
        Real("length3", 0, 200),
    ])

    v= fv.from_normalized_array(t_from_wogan)

    v.x1
    v.y1

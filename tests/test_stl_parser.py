from stgem.monitor.stl import STLRobustness


def test_stl_parser():
    r = STLRobustness("x>0")
    r = STLRobustness("x>0 and y>10")
    r = STLRobustness("x>0 and y>10 and z>10")
    r = STLRobustness("(x>0) and y>10 and z>10")
    r = STLRobustness("(x>0 and (y>10 and (z>10)))")
    r = STLRobustness("not(x>0 and y<10)")
    r = STLRobustness("not(not(x>0 and y<10))")
    # failing tests
    r = STLRobustness("x>0 or y<0")
    r = STLRobustness("(x>0) or (y<0)")

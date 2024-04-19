from stgem.monitor.stlrobustness import STLRobustness


def robustness(requirement):
    monitor = STLRobustness(requirement, scale=True)
    return monitor

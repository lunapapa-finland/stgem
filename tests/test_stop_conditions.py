from stgem.stop_conditions import *

eps = 1e-5

def test_resources():
    # Test resources.
    resource = TestCount(5)
    assert not resource.finished()
    resource.add("executed_tests")
    assert not resource.finished()
    assert abs(resource.remaining() - 0.8) < eps
    resource.add("executed_tests", 3)
    assert abs(resource.remaining() - 0.2) < eps
    resource.add("executed_tests", 1)
    assert resource.finished()

    limits = {
        "training_time": 5
    }
    resource = Resource(limits)
    assert not resource.finished()
    resource.add("training_time", 2.5)
    assert (resource.remaining() - 0.5) < eps
    resource.add("executed_tests", 1000)
    assert (resource.remaining() - 0.5) < eps

    # TODO: Test wall time.

def test_goals():
    # Test goals.
    goal = CriticalTestCount(5)
    assert not goal.finished()
    goal.add("critical_test_count")
    assert not goal.finished()
    assert abs(goal.remaining() - 0.8) < eps
    goal.add("critical_test_count", 3)
    assert abs(resource.remaining() - 0.2) < eps
    goal.add("training_time")
    assert abs(resource.remaining() - 0.2) < eps
    resource.add("executed_tests", 1)
    assert resource.finished()

def test_limits():
    # Test limits.
    resource = TestCount(5)
    new_limits = {
        "executed_tests": 8
    }
    resource.update_limits(new_limits)
    resource.add("executed_tests", 5)
    assert not resource.finished()
    new_limits = {
        "executed_tests": 4
    }
    try:
        resource.update_limits(new_limits)
        assert False
    except ValueError:
        pass
    resource.add("executed_tests", 3)
    assert resource.finished()

def test_combined_stop_conditions():
    # Test combined stop conditions.
    # TODO: Test combined goals.

    resource = TestCount(5)
    goal = CriticalTestCount(2)
    stop_condition = resource & goal

    assert isinstance(stop_condition, CombinedStopCondition)

    stop_condition.add("executed_tests", 1)
    stop_condition.add("critical_test_count", 1)
    assert not stop_condition.finished()
    assert abs(stop_condition.remaining() - 0.5) < eps
    assert abs(stop_condition.resources_remaining() - 0.8) < eps
    assert abs(stop_condition.goals_remaining() - 0.5) < eps

if __name__ == "__main__":
    test_combined_stop_conditions()


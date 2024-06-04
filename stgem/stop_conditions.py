import math
import time

from stgem import config

class StopCondition:
    """Class for keeping track of quantities that represent available resources
    or achievement of goals. The assumption is that each quantity is initially
    0 and it has a positive upper limit. A quantity is updated by adding to its
    value by an external call or it is updated automatically. The remaining
    quantity is reported as a number in [0,1] scaled according to the specified
    limits. The overall remaining quantity is the minimum remaining quantity
    value."""

    default_quantities = []

    def __init__(self, limits: dict[str, float | int] = None):
        # Setup the quantities and their initial values.
        self.quantities = {q: 0 for q in self.default_quantities}
        # Setup default quantity limits to be from 0 to infinity.
        self.limits = {q:math.inf for q in self.quantities}

        # Setup default reporting functions. These functions can be used to
        # compute more complex relations than just returning the quantity
        # value. This is mainly used for implementing the wall time quantity.
        def make_func(q):
            # This is to work around Python variable scoping.
            return lambda quantities: quantities[q]
        self.report = {q:make_func(q) for q in self.quantities}

        # Set up the limits if available.
        if limits is not None:
            self.update_limits(limits)

    def __and__(self, other):
        if isinstance(other, CombinedStopCondition):
            stop_conditions = [self] + other.get_stop_conditions()
        elif isinstance(other, StopCondition):
            stop_conditions = [self] + [other]
        else:
            raise ValueError("Unsupported type '{}' to be combined with a StopCondition.".format(type(other)))

        return CombinedStopCondition(stop_conditions)

    def start(self):
        pass
        
    def update_limits(self, limits: dict[str, float | int]):
        # Force a configured upper limit if configured. This is useful for
        # faster debunning.
        if __debug__ and config.force_maximum_limit > 0:
            for k, v in limits.items():
                if v > config.force_maximum_limit:
                    limits[k] = config.force_maximum_limit

        for quantity, limit in limits.items():
            if quantity in self.quantities and limit < self.quantities[quantity]:
                raise ValueError("Cannot update quantity limit from '{}' to '{}' since it is below the current value '{}'.".format(quantity, limit, self.quantities[quantity]))

            # If the quantity does not exist, we add it here. This can thus be
            # used to add new quantities on top of the default ones.
            if quantity not in self.quantities:
                self.quantities[quantity] = 0

            self.limits[quantity] = limit

    def add(self, quantity: str, amount: float | int = 1):
        # We do not want to check here that amount is positive as decrementing
        # by allowing the addition of a negative allows some flexibility for
        # the user. The method used returns reasonable values even in the
        # prosence of nonpositive value.
        if quantity in self.quantities:
            new_value = self.quantities[quantity] + amount
            if new_value < 0:
                raise ValueError("Adding a value to a quantity cannot make it negative.")
            self.quantities[quantity] = new_value

    def used(self):
        """Return for each quantity a number in [0,1] indicating how much of the
        quantity has been used."""

        result = {}
        for quantity in self.quantities:
            start = 0
            end = self.limits[quantity]
            value = self.report[quantity](self.quantities)
            if value >= start:
                used = min(1, (value - start) / (end - start))
            else:
                used = 0.0

            result[quantity] = used

        return result

    def remaining(self):
        """Return the minimum amount of quantity remaining among all quantities
        as a number in [0,1]."""

        return 1 - max(self.used().values())

    def resources_remaining(self):
        return 1.0

    def goals_remaining(self):
        return 1.0

    def finished(self):
        """Returns True if any of the quantities is used up."""

        return self.remaining() == 0


class Resource(StopCondition):
    """Class for keeping track of available resources for test heuristics. A
    resource must either be consumed by an external call or it is consumed
    automatically.

    The following resources need to be consumed by an external call:

    generated_tests: How many tests have been generated?
    executed_tests: How many tests have been executed?
    execution_time: How much execution time has passed?
    generation_time: How much generation time has passed?
    training_time: How much training time has passed?

    The following quantity is automatically consumed:

    wall_time: How much wall time has passed since the method start was called?"""


    default_quantities = ["generated_tests", "executed_tests", "execution_time", "generation_time", "training_time", "wall_time"]

    def __init__(self, limits: dict[str, float | int] = None):
        super().__init__(limits)

        # Set up (automatic) wall time reporting. We start automatic wall time
        # consumption only when the start method has been called.
        self.initial_wall_time = None
        self.report["wall_time"] = lambda quantities: time.perf_counter() - self.initial_wall_time if self.initial_wall_time is not None else 0

    def start(self):
        if self.initial_wall_time is None:
            self.initial_wall_time = time.perf_counter()
 
    def resources_remaining(self):
        return self.remaining()


class Goal(StopCondition):
    """TODO"""

    default_quantities = ["critical_test_count"]

    def goals_remaining(self):
        return self.remaining()


class CombinedStopCondition(StopCondition):
    """This class merely combines together several StopCondition objects that
    result when the &-operation is used. This class ensures that Resource
    objects and Goal objects are kept separate so that their remaining
    quantities can separately be queried using the methods resources_remaining
    and goals_remaining."""

    def __init__(self, stop_conditions: list):
        if len(stop_conditions) == 0:
            raise ValueError("No StopCondition objects specified.")

        self.resources = []
        self.goals = []
        for stop_condition in stop_conditions:
            if isinstance(stop_condition, Resource):
                self.resources.append(stop_condition)
            elif isinstance(stop_condition, Goal):
                self.goals.append(stop_condition)
            else:
                raise ValueError("Combined stop conditions can only be Resource objects or Goal objects.")

    def __and__(self, other):
        if isinstance(other, CombinedStopCondition):
            stop_conditions = self.get_stop_conditions() + other.get_stop_conditions()
        elif isinstance(other, StopCondition):
            stop_conditions = self.get_stop_conditions() + [other]
        else:
            raise ValueError("Unsupported type '{}' to be combined with a StopCondition.".format(type(other)))

        return CombinedStopCondition(stop_conditions)

    def start(self):
        for stop_condition in self.resources + self.goals:
            stop_condition.start()
 
    def update_limits(self, limits: dict[str, float | int]):
        for stop_condition in self.resources + self.goals:
            stop_condition.update_limits(limits)

    def get_stop_conditions(self):
        return self.resources + self.goals

    def add(self, quantity: str, amount: float | int = 1):
        for stop_condition in self.resources + self.goals:
            stop_condition.add(quantity, amount)

    def _used(self, stop_conditions):
        result = {}
        for stop_condition in stop_conditions:
            u = stop_condition.used()
            for q in u:
                if q in result:
                    result[q] = max(result[q], u[q])
                else:
                    result[q] = u[q]
        return result

    def used(self):
        return self._used(self.resources + self.goals)

    def remaining(self):
        return 1 - max(self.used().values())

    def resources_remaining(self):
        return 1 - max(self._used(self.resources).values())

    def goals_remaining(self):
        return 1 - max(self._used(self.goals).values())


def ExecutionCount(n: int) -> Resource:
    assert n > 0
    return Resource({"executed_tests": n})


def TestCount(n: int) -> Resource:
    assert n > 0
    return Resource({"generated_tests": n})


def CriticalTestCount(n: int) -> Goal:
    assert n > 0
    return Goal({"critical_test_count": n})


def WallTime(seconds: float) -> Resource:
    assert seconds > 0
    return Resource({"wall_time": seconds})


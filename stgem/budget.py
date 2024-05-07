import copy
import math
import time

from stgem import config


class Budget:
    def __init__(self, thresholds: dict[str, int] = None):
        # Setup the quantities and their initial values.
        default_quantities = ["test_count", "critical_test_count", "execution_time", "generation_time", "training_time",
                              "wall_time"]
        self.quantities = {q: 0 for q in default_quantities}

        # Setup a budget directly reporting the corresponding quantity for the
        # default budgets.
        def make_func(q):
            # This is to work around Python variable scoping.
            return lambda quantities: quantities[q]

        self.budgets = {q: make_func(q) for q in self.quantities}
        # Setup wall time reporting.
        self.budgets["wall_time"] = lambda quantities: time.perf_counter() - self.initial_wall_time

        # Setup default budgets to be from 0 to infinity.
        self.budget_ranges = {b: [0, math.inf] for b in self.budgets}

        # We start wall time counting only when the thresholds have been
        # updated for the first time.
        self.initial_wall_time = -1

        if thresholds is not None:
            self.update_threshold(thresholds)

    def __and__(self, other):
        "combine two budgets into a most strict budget"
        # TODO Should we also combine the consumed, how? add?, max?
        assert isinstance(other, Budget)
        nr = {}
        for k, v in self.budget_ranges.items():
            nr[k] = [max(v[0], other.budget_ranges.get(k, v)[0]), min(v[1], other.budget_ranges.get(k, v)[1])]
        nb = copy.deepcopy(self)
        nb.budget_ranges = nr
        return nb

    def update_threshold(self, quantity_threshold: dict[str, int]):

        if __debug__ and config.force_maximum_budget > 0:
            for k, v in quantity_threshold.items():
                # set an arbritary limit of 10 executions, 10 seconds, etc..
                if v > config.force_maximum_budget:
                    quantity_threshold[k] = config.force_maximum_budget

        # We set up the wall time counter here if it has not been started yet.
        if self.initial_wall_time < 0:
            self.initial_wall_time = time.perf_counter()

        # Use specified values; infinite budget for nonspecified quantities.
        for name in quantity_threshold:
            if quantity_threshold[name] < self.budgets[name](self.quantities):
                raise Exception(
                    "Cannot update budget threshold '{}' to '{}' since its below the already consumed budget '{}'.".format(
                        name, quantity_threshold[name], self.budgets[name](self.quantities)))

            # If budget range does not exist, we set it to default. This can
            # happen if the user defines a new budget by adding a key to
            # self.budgets.
            if not name in self.budget_ranges:
                self.budget_ranges[name] = [0, math.inf]

            if self.budget_ranges[name][1] < quantity_threshold[name]:
                self.budget_ranges[name][0] = self.budget_ranges[name][1]
                self.budget_ranges[name][1] = quantity_threshold[name]
            else:
                self.budget_ranges[name][1] = quantity_threshold[name]

    def remaining(self):
        """Return the minimum amount of budget left among all budget as a
        number in [0,1]."""

        v = min(self.used().values())
        assert 0 <= v <= 1
        return v

    def used(self):
        """Return for each budget a number in [0,1] indicating how much budget
        is left."""

        result = {}
        for name in self.budgets:
            # If budget range does not exist, we set it to default. This can
            # happen if the user defines a new budget by adding a key to
            # self.budgets.
            if not name in self.budget_ranges:
                self.budget_ranges[name] = [0, math.inf]

            start = self.budget_ranges[name][0]
            end = self.budget_ranges[name][1]
            value = self.budgets[name](self.quantities)
            if value >= start:
                remaining = max(0, 1.0 - (value - start) / (end - start))
            else:
                remaining = 1.0

            result[name] = remaining

        return result

    def consume(self, quantity: str, value=1):
        if quantity in self.quantities:
            self.quantities[quantity] += value


def TestCount(n: int) -> Budget:
    assert n > 0
    return Budget({"test_count": n})


def CriticalTestCount(n: int) -> Budget:
    assert n > 0
    return Budget({"critical_test_count": n})


def WallTime(seconds: float) -> Budget:
    assert seconds > 0
    return Budget({"wall_time": seconds})

from typing import Union

import numpy as np

import stgem.monitor.pystl.robustness as STL
from stgem.features import FeatureVector, Signal
from stgem.monitor import Monitor
from stgem.monitor.pystl.parser import parse


class STLRobustness(Monitor):
    """Provides robustness for an STL formula.

    By default the robustness is not scaled, but if scale is True and variable
    ranges have been specified for the signals, then the robustness is scaled to
    [0, 1].

    The parameter strict_horizon_check controls if an exception is raised if
    the signal is too short to determine the truth value of the formula.
    If False and the signal is too short, then the best estimate for the
    robustness is returned, but this value might be incorrect if the signal is
    augmented with appropriate values.

    The parameter epsilon is a value which is added to positive robustness
    values. A positive epsilon value thus makes falsification harder. This is
    sometimes useful if the observed values are very close to 0 but positive
    and the machine learning models consider such a value to be 0. Raising the
    bar a bit can encourage the models to work harder and eventually produce
    robustness which is nonpositive."""

    def __init__(self, formula, epsilon=0, scale=False, strict_horizon_check=True, nu=None):
        super().__init__()

        self.nu = nu
        self.formula = None
        self.formula_to_setup = formula

        self.epsilon = epsilon
        self.scale = scale
        self.strict_horizon_check = strict_horizon_check

        # Find out variables of the formula and time bounded formulas.
        self.formula_variables = []
        self.time_bounded = []
        self.sampling_period = 1

    def setup(self):
        # TODO

        self.horizon = self.formula.horizon

        # Find out variables of the formula and time bounded formulas.
        self.formula_variables = []
        self.time_bounded = []
        for node in self.formula:
            if isinstance(node, STL.Signal) and node.name not in self.formula_variables:
                self.formula_variables.append(node.name)

            if isinstance(node, (STL.Global, STL.Until)):
                self.time_bounded.append(node)
            if isinstance(node, STL.Finally):
                self.time_bounded.append(node)
                self.time_bounded.append(node.formula_robustness.formulas[0])

        """
        One problem with STL usage is that the differences between timestamps
        (input or output) from the used Simulink models can be very small and
        variable. We cannot simply take the minimum difference and use this as
        a sampling step because this can lead into very small time steps and
        thus to very long augmented signals. Very small time steps could be
        unnecessary too as the STL formula might only refer to relatively big
        time steps.

        Our solution to the above is to figure out the smallest timestep
        referred to in the STL formula and divide this into K equal pieces
        (currently K = 10). This determines a sampling period and we sample all
        signals according to this sampling period (if the SUT specifies even
        lower sampling period, we use this). This can mean discarding signal
        values or augmenting a signal. Currently we augment a signal by
        assuming a constant value.
        """

        K = 10
        smallest = 1
        for x in self.time_bounded:
            if x.lower_time_bound > 0 and x.lower_time_bound < smallest:
                smallest = x.lower_time_bound
            if x.upper_time_bound > 0 and x.upper_time_bound < smallest:
                smallest = x.upper_time_bound
        smallest /= K
        if hasattr(self.sut, "sampling_step"):
            self.sampling_period = min(smallest, self.sut.sampling_step)
        else:
            self.sampling_period = smallest

    def _setup_formula(self, ranges=None):
        def get_formula_object(formula, ranges, nu):
            if isinstance(formula, STL.STL):
                return formula
            else:
                return parse(formula, ranges=ranges, nu=nu)

        self.formula = get_formula_object(self.formula_to_setup, ranges,
                                          nu=self.nu)
        self.horizon = self.formula.horizon

        # Find out variables of the formula and time bounded formulas.
        self.formula_variables = []
        self.time_bounded = []

        if self.scale and self.formula.range is None:
            raise Exception(
                "The formula does not include a range for robustness. This is needed for scaling.")
        # self.formula_to_setup = None

        for node in self.formula:
            if isinstance(node, STL.Signal) and node.name not in self.formula_variables:
                self.formula_variables.append(node.name)

            if isinstance(node, (STL.Global, STL.Until)):
                self.time_bounded.append(node)
            if isinstance(node, STL.Finally):
                self.time_bounded.append(node)
                self.time_bounded.append(node.formula_robustness.formulas[0])

        """
        One problem with STL usage is that the differences between timestamps
        (input or output) from the used Simulink models can be very small and
        variable. We cannot simply take the minimum difference and use this as
        a sampling step because this can lead into very small time steps and
        thus to very long augmented signals. Very small time steps could be
        unnecessary too as the STL formula might only refer to relatively big
        time steps.

        Our solution to the above is to figure out the smallest timestep
        referred to in the STL formula and divide this into K equal pieces
        (currently K = 10). This determines a sampling period and we sample all
        signals according to this sampling period (if the SUT specifies even
        lower sampling period, we use this). This can mean discarding signal
        values or augmenting a signal. Currently we augment a signal by
        assuming a constant value.
        """

        K = 10
        smallest = 1
        for x in self.time_bounded:
            if x.lower_time_bound > 0 and x.lower_time_bound < smallest:
                smallest = x.lower_time_bound
            if x.upper_time_bound > 0 and x.upper_time_bound < smallest:
                smallest = x.upper_time_bound
        smallest /= K

        self.sampling_period = smallest

    def adjust_time_bounds(self):
        for x in self.time_bounded:
            x.old_lower_time_bound = x.lower_time_bound
            x.old_upper_time_bound = x.upper_time_bound
            x.lower_time_bound = int(x.lower_time_bound / self.sampling_period)
            x.upper_time_bound = int(x.upper_time_bound / self.sampling_period)

    def reset_time_bounds(self):
        for x in self.time_bounded:
            x.lower_time_bound = x.old_lower_time_bound
            x.upper_time_bound = x.old_upper_time_bound

    def _evaluate_scalar(self, trajectories):
        # We assume that the output is a single observation of a signal. It
        # follows that not all STL formulas have a clear interpretation (like
        # always[0,30](x1 > 0 and x2 > 0). It is up to the user to ensure a
        # reasonable interpretation.

        # self.formula.reset()

        timestamps = np.arange(1)
        traces = STL.Traces(timestamps, trajectories)
        robustness_signal, effective_range_signal = self.formula.eval(traces)

        return robustness_signal[0], effective_range_signal[0] if effective_range_signal is not None else None

    def _evaluate_signal_fv(self, lfv: list[FeatureVector]):
        """
        Here we find the robustness at time 0.

        We assume that the user guarantees that time is increasing. Floating
        point numbers and timestamp search do not go well together: we have 0.1
        != 0.1000000001 etc. This can lead to erroneous results. The solution
        is to use integer timestamps. Using integer timestamps then requires
        scaling the time intervals occurring in the formula formulas.
        This as already done in the setup method.
        """
        assert type(lfv) == list

        if self.formula is None:
            # setup formula only during first call
            ranges = {}
            for fv in lfv:
                ranges = ranges | fv._ranges_by_name()
            self._setup_formula(ranges)

        args = {}
        for var in self.formula_variables:

            found = False
            for fv in lfv:
                if fv._has_feature(var):
                    if isinstance(fv._feature_by_name(var), Signal):
                        # extract timestamp from signal
                        timestamps = fv._feature_by_name(var)._timestamps(fv._value_by_name(var))
                        v = fv._value_by_name(var)
                    else:
                        timestamps = [0]
                        v = [fv._value_by_name(var)]
                    args[var] = timestamps
                    args[var] = (v)
                    found = True
                    break
            if not found:
                raise Exception("Variable '{}' not in Feature vector.".format(var))

        return self._evaluate_signal_dict(args)

    def _evaluate_signal_dict(self, d):

        if self.formula is None:
            # setup formula only during first call
            self._setup_formula()

        args = []
        for k, v in d.items():
            args.append(k)
            if np.isscalar(v):
                v = [v]
            if len(v) == 2:
                s = v[0]
                t = v[1]
            else:
                s = v
                t = [i for i in range(len(v))]
            args.append(t)
            args.append(s)

        trajectories = STL.Traces.from_mixed_signals(*args,
                                                     sampling_period=self.sampling_period)  # , sampling_period=self.sampling_period)

        # Use integer timestamps.
        trajectories.timestamps = np.arange(len(trajectories.timestamps))

        # Allow slight inaccuracy in horizon check.
        if self.strict_horizon_check and self.horizon - 1e-2 > trajectories.timestamps[-1]:
            raise Exception(
                "The horizon {} of the formula is too long compared to signal length {}. The robustness cannot be computed.".format(
                    self.horizon, trajectories.timestamps[-1]))

        # Adjust time bounds.
        self.adjust_time_bounds()

        robustness_signal, effective_range_signal = self.formula.eval(trajectories)

        # Reset time bounds. This allows reusing the formulas.
        self.reset_time_bounds()

        # return robustness_signal[0], effective_range_signal[0] if effective_range_signal is not None else None

        # Scale the robustness to [0,1] if required.
        # TODO: Should epsilon be added even if no scaling is applied?
        robustness = robustness_signal[0]
        erange = effective_range_signal[0] if effective_range_signal is not None else None

        if self.scale:
            if erange is None:
                raise Exception("Scaling of robustness values requested but no scale available.")

            if robustness <= 0:
                robustness = 0
            else:
                robustness *= 1 / erange[1]
                robustness += self.epsilon
                robustness = min(1, robustness)

        return robustness

    def __call__(self, vector: FeatureVector) -> float:
        return self._evaluate_signal_fv(vector)

    def __str__(self):
        return self.formula_to_setup

    def _evaluate_fv(self, fv: FeatureVector) -> float:
        # TODO: Remove, we always use the signals version
        if self.formula is None:
            # setup formula only during first call
            self._setup_formula(fv._ranges_by_name())

        trajectories = {}
        for var in self.formula_variables:
            try:
                trajectories[var] = [fv._value_by_name(var)]
            except ValueError:
                raise Exception("Variable '{}' not in Feature vector.".format(var))

        return self._evaluate_dict(trajectories)

    def _evaluate_dict(self, d: dict) -> float:
        # TODO: Remove, we always use the signals version
        if self.formula is None:
            # setup formula only during first call
            self._setup_formula()

        nd = {}
        for k, v in d.items():
            if np.isscalar(v):
                nd[k] = [v]
            else:
                nd[k] = v

        robustness, range = self._evaluate_scalar(nd)

        # Scale the robustness to [0,1] if required.
        # TODO: Should epsilon be added even if no scaling is applied?
        if self.scale:
            if range is None:
                raise Exception("Scaling of robustness values requested but no scale available.")

            if robustness <= 0:
                robustness = 0
            else:
                robustness *= 1 / range[1]
                robustness += self.epsilon
                robustness = min(1, robustness)

        return robustness


def robustness_monitor(formula, scale=True, strict_horizon_check=True):
    monitor = STLRobustness(formula, scale=scale, strict_horizon_check=strict_horizon_check)
    return monitor


def as_robustness_monitor(formula: Union[str, STLRobustness], scale=True, strict_horizon_check=True) -> STLRobustness:
    if isinstance(formula, STLRobustness):
        return formula
    elif type(formula) is str:
        return robustness_monitor(formula, scale, strict_horizon_check)
    else:
        raise Exception('Unknown type')


default = None


def robustness(obj, formula, scale=default):
    if isinstance(obj, FeatureVector):
        obj = [obj]
    if type(obj) == list or type(obj) == tuple:
        if scale is default:
            scale = True
        m = STLRobustness(formula, scale=scale)
        return m._evaluate_signal_fv(obj)
    elif type(obj) is dict:
        if scale is default:
            scale = False
        assert not scale, "Dictionary has no scale information."
        m = STLRobustness(formula, scale=False)
        return m._evaluate_signal_dict(obj)
    else:
        raise ValueError("Unknown object type.")

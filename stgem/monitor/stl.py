import numpy as np

import stgem.monitor.pystl.robustness as STL
from stgem.monitor.pystl.parser import parse
from stgem.features import FeatureVector


class STLRobustness:
    """Provides robustness for an STL specification.

    By default the robustness is not scaled, but if scale is True and variable
    ranges have been specified for the signals, then the robustness is scaled to
    [0, 1].

    The parameter strict_horizon_check controls if an exception is raised if
    the signal is too short to determine the truth value of the specification.
    If False and the signal is too short, then the best estimate for the
    robustness is returned, but this value might be incorrect if the signal is
    augmented with appropriate values.

    The parameter epsilon is a value which is added to positive robustness
    values. A positive epsilon value thus makes falsification harder. This is
    sometimes useful if the observed values are very close to 0 but positive
    and the machine learning models consider such a value to be 0. Raising the
    bar a bit can encourage the models to work harder and eventually produce
    robustness which is nonpositive."""

    def __init__(self, specification, epsilon=0, scale=False, strict_horizon_check=True, nu=None):
        super().__init__()

        self.nu = nu
        self.specification = None
        self.specification_to_setup = specification

        self.epsilon = epsilon
        self.scale = scale
        self.strict_horizon_check = strict_horizon_check

        # Find out variables of the formula and time bounded formulas.
        self.formula_variables = []
        self.time_bounded = []

    def _setup_specification(self, ranges=None):
        def get_specification_object(specification, ranges, nu):
            if isinstance(specification, STL.STL):
                return specification
            else:
                return parse(specification, ranges=ranges, nu=nu)

        self.specification = get_specification_object(self.specification_to_setup, ranges,
                                                      nu=self.nu)
        self.horizon = self.specification.horizon

        if self.scale and self.specification.range is None:
            raise Exception(
                "The specification does not include a range for robustness. This is needed for scaling.")
        self.specification_to_setup = None

        for node in self.specification:
            if isinstance(node, STL.Signal) and node.name not in self.formula_variables:
                self.formula_variables.append(node.name)

            if isinstance(node, (STL.Global, STL.Until)):
                self.time_bounded.append(node)
            if isinstance(node, STL.Finally):
                self.time_bounded.append(node)
                self.time_bounded.append(node.formula_robustness.formulas[0])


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

    def _evaluate_vector(self, trajectories):
        # We assume that the output is a single observation of a signal. It
        # follows that not all STL formulas have a clear interpretation (like
        # always[0,30](x1 > 0 and x2 > 0). It is up to the user to ensure a
        # reasonable interpretation.

        # self.specification.reset()

        timestamps = np.arange(1)
        traces = STL.Traces(timestamps, trajectories)
        robustness_signal, effective_range_signal = self.specification.eval(traces)

        return robustness_signal[0], effective_range_signal[0] if effective_range_signal is not None else None

    def _evaluate_vsignal(self, test, result):

        if test and test.values:
            input_timestamps = test.values[0].timestamps
            input_signals = [s.values for s in test.values]
        else:
            input_timestamps = []
            input_signals = []
        if result.values:
            output_timestamps = result.values[0].timestamps
            output_signals = [s.values for s in result.values]
        else:
            output_timestamps = []
            output_signals = []

        """
        Here we find the robustness at time 0.

        We assume that the user guarantees that time is increasing. Floating
        point numbers and timestamp search do not go well together: we have 0.1
        != 0.1000000001 etc. This can lead to erroneous results. The solution
        is to use integer timestamps. Using integer timestamps then requires
        scaling the time intervals occurring in the specification formulas.
        This as already done in the setup method.
        """

        # Reset the specification for object reuse.
        # self.specification.reset()

        # Build trajectories in appropriate form.
        args = []
        for var in self.formula_variables:
            args.append(var)
            try:
                idx = result.names.index(var)
                args.append(output_timestamps)
                args.append(output_signals[idx])
            except ValueError:
                try:
                    idx = test.names.index(var)
                    args.append(input_timestamps)
                    args.append(input_signals[idx])
                except ValueError:
                    raise Exception("Variable '{}' not in input or output variables.".format(var))

        trajectories = STL.Traces.from_mixed_signals(*args, sampling_period=self.sampling_period)

        # Use integer timestamps.
        trajectories.timestamps = np.arange(len(trajectories.timestamps))

        # Allow slight inaccuracy in horizon check.
        if self.strict_horizon_check and self.horizon - 1e-2 > trajectories.timestamps[-1]:
            raise Exception(
                "The horizon {} of the formula is too long compared to signal length {}. The robustness cannot be computed.".format(
                    self.horizon, trajectories.timestamps[-1]))

        # Adjust time bounds.
        self.adjust_time_bounds()

        robustness_signal, effective_range_signal = self.specification.eval(trajectories, fuzzy_scale=False)

        # Reset time bounds. This allows reusing the specifications.
        self.reset_time_bounds()

        return robustness_signal[0], effective_range_signal[0] if effective_range_signal is not None else None

    def __call__(self, vector: FeatureVector) -> float:
        return self._evaluate_fv(vector)

    def _evaluate_fv(self, fv: FeatureVector) -> float:
        if self.specification is None:
            # setup specification only during first call
            self._setup_specification(fv._ranges_by_name())

        trajectories = {}
        for var in self.formula_variables:
            try:
                trajectories[var] = [fv._value_by_name(var)]
            except ValueError:
                    raise Exception("Variable '{}' not in Feature vector.".format(var))

        return self._evaluate_dict(trajectories)

    def _evaluate_dict(self, d: dict) -> float:

        if self.specification is None:
            # setup specification only during first call
            self._setup_specification()

        if False and vector.is_vector_of_signals():
            # TODO fix this
            self.sampling_period =vector.get_sampling_period(self.time_bounded)
            robustness, range = self._evaluate_vsignal(vector)
        else:
            nd={}
            for k,v in d.items():
                if np.isscalar(v):
                    nd[k]=[v]
                else:
                    nd[k]=v

            self.sampling_period = 1
            robustness, range = self._evaluate_vector(nd)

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




def robustness_monitor(requirement, scale= True):
    monitor= STLRobustness(requirement,scale=scale)
    return monitor

default = None

def robustness(obj, requirement, scale=default):
    if isinstance(obj, FeatureVector):
        if scale is default:
            scale = True
        m = STLRobustness(requirement, scale=scale)
        return m._evaluate_fv(obj)
    elif type(obj) is dict:
        if scale is default:
            scale = False
        assert scale==False, "Dictionary has no scale information"
        m = STLRobustness(requirement, scale=False)
        return m._evaluate_dict(obj)
    else:
        raise "Unknown object type"


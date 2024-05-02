import copy
import math

import numpy as np


class Feature:

    def __init__(self, name=""):
        self._name = name

    def _default_values(self):
        raise NotImplemented

    def _from_normalized_value(self, value):
        raise NotImplemented

    def _normalized_value(self, value):
        raise NotImplemented

    def make_canonical(self, values):
        """This is to ensure that when data for a feature is set, it is
        transformed to an appropriate canonical form."""

        return values

    @property
    def name(self):
        return self._name


class FeatureVector(Feature):

    def __init__(self, name="", values=None, from_normalized_values=None, features=None):
        super().__init__(name)
        self._features = features

        if features is not None:
            for c in features:
                assert isinstance(c, Feature)

        if from_normalized_values is not None:
            self._values = self._from_normalized_value(from_normalized_values)
        elif values is None:
            self._values = self._default_values()
        else:
            self._set(values)

        # assert self.is_consistent()

    def __call__(self, name=""):
        # clone
        new_feature = copy.deepcopy(self)
        if name != "":
            new_feature._name = name
        return new_feature

    def _default_values(self):
        r = []
        for c in self._features:
            if isinstance(c, FeatureVector):
                c._values = c._default_values()
                n = None
            else:
                n = c._default_values()
            r.append(n)
        return r

    def _to_dict(self):
        r = {}
        for f, v in zip(self._features, self._values):
            if isinstance(f, FeatureVector):
                for k, v in f._to_dict().items():
                    r[f._name + "." + k] = v
            else:
                r[f._name] = v
        return r

    def __or__(self, other):
        # TODO consider deep copy of values?
        values = []
        for v in self._values:
            values.append(v)
        for v in other._values:
            values.append(v)

        nv = FeatureVector(name=self._name, values=values, features=self._features + other._features)
        return nv

    def _from_normalized_value(self, nv):
        r = []
        i = 0
        for c in self._features:
            if c._dimension == 1:
                v = nv[i]
            else:
                v = nv[i:i + c._dimension]
            n = c._from_normalized_value(v)
            i = i + c._dimension

            r.append(n)
        return r

    def __contains__(self, key):
        if not isinstance(key, str):
            raise ValueError("Feature names should be strings.")

        ns = key.split(".")
        try:
            idx = self._names.index(ns[0])
            if len(ns) > 1:
                return self._features[idx][".".join(ns[1:])]
            else:
                return True
        except ValueError:
            return False

    def __getattr__(self, item):
        try:
            n = [c._name for c in self.__dict__["_features"]]
            idx = n.index(item)
        except (ValueError, KeyError):
            raise AttributeError(item)

        v = self._values[idx]
        if isinstance(self._features[idx], FeatureVector):
            return self._features[idx]
        return v

    def __setattr__(self, key, value):
        if key in ["_values", "_features", "_name"]:
            self.__dict__[key] = value
        else:
            idx = self._names.index(key)
            self._values[idx] = self._features[idx].make_canonical(value)

    def __getitem__(self, key):
        if isinstance(key, int):
            return self._values[key]
        elif isinstance(key, str):
            ns = key.split(".")
            idx = self._names.index(ns[0])
            if len(ns) > 1:
                return self._feature_by_name(ns[0]).__getitem__(".".join(ns[1:]))
            else:
                return self._values[idx]
        else:
            raise KeyError(key)

    def __setitem__(self, key, value):
        if isinstance(key, int):
            self._values[key] = self._features[key].make_canonical(value)
        elif isinstance(key, str):
            ns = key.split(".")
            idx = self._names.index(ns[0])
            if len(ns) > 1:
                return self._feature_by_name(ns[0]).__setitem__(".".join(ns[1:]), value)
            else:
                self._values[idx] = self._features[idx].make_canonical(value)
        else:
            raise KeyError(key)

    def __len__(self):
        return len(self._features)

    def __iter__(self):
        return iter(self._features)

    @property
    def _dimension(self):
        return sum([c._dimension for c in self._features])

    def _from_values(self, values):
        assert len(values) == len(self._features)
        return FeatureVector(values=values, features=copy.deepcopy(self._features))

    def _to_values(self):
        return copy.deepcopy(self._values)

    def _set(self, value):
        assert len(value) == len(self._features)
        r = []
        for v, f in zip(value, self._features):
            if isinstance(f, FeatureVector):
                if v is not None:
                    f._set(v)
                r.append(None)
            else:
                r.append(f.make_canonical(v))
        self._values = r
        return self

    def _as_normalized_array(self):
        r = np.zeros(self._dimension)
        i = 0
        for v, c in zip(self._values, self._features):
            n = c._normalized_value(v)
            r[i:i + c._dimension] = n
            i = i + c._dimension
        return r

    def _normalized_value(self, v):
        return self._as_normalized_array()

    def _has_feature(self, name):
        ns = name.split(".")
        if ns[0] not in self._names:
            return False
        idx = self._names.index(ns[0])
        if len(ns) > 1:
            return self._features[idx]._has_feature(".".join(ns[1:]))
        else:
            return True

    def feature(self, name: str) -> Feature:
        return self._feature_by_name(name)

    def _feature_by_name(self, name):
        ns = name.split(".")
        idx = self._names.index(ns[0])
        if len(ns) > 1:
            return self._features[idx]._feature_by_name(".".join(ns[1:]))
        else:
            return self._features[idx]

    def _features_by_name(self):
        """Returns a dictionary with the components index by  names"""
        d = {}
        for c in self._features:
            d[c._name] = c
        return d

    def _ranges_by_name(self):
        """Returns a dictionary with the ranges index by variable names"""
        r = {}
        for c in self._features:
            if isinstance(c, FeatureVector):
                for k, v in c._ranges_by_name().items():
                    r[c._name + "." + k] = v
            else:
                r[c._name] = c._ranges()
        # print(r)
        return r

    def _value_by_name(self, name):
        ns = name.split(".")
        idx = self._names.index(ns[0])
        if len(ns) > 1:
            return self._features[idx]._value_by_name(".".join(ns[1:]))
        else:
            return self._values[idx]

    @property
    def _names(self):
        return [c._name for c in self._features]

    def _ranges(self):
        return [c._ranges() for c in self._features]


class RealVector(Feature):

    def __init__(self, dimension, min_value, max_value, name=""):
        assert type(dimension) == int, 'Dimension must be an integer'
        super().__init__(name)
        self.__dimension = dimension
        self._min_value = min_value
        self._max_value = max_value

        # assert self.is_consistent()

    def _default_values(self):
        r = [self._min_value] * self._dimension
        return r

    @property
    def _dimension(self):
        return self.__dimension

    def _from_normalized_value(self, nv):
        if np.isscalar(nv):
            nv = [nv]
        r = []
        # TODO change this code to np
        for i in range(self._dimension):
            v = (self._max_value - self._min_value) * (nv[i] + 1) / 2 + self._min_value
            r.append(v)
        return r

    def _normalized_value(self, values):
        r = []
        for v in values:
            r.append(-1 + 2 * ((v - self._min_value) / (self._max_value - self._min_value)))
        return r

    def _ranges(self):
        return [self._min_value, self._max_value]


class Signal(Feature):

    def __init__(self, name="", sampling_period=1, min_value=-math.inf, max_value=+math.inf):
        """Represents a signal that is simply a real-valued function of time.

        Args:
            name (str, optional): Name of the signal. Defaults to empty.
            sampling_period (Union[int,float], optional): How frequently to sample the signal. Defaults to 1.
            min_value (Union[int,float], optional): Minimum value of signal. Defaults to -math.inf.
            max_value (Union[int,float], optional): Maximum value of signal. Defaults to +math.inf."""

        super().__init__(name)
        self._min_value = min_value
        self._max_value = max_value
        self._sampling_period = sampling_period
        # TODO: self._samples, self._values, remove these etc.

    @property
    def _dimension(self):
        return 2

    def _default_values(self):
        # TODO: Think of this.
        return []

    def _ranges(self):
        return [self._min_value, self._max_value]

    def samples(self, values):
        return self._samples(values)

    def _samples(self, values):
        if len(values) == 2 and not np.isscalar(values[0]):
            # values are two lists: sampes and timestamps
            return values[1]
        else:
            return values

    def _normalized_value(self, values):
        r = []
        if len(values) == 2 and not np.isscalar(values[0]):
            # Values are two lists: timestamps and samples.
            values = values[1]
        for v in values:
            r.append(-1 + 2 * ((v - self._min_value) / (self._max_value - self._min_value)))
        return r

    def _from_normalized_value(self, nv):
        if np.isscalar(nv):
            nv = [nv]
        r = []
        # TODO change this code to np
        for i in range(self._dimension):
            v = (self._max_value - self._min_value) * (nv[i] + 1) / 2 + self._min_value
            r.append(v)
        return r

    def make_canonical(self, values):
        if np.isscalar(values[0]):
            # A single list of numbers. We interpret it as the samples and
            # create timestamps automatically according to the sampling period.
            return [[i * self._sampling_period for i in range(len(values))], values]
        else:
            # We take the first element as timestamp and the second as samples.
            # We truncate the samples to timestamp length.
            return [values[0], values[1][:len(values[0])]]

class SignalRepresentation(RealVector):
    """
        Abstract class.
        Represents a partial signal that has to be synthesized to be useful.

        Args:
            N_control_points (int): Number of partial datapoints
            min_value (float, optional): The minimum value the signal can take at any point. Defaults to None.
            max_value (float, optional): The maximum value the signal can take at any point. Defaults to None.
            name (str, optional): Name of the signal. Defaults to "".
    """
    def __init__(self, N_control_points=0, min_value=None, max_value=None, name=""):
        super().__init__(dimension=N_control_points, min_value=min_value, max_value=max_value, name=name)
        self._N_control_points = N_control_points

    def synthesize_raw_signal(self, control_points):
        raise NotImplementedError()

class PiecewiseConstantSignal(SignalRepresentation):
    """
        Represents a partial signal that is constant for x duration, also known as a step function.

        Args:
            piece_durations (list[int]): A list of how long each piece of the signal is.
            sampling_period (float): Duration between samples.
            min_value (float, optional): The minimum value the signal can take at any point. Defaults to None.
            max_value (float, optional): The maximum value the signal can take at any point. Defaults to None.
            name (str, optional): Name of the signal. Defaults to "".
    """
    # We assume that the signal begins from time 0.

    def __init__(self, piece_durations, sampling_period=1, min_value=None, max_value=None, name="", round_duration=True):
        super().__init__(N_control_points=len(piece_durations), min_value=min_value, max_value=max_value, name=name)
        self._piece_durations = piece_durations
        self._sampling_period = sampling_period
        self._round_duration = round_duration

    def synthesize_raw_signal(self, control_points):
        """Synthesize a raw signal (timestamps and values) from the control points."""

        if len(control_points) != self._N_control_points:
            raise ValueError("Expected {} control points instead of {}.".format(self._N_control_points, len(control_points)))

        total_duration = sum(self._piece_durations)
        # We round to the nearest integer to avoid problems when the piece
        # lengths do not exactly sum to an integer.
        if self._round_duration:
            total_duration = round(total_duration, 0)
        N_samples = int(total_duration / self._sampling_period) + 1

        # Timestamps.
        timestamps = self._sampling_period * np.arange(N_samples)

        # Values.
        # TODO: There can be some floating point accuracy problems here.
        values = np.zeros(N_samples)
        i = 0
        offset = 0
        for t in range(N_samples):
            if self._sampling_period*t - offset >= self._piece_durations[i]:
                offset += self._piece_durations[i]
                i += 1
            if t < N_samples - 1:
                values[t] = control_points[i]
            else:
                values[t] = control_points[-1]

        return [timestamps, values]


class Real(Feature):
    """
    A variable (float) over a continuous range [min_value, max_value].

    Args:
        name (str): Name of the real.

        min_value (float): Minimum value this real can be. Defaults to -math.inf

        max_value (float): Maximum value this real can be. Defaults to math.inf

        clip (bool): Whether the set value should be clamped into the range,
        or raise a ValueError. Defaults to True
    """

    def __init__(self, name="", min_value=-math.inf, max_value=+math.inf, clip=True):
        super().__init__(name)
        assert min_value <= max_value
        self._min_value = min_value
        self._max_value = max_value
        self._clip = clip

    def _default_values(self):
        return self._min_value

    def __getitem__(self, item):
        if item == 0:
            return self._min_value
        elif item == 1:
            return self._max_value
        else:
            raise KeyError

    @property
    def _dimension(self):
        return 1

    def _ranges(self):
        return [self._min_value, self._max_value]

    def _normalized_value(self, x):
        return 2 * ((x - self._min_value) / (self._max_value - self._min_value)) - 1

    def _from_normalized_value(self, x):
        """" returns x scaled from range [-1, 1] to [A, B]"""
        return (self._max_value - self._min_value) * (x + 1) / 2 + self._min_value

    def make_canonical(self, value):
        value = float(value)
        if self._clip:
            value = min(self._max_value, max(self._min_value, value))
        if value < self._min_value:
            raise ValueError(
                "Cannot set a value '{}' that is smaller than the minimum value '{}'.".format(value, self._min_value))

        return value


class Integer(Real):
    """
    A nonnegative integer in [0, max_value].

    Args:
        name (str): Name of the integer.

        max_value (int): Maximum value this integer can be. Defaults to math.inf

        clip (bool): Whether the set value should be clamped into the range,
        or raise a ValueError. Defaults to True
    """

    def __init__(self, name="", max_value=+math.inf, clip=True):
        super().__init__(name)
        assert max_value >= 0
        self._min_value = 0
        self._max_value = max_value
        self._clip = clip

    def __getitem__(self, item):
        if item == 0:
            return 0
        elif item == 1:
            return self._max_value
        else:
            raise KeyError

    def _ranges(self):
        return [0, self._max_value]

    @property
    def _dimension(self):
        return 1

    def _normalized_value(self, x):
        return 2 * (x / self._max_value) - 1

    def _from_normalized_value(self, x):
        """" returns x scaled from range [-1, 1] to [A, B]"""
        return int((self._max_value - self._min_value) * (x + 1) / 2 + self._min_value)

    def make_canonical(self, value):
        value = int(value)
        if self._clip:
            value = min(self._max_value, max(self._min_value, value))
        if value < self._min_value:
            raise ValueError(
                "Cannot set a value '{}' that is smaller than the minimum value '{}'.".format(value, self._min_value))
        if value > self._max_value:
            raise ValueError(
                "Cannot set a value '{}' that is bigger than the maximum value '{}'.".format(value, self._max_value))

        return value


class Categorical(Feature):
    """
    An element in a finite set, basically an enum.

    Args:
        value_set (list): List of possible values this Feature can take.

        name (str, optional): Name of the feature.
    """

    def __init__(self, value_set, name: str = None):
        super().__init__(name)
        assert len(value_set) > 1
        self._value_list = value_set
        self._min_index = 0
        self._max_index = len(value_set) - 1

    def make_canonical(self, value):
        if value not in self._value_list:
            raise ValueError(f'Value {value} is not a valid value, expected one of {", ".join([str(x) for x in self._value_list])}')
        return value

    def _default_values(self):
        return self._min_index

    def _normalized_value(self, x):
        """ returns a real number [-1,1] """
        idx = self._value_list.index(x) / self._max_index
        return 2 * idx - 1

    def _from_normalized_value(self, x):
        """" returns the member of _value_list based on a normalized index [-1,1]"""
        return self._value_list[int(self._max_index * (x + 1) / 2)]

    @property
    def _dimension(self):
        return 1
import copy
import math

import numpy as np


class Feature:

    def __init__(self, name=""):
        self._name = name

    @property
    def dimension(self):
        return 1

    def pack(self, value):
        """Pack the value into an array of floats in [-1, 1]."""

        raise NotImplementedError

    def unpack(self, value):
        """Pack the value from an array of floats in [-1, 1]."""

        raise NotImplementedError

    def make_canonical(self, values):
        """This is to ensure that when data for a feature is set, it is
        transformed to an appropriate canonical form."""

        return values

    @property
    def name(self):
        return self._name


class FeatureVector(Feature):

    def __init__(self, name="", values=None, features=None):
        super().__init__(name)

        # TODO: What if features == None?

        if features is not None:
            # Check that all specified features really are instances of
            # Feature.
            for f in features:
                if not isinstance(f, Feature):
                    raise ValueError("Not a feature: {}.".format(f))

            # Check for name mismatchs.
            seen_names = set()
            for f in features:
                if f.name in seen_names:
                    raise ValueError("Duplicate name {}.".format(f.name))
                else:
                    seen_names.add(f.name)

        self._features = features

        if values is not None:
            # Set feature values based on the given values.
            self.set(values)
        else:
            # Set feature values to None as default.
            self._values = [None]*len(self._features)

    @classmethod
    def from_packed_values(C, name="", values=None, features=None):
        """Creates a feature vector and sets it value based on a packed
        value."""

        fv = C(name=name, features=features)
        fv.set(fv.unpack(values))
        return fv

    @property
    def names(self):
        """Return the feature names in order."""

        return [c.name for c in self._features]

    @property
    def ranges(self):
        return [c._ranges() for c in self._features]

    @property
    def dimension(self):
        """Return the dimension of self which is the dimension of the corresponding flattened vector."""

        return sum([c.dimension for c in self._features])

    def __len__(self):
        return len(self._features)

    def __iter__(self):
        return iter(self._features)

    def __str__(self):
        return "FeatureVector(\'{}\', ".format(self._name) + ", ".join(str(f) for f in self._features) + ")"

    def __call__(self, name=""):
        """Return a copy of the current feature vector without values."""

        return FeatureVector(name=name, features=copy.deepcopy(self._features))

    def __contains__(self, key):
        """Checks if a feature with the given name exists in the feature vector."""

        if not isinstance(key, str):
            raise ValueError("Feature names should be strings.")

        ns = key.split(".")
        try:
            idx = self.names.index(ns[0])
            if len(ns) > 1:
                return self._features[idx][".".join(ns[1:])]
            else:
                return True
        except ValueError:
            return False

    def __getattr__(self, key):
        """Support accessing feature values using the dot notation."""

        try:
            return self.__getattribute__(key)
        except AttributeError:
            try:
                names = [c.name for c in self.__dict__["_features"]]
                idx = names.index(key)
            except (ValueError, KeyError):
                raise AttributeError(key)

            if isinstance(self._features[idx], FeatureVector):
                return self._features[idx]
            else:
                return self._values[idx]

    def __setattr__(self, key, value):
        """Support setting feature values using the dot notation."""

        if key in ["_values", "_features", "_name"]:
            self.__dict__[key] = value
        else:
            try:
                idx = self.names.index(key)
            except ValueError:
                raise AttributeError(key)
            self._values[idx] = self._features[idx].make_canonical(value)

    def __getitem__(self, key):
        """Support accessing feature values using the bracket notation. This
        also supports accessing feature values by their index."""

        if isinstance(key, int):
            try:
                return self._values[key]
            except IndexError:
                raise
        elif isinstance(key, str):
            ns = key.split(".")
            try:
                idx = self.names.index(ns[0])
            except ValueError:
                raise ValueError("No feature with name '{}'.".format(ns[0]))
            if len(ns) > 1:
                return self._features[idx].__getitem__(".".join(ns[1:]))
            else:
                if isinstance(self._features[idx], FeatureVector):
                    return self._features[idx]
                else:
                    return self._values[idx]
        else:
            raise KeyError(key)

    def __setitem__(self, key, value):
        """Support setting feature values using the bracket notation. This also
        supports accessing feature values by their index."""

        if isinstance(key, int):
            try:
                self._values[key] = self._features[key].make_canonical(value)
            except IndexError:
                raise
        elif isinstance(key, str):
            ns = key.split(".")
            try:
                idx = self.names.index(ns[0])
            except ValueError:
                raise ValueError("No feature with name '{}'.".format(ns[0]))
            if len(ns) > 1:
                return self._features[idx].__setitem__(".".join(ns[1:]), value)
            else:
                self._values[idx] = self._features[idx].make_canonical(value)
        else:
            raise KeyError(key)

    def set(self, values):
        try:
            iter(values)
        except TypeError:
            raise ValueError("Values to be set must be iterable.")

        if len(values) != len(self._features):
            raise ValueError("Cannot set {} features with {} values.".format(len(self._features), len(values)))

        r = []
        for v, f in zip(values, self._features):
            if isinstance(f, FeatureVector):
                if v is not None:
                    f.set(v)
                r.append(None)
            else:
                r.append(f.make_canonical(v))
        self._values = r
        return self

    def set_packed(self, values):
        values = self.unpack(values)
        self.set(values)

    def to_dict(self):
        """Transform the feature vector and its values into a dictionary."""

        r = {}
        for f, v in zip(self._features, self._values):
            if isinstance(f, FeatureVector):
                r[f.name] = f.to_dict()
            else:
                r[f.name] = v
        return r

    def __or__(self, other):
        """Merge the feature vector with another feature vector to obtain a new feature vector."""

        # TODO: Should we deep copy the values?
        d = {}
        for f in self:
            d[f.name] = (f, None if isinstance(self[f.name], FeatureVector) else self[f.name])
        for f in other:
            d[f.name] = (f, None if isinstance(other[f.name], FeatureVector) else other[f.name])

        features = [d[x][0] for x in d]
        values = [d[x][1] for x in d]
        return FeatureVector(name=self._name, values=values, features=features)

    def pack(self):
        """Pack self into a vector of length self.dimension of reals in the interval [-1, 1]."""

        r = np.zeros(self.dimension)
        i = 0
        for f, v in zip(self._features, self._values):
            if isinstance(f, FeatureVector):
                n = f.pack()
            else:
                n = f.pack(v)
            r[i:i + f.dimension] = n
            i += f.dimension
        return r

    def unpack(self, nv):
        """Unpack an array of length self.dimension of reals in the interval
        [-1, 1] to values that can be set as the values of self."""

        r = []
        i = 0
        for f in self._features:
            if f.dimension == 1:
                v = nv[i]
            else:
                v = nv[i:i + f.dimension]
            n = f.unpack(v)
            r.append(n)
            i += f.dimension
        return r


class RealVector(Feature):

    def __init__(self, dimension, name="", min_value=None, max_value=None, clip=True):
        super().__init__(name)

        assert type(dimension) == int, "Dimension must be an integer"

        self._dimension = dimension
        self._min_value = min_value
        self._max_value = max_value
        self._has_range = self._min_value is not None and self._max_value is not None
        self._clip = clip
        if self._has_range and self._min_value > self._max_value:
            raise ValueError("The minimum value {} cannot exceed the maximum value {}.".format(self._min_value, self._max_value))

    def __str__(self):
        return "RealVector(\'{}\', {}, [{}, {}])".format(self._name, self.__dimension, self._min_value, self._max_value)

    @property
    def dimension(self):
        return self._dimension

    def pack(self, x):
        if not self._has_range:
            raise Exception("Cannot pack without value range information.")

        x = np.array(x)
        M = self._max_value
        m = self._min_value
        return 2*((x - m) / (M - m)) - 1

    def unpack(self, x):
        if not self._has_range:
            raise Exception("Cannot unpack without value range information.")

        x = np.array(x)
        M = self._max_value
        m = self._min_value
        return 0.5*((M - m)*x + M - m)

    def make_canonical(self, value):
        try:
            iter(value)
        except TypeError:
            raise ValueError("Values must be iterable.")
        v = np.array(value)
        if len(v) != self.dimension:
            raise ValueError("Expected a value of dimension {} got {}.".format(self.dimension, len(v)))
        if self._has_range and self._clip:
            np.clip(v, self._min_value, self._max_value, out=v)

        return v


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

    def __str__(self):
        return "Signal(\'{}\', [{}, {}])".format(self._name, self._min_value, self._max_value)

    @property
    def dimension(self):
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

    def __str__(self):
        duration = sum(self._piece_durations)
        if self._round_duration:
            duration = round(duration, 0)
        return "PiecewiseConstantSignal(\'{}\', [{}, {}], control_points={}, duration={}, piece_durations={}, sampling_period={})".format(self._name, self._min_value, self._max_value, self._N_control_points, duration, self._piece_durations, self._sampling_period)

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

    def __init__(self, name="", min_value=None, max_value=None, clip=True):
        super().__init__(name)

        self._min_value = min_value
        self._max_value = max_value
        self._has_range = self._min_value is not None and self._max_value is not None
        self._clip = clip
        if self._has_range and self._min_value > self._max_value:
            raise ValueError("The minimum value {} cannot exceed the maximum value {}.".format(self._min_value, self._max_value))

    def __str__(self):
        return "Real(\'{}\', [{}, {}])".format(self._name, self._min_value, self._max_value)

    def pack(self, x):
        if not self._has_range:
            raise Exception("Cannot pack without value range information.")

        M = self._max_value
        m = self._min_value
        return 2*((x - m) / (M - m)) - 1

    def unpack(self, x):
        if not self._has_range:
            raise Exception("Cannot unpack without value range information.")

        M = self._max_value
        m = self._min_value
        return 0.5*((M - m)*x + M + m)

    def make_canonical(self, value):
        value = float(value)
        if self._has_range and self._clip:
            value = min(self._max_value, max(self._min_value, value))
        if self._has_range and value < self._min_value:
            raise ValueError("Cannot set a value '{}' that is smaller than the minimum value '{}'.".format(value, self._min_value))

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
        """"Returns x scaled from normalized range [-1, 1] to range [self._min_value, self._max_value]."""
        return 0.5*((self._max_value - self._min_value)*x + self._max_value - self._min_value)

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
        """"Returns x scaled from normalized range [-1, 1] to range [self._min_value, self._max_value]."""
        return 0.5*((self._max_value - self._min_value)*x + self._max_value - self._min_value)

    @property
    def _dimension(self):
        return 1


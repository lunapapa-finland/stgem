import copy
import math

import numpy as np


class Feature:

    def __init__(self, name=""):
        self._name = name

    @property
    def dimension(self):
        return 1

    @property
    def range(self):
        return None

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

        return [f.name for f in self._features]

    def feature(self, name: str) -> Feature:
        """Returns the feature with the given name."""

        if not isinstance(name, str):
            raise ValueError("Feature names should be strings.")

        ns = name.split(".")
        try:
            idx = self.names.index(ns[0])
            if len(ns) > 1:
                return self._features[idx].feature(".".join(ns[1:]))
            else:
                return self._features[idx]
        except:
            raise ValueError("No feature with name '{}'.".format(name))

    @property
    def ranges(self):
        return {f.name:f.range for f in self._features}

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

    def __init__(self, dimension, min_value=None, max_value=None, name="", clip=True):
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

    @property
    def range(self):
        if self._has_range:
            return [self._min_value, self._max_value]
        else:
            return None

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

        if np.isscalar(x):
            x = [x]
        x = np.array(x)
        M = self._max_value
        m = self._min_value
        return 0.5*((M - m)*x + M + m)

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


class RawSignal(Feature):
    """A feature that represents a raw signal (real-valued function of time)
    that can have arbitrary many samples. A raw signal cannot be packed or
    unpacked."""

    def __init__(self, name="", min_value=None, max_value=None, sampling_period=1, clip=True):
        """Args:
            name (str, optional): Name of the signal. Defaults to empty.
            min_value (Union[int,float], optional): Minimum value of signal. Defaults to Non.
            max_value (Union[int,float], optional): Maximum value of signal. Defaults to None.
            sampling_period (Union[int,float], optional): How frequently to sample the signal. Defaults to 1.
            clip (bool, optional): Indicates if canonized values should be clipped to range. Defaults to True."""

        super().__init__(name)
        self._min_value = min_value
        self._max_value = max_value
        self._has_range = self._min_value is not None and self._max_value is not None
        self._clip = clip
        self._sampling_period = sampling_period

    def __str__(self):
        return "RawSignal(\'{}\', [{}, {}])".format(self._name, self._min_value, self._max_value)

    @property
    def dimension(self):
        return 2

    @property
    def range(self):
        if self._has_range:
            return [self._min_value, self._max_value]
        else:
            return None

    def pack(self, x):
        # We could in principle pack a raw signal (the only problem for
        # unpacking is the unspecified length), but we do not see a current use
        # for this feature, so we skip implementing it.
        raise Exception("A raw signal cannot be packed.")

    def unpack(self, x):
        raise Exception("A raw signal cannot be unpacked.")

    def make_canonical(self, values):
        # Convert timestamps.
        if np.isscalar(values[0]):
            # A single list of numbers. We interpret it as the samples and
            # create timestamps automatically according to the sampling period.
            t = self._sampling_period*np.arange(len(values))
            v = np.array(values)
        else:
            t = np.array(values[0])
            v = np.array(values[1])

        # Convert values.
        # We truncate the samples to timestamp length.
        v = v[:len(t)]
        if self._has_range and self._clip:
            np.clip(v, self._min_value, self._max_value, out=v)

        return [t, v]


class SignalRepresentation(RealVector):
    """Base class for signal representations that can be synthesized to raw signals.

        Args:
            N_control_points (int): Number of control points.
            min_value (float, optional): The minimum value the signal can take at any point. Defaults to None.
            max_value (float, optional): The maximum value the signal can take at any point. Defaults to None.
            name (str, optional): Name of the signal. Defaults to "".
            clip (bool, optional): Indicates if canonized values should be clipped to range. Defaults to True."""

    def __init__(self, N_control_points=0, min_value=None, max_value=None, name="", clip=True):
        super().__init__(dimension=N_control_points, min_value=min_value, max_value=max_value, name=name, clip=clip)
        self._N_control_points = N_control_points

    def synthesize_raw_signal(self, control_points):
        raise NotImplementedError()


class PiecewiseConstantSignal(SignalRepresentation):
    """Represents a piecewise constant signal.

        Args:
            piece_durations (list[int]): A list of how long each piece of the signal is.
            sampling_period (float): Duration between time samples.
            min_value (float, optional): The minimum value the signal can take at any point. Defaults to None.
            max_value (float, optional): The maximum value the signal can take at any point. Defaults to None.
            name (str, optional): Name of the signal. Defaults to "".
            clip (bool, optional): Indicates if control points should be clipped to range.
            round_duration (bool, optional): Indicates if the summed durations should be rounded to the nearest integer."""

    # We assume that the signal begins from time 0.

    def __init__(self, piece_durations, sampling_period=1, min_value=None, max_value=None, name="", clip=True, round_duration=True):
        super().__init__(N_control_points=len(piece_durations), min_value=min_value, max_value=max_value, name=name, clip=clip)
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
    """A real number (float).

    Args:
        name (str): Name of the real.
        min_value (float): Minimum value this real can be. Defaults to None.
        max_value (float): Maximum value this real can be. Defaults to None.
        clip (bool): Whether the set value should be clipped into the range,
        or raise a ValueError. Defaults to True"""

    def __init__(self, name="", min_value=None, max_value=None, clip=True):
        super().__init__(name)

        self._min_value = min_value
        self._max_value = max_value
        self._has_range = self._min_value is not None and self._max_value is not None
        self._clip = clip
        if self._has_range and self._min_value > self._max_value:
            raise ValueError("The minimum value {} cannot exceed the maximum value {}.".format(self._min_value, self._max_value))

    @property
    def range(self):
        if self._has_range:
            return [self._min_value, self._max_value]
        else:
            return None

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


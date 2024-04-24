import copy
import math
from typing import Union

import numpy as np


class Feature:

    def _default_values(self):
        raise NotImplemented

    def _from_normalized_value(self, v):
        raise NotImplemented

    def _normalized_value(self, v):
        raise NotImplemented


class FeatureVector(Feature):
    def __init__(self, name="", values=None, from_normalized_values=None, features=None):
        self._name = name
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

        nv = FeatureVector(name=self._name, values=values,
                           features=self._features + other._features)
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
        if key in ["_values", "_nvalues", "_features", "_name"]:
            self.__dict__[key] = value
        else:
            idx = self._names.index(key)
            self._values[idx] = value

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
            self._values[key] = value
        elif isinstance(key, str):
            ns = key.split(".")
            idx = self._names.index(ns[0])
            if len(ns) > 1:
                return self._feature_by_name(ns[0]).__setitem__(".".join(ns[1:]), value)
            else:
                self._values[idx] = value
        else:
            raise KeyError(key)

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
                r.append(v)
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

    def feature(self, name):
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
        self._name = name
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


class Signal(RealVector):
    def __init__(self, min_value, max_value, name="", samples=0, sampling_period=1):
        self._sampling_period = sampling_period
        RealVector.__init__(self, samples, min_value, max_value, name)

    def timestamps(self, values):
        return self._timestamps(values)

    def _timestamps(self, values):
        r = []
        if len(values) == 2 and not np.isscalar(values[0]):
            # Values are two lists: timestamps and samples.
            return values[0]
        else:
            return [self._sampling_period * i for i in range(len(values))]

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


# TODO add timestamps and samples as toplevel functions
# This will simplify the code for matlab, waiting for changes from Jarkko
# if name is the name of a feature containing a signal and fv is a FeatureVector
# then this should work
#  timestamps(fv[name])
#  samples(fv[name])

SignalValueType = Union[list[float], list[list[float], list[float]]]


def timestamps(signal_value: SignalValueType):
    r = []
    if len(signal_value) == 2 and not np.isscalar(signal_value[0]):
        return signal_value[1]
    else:
        return [i for i in range(len(signal_value))]


def samples(signal_value: SignalValueType):
    r = []
    if len(signal_value) == 2 and not np.isscalar(signal_value[1]):
        return signal_value[0]
    else:
        return signal_value


class Real(Feature):
    """A variable over a continuous range [min_value, max_value]."""

    def __init__(self, name="", min_value=-math.inf, max_value=+math.inf):
        self._name = name
        assert min_value < max_value
        self._min_value = min_value
        self._max_value = max_value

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


class Integer(Real):
    """An integer in [0, max_value]"""

    def __init__(self, max_value):
        self._min_value = 0
        self._max_value = max_value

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


class Categorical(Integer):
    # TODO test his
    """An element in a finite set"""

    def __init__(self, value_set):
        assert len(value_set) > 1
        self._value_list = value_set
        self._min_value = value_set[0]
        self._max_index = len(value_set) - 1

    def _normalized_value(self, x):
        """ returns a real number [-1,1] """
        idx = self._value_list.index(x) / self._max_index
        return 2 * idx - 1

    def _from_normalized_value(self, x):
        """" returns the member of _value_list based on a normalized index [-1,1]"""
        return self._value_list[int(self._max_index * (x + 1) / 2)]

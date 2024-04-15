import math

import numpy as np
import copy

class Feature:

    def _from_normalized_value(self,v):
        raise NotImplemented


    def _normalized_value(self,v):
        raise NotImplemented

class FeatureVector(Feature):
    def __init__(self, name="", values=None, from_normalized_values=None, features=None):
        self._name = name
        self._features = features

        if features is not None:
            for c in features:
                assert isinstance(c, Feature)

        if from_normalized_values is not None:
            self._nvalues = from_normalized_values
            self._values = self._from_normalized_value(from_normalized_values)
        elif values is None:
            self._nvalues = None
            self._values = self._default_values()
        else:
            self._values = values
            self._nvalues = None

        # assert self.is_consistent()

    def __call__(self, name=""):
        # clone
        newf= copy.deepcopy(self)
        if name !="":
            newf._name=name
        return newf

    def _default_values(self):
        r = []
        for c in self._features:
            if isinstance(c, FeatureVector):
                c._values = c._default_values()
                n= None
            elif isinstance(c, RealVector):
                n = RealVector(c._dimension, c._min_value, c._max_value)
            else:
                # Real
                n = c.min_value
            r.append(n)
        return r

    def _to_dict(self):
        # TODO Make it recursive...
        r = {}
        for f, v in zip(self._features, self._values):
            r[f._name] = v
        return r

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

    def __getattr__(self, item):
        try:
            n = [c._name for c in self.__dict__["_features"]]
            idx = n.index(item)
        except:
            raise AttributeError(item)

        v = self._values[idx]
        if isinstance(self._features[idx], FeatureVector):
           return self._features[idx]
        return v

    def __setattr__(self, key, value):
        if key in ["_values", "_nvalues", "_features", "_name"]:
            self.__dict__[key] = value
        else:
            self._nvalues = None
            idx = self._names.index(key)
            self._values[idx] = value

    def __getitem__(self, key):
        return self._values[key]

    def __setitem__(self, key, value):
        self._nvalues = None
        self._values[key] = value

    @property
    def _dimension(self):
        return sum([c._dimension for c in self._features])

    def _from_values(self, values):
        return FeatureVector(values=values, features=self._features)

    def _set(self,value):
        r=[]
        for v,f in zip(value,self._features):
            if isinstance(f,FeatureVector):
                f._set(v)
                r.append(None)
            else:
                r.append(v)
        self._values = r

    def _features_by_name(self):
        """Returns a dictionary with the components index by  names"""
        d = {}
        for c in self._features:
            d[c._name] = c
        return d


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

    def _ranges_by_name(self):
        """Returns a dictionary with the ranges index by variable names"""
        r = {}
        for c in self._features:
            r[c._name] = c._ranges()
        return r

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


class Real(Feature):
    """A variable over a continuous range [min_value, max_value]."""

    def __init__(self, name="", min_value=-math.inf, max_value=+math.inf):
        self._name = name
        assert min_value < max_value
        self.min_value = min_value
        self.max_value = max_value

    def __getitem__(self, item):
        if item == 0:
            return self.min_value
        elif item == 1:
            return self.max_value
        else:
            raise KeyError

    @property
    def _dimension(self):
        return 1

    def _ranges(self):
        return [self.min_value, self.max_value]

    def _normalized_value(self, x):
        nA = -1
        nB = 1

        return nA + (nB - nA) * ((x - self.min_value) / (self.max_value - self.min_value))

    def _from_normalized_value(self, x):
        """" returns x scaled from range [-1, 1] to [A, B]"""
        return (self.max_value - self.min_value) * (x + 1) / 2 + self.min_value

    def _sample(self, rng):
        return rng.uniform(self.min_value, self.max_value)


class Integer(Real):
    # TODO
    """A categorical variable with given discrete values"""

    def __init__(self, max_value):
        self.max_value = max_value

    def __getitem__(self, item):
        if item == 0:
            return 0
        elif item == 1:
            return self.max_value
        else:
            raise KeyError

    def _ranges(self):
        return [0, self.max_value]

    @property
    def _dimension(self):
        return 1

    def _normalized_value(self, x):
        nA = -1
        nB = 1
        return nA + (nB - nA) * (x / self.max_value)

    def _from_normalized_value(self, x):
        """" returns x scaled from range [-1, 1] to [A, B]"""
        return int(0.5 * (self.max_value * x + self.max_value))

    def _sample(self, rng):
        return int(rng.uniform(0, self.max_value + 1))



class Categorical:
    # TODO
    """A categorical variable with given discrete values"""

    def __init__(self, values):
        assert len(values) > 1
        self.values = values

    def __getitem__(self, item):
        if item == 0:
            return 0
        elif item == 1:
            return self.values - 1
        else:
            raise KeyError

    def _denormalize(self, x):
        # We split [-1, 1] into len(self.values) parts, the first part
        # corresponds to the first variable value, second to second variable,
        # etc.
        idx = int(0.5 * (x + 1) * len(self.values)) if x < 1 else len(self.values) - 1
        return self.values[idx]

    def _normalize(self, x, nA, nB):
        """ returns a real number [nA,nB] """
        idx = self.values.index(x) / (len(self.values) - 1)
        return nA + (nB - nA) * idx

    def _sample(self, rng):
        return int(rng.uniform(self.values))

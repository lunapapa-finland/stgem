from typing import List

import numpy as np

from stgem import merge_dictionary, SearchSpace
from stgem.features import FeatureVector
from stgem.generator.model import Model


class ZeroLevelGenerator:
    """Base class for all generation algorithms."""

    default_parameters = {}

    def __init__(self, models: List[Model] = None, parameters: dict = None, input_dimension: int = 0,
                 search_space: SearchSpace = None):

        self.performance = []

        if models is None:
            self.models = []
        else:
            self.models = models

        if parameters is None:
            parameters = {}

        # Merge default_parameters and parameters
        self.parameters = merge_dictionary(parameters, self.default_parameters)

        self.search_space = None
        self.setup_done = False

        if search_space is not None:
            self.setup(search_space)
        elif input_dimension > 0:
            search_space = SearchSpace(input_dimension=input_dimension)
            self.setup(search_space)

    def __str__(self):
        return self.__class__.__name__ + " ZeroLevelGenerator"

    def setup(self, search_space: SearchSpace):
        """Set up an algorithm before usage.

        Args:
            search_space (SearchSpace): The search space for the algorithm
        """

        self.search_space = search_space

        # Set up the models.
        for n in range(len(self.models)):
            self.models[n].setup(self.search_space)

        self.setup_done = True

    def __getattr__(self, name):
        if "parameters" in self.__dict__:
            if name in self.parameters:
                return self.parameters.get(name)

        raise AttributeError(name)

    def initialize(self):
        """A Step calls this method before the first generate_test call"""
        pass

    def finalize(self):
        """A Step calls this method after the budget has been exhausted and the
        algorithm will no longer be used."""
        pass

    def get_models(self, *args, **kwargs):
        """Returns the models based on indices. Empty indices returns all
        models."""

        if len(args) == 0:
            args = [range(len(self.models))]

        try:
            iterator = iter(args[0])
        except TypeError:
            iterator = args

        try:
            return [self.models[i] for i in iterator]
        except IndexError:
            raise IndexError("Model index out of range.")

    def train(self, I: np.array, O: np.array, budget_remaining: float = 1.0):
        raise NotImplementedError

    def train_on_search_space(self, budget_remaining: float = 1.0):
        return self.train(self.search_space.known_inputs(), self.search_space.known_outputs(), budget_remaining)

    def generate_next_normalized(self, budget_remaining: float = 1.0) -> tuple[np.array, float]:
        raise NotImplementedError

    def generate_next(self, budget_remaining: float = 1.0) -> tuple[FeatureVector, float]:
        assert self.search_space.input_vector
        nv, estimation = self.generate_next_normalized(budget_remaining)
        v = FeatureVector(features=self.search_space.input_vector._features, from_normalized_values=nv), estimation
        return v

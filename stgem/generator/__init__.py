from typing import List

import numpy as np

from stgem import merge_dictionary, SearchSpace
from stgem.features import FeatureVector
from stgem.generator.model import Model

class ZeroLevelGenerator:
    """Base class for all generators."""

    default_parameters = {}

    def __init__(self,
                 models: List[Model] = None,
                 parameters: dict = None,
                 input_dimension: int = 0):
        self.performance = []

        if models is None:
            self.models = []
        else:
            self.models = models

        if parameters is None:
            parameters = {}

        # Merge default_parameters and parameters.
        self.parameters = merge_dictionary(parameters, self.default_parameters)

        self.search_space = None
        self.setup_done = False

        if input_dimension > 0:
            search_space = SearchSpace(input_dimension=input_dimension)
            self.setup(search_space)

    def __str__(self):
        return self.__class__.__name__ + " ZeroLevelGenerator"

    def setup(self, search_space: SearchSpace):
        """Set up a generator. Consequent calls to this function do nothing.

        Args:
            search_space (SearchSpace): The search space for the generator.
        """
        
        if self.setup_done: return

        self.search_space = search_space

        # Set up the models.
        for model in self.models:
            model.setup(self.search_space)

        self.setup_done = True
    
    def __getattr__(self, name):
        if "parameters" in self.__dict__ and name in self.parameters:
            return self.parameters.get(name)

        raise AttributeError(name)

    def get_models(self):
        return self.models

    def train(self, I: np.array, O: np.array, remaining: float = 1.0):
        raise NotImplementedError

    def train_on_search_space(self, remaining: float = 1.0):
        return self.train(self.search_space.known_inputs(), self.search_space.known_outputs(), remaining)

    def generate_next_normalized(self, remaining: float = 1.0) -> tuple[np.array, float]:
        raise NotImplementedError

    def generate_next(self, remaining: float = 1.0) -> tuple[FeatureVector, float]:
        assert self.search_space.input_vector
        nv, estimate, performance = self.generate_next_normalized(remaining=remaining)

        v = self.search_space.new_ifv()
        v.set_packed(nv)

        return v, estimate, performance


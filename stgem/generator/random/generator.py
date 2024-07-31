from typing import List

import numpy as np

from stgem import SearchSpace
from stgem.generator import ZeroLevelGenerator
from stgem.generator.random.model import Model, Uniform

class Random(ZeroLevelGenerator):
    """Generator that generates tests by sampling a model. By default, the
    sampling is uniform random search on the search space."""

    def __init__(self,
                 model: List[Model] | Model = None,
                 parameters: dict = None,
                 input_dimension: int = 0):
        if model is None:
            models = [Uniform()]
        elif isinstance(model, Model):
            models = [model]
        else:
            models = model
        super().__init__(models, parameters, input_dimension)

    def train(self, I: np.array, O: np.array, remaining: float = 1.0) -> dict:
        return {"training_time": 0}

    def generate_next_normalized(self, remaining: float = 1.0) -> tuple[np.array, float, dict]:
        performance = {}
        N_generated = 0
        N_invalid = 0

        # Currently we use support only one model.
        model = self.get_models()[0]

        while True:
            new_test = model.generate_test().reshape(-1)
            N_generated += 1
            if self.search_space.is_valid(new_test) == 0:
                N_invalid += 1
                continue

            break

        performance["N_tests_generated"] = N_generated
        performance["N_invalid_tests_generated"] = N_invalid
        
        return new_test, 1.0, performance

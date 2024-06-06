import numpy as np

from stgem import SearchSpace
from stgem.generator import ZeroLevelGenerator
from stgem.generator.random.model import Model, Uniform


class Random(ZeroLevelGenerator):
    """Generator that generates tests by sampling a model. By default, the
    model is uniform random search on the input space."""

    def __init__(self,
                 model: Model = None,
                 parameters: dict = None,
                 model_parameters: dict = None,
                 input_dimension: int = 0,
                 search_space: SearchSpace = None):
        if model is None:
            models = [Uniform(parameters=model_parameters)]
        elif isinstance(model, Model):
            models = [model]
        else:
            models = model
        super().__init__(models, parameters, input_dimension, search_space)

    def train(self, I: np.array, O: np.array, remaining: float = 1.0) -> dict:
        return {}

    def generate_next_normalized(self, remaining: float = 1.0) -> tuple[np.array, float, dict]:

        # performance record for the current test.
        self.performance.append({})

        rounds = 0
        invalid = 0

        # Currently we use only the first model.
        model = self.get_models(0)[0]

        while True:
            rounds += 1
            new_test = model.generate_test().reshape(-1)
            if self.search_space.is_valid(new_test) == 0:
                invalid += 1
                continue

            break

        # Save information on how many tests needed to be generated etc.
        # -----------------------------------------------------------------
        self.performance[-1]["N_tests_generated"] = rounds
        self.performance[-1]["N_invalid_tests_generated"] = invalid

        return new_test, 1.0


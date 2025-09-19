from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import time

from stgem import logging, SearchSpace
from stgem.testgenerator import TestGenerator  # :contentReference[oaicite:0]{index=0}
from stgem.testgenerator.model import Model as BaseModel
from stgem.testsuitegenerator.parameters import get_LLM_parameters as get_parameters

from .model import LLM_Model


class LLM(TestGenerator):
    """
    LLM-based test generator with two modes:
      - "llm_as_a_generator": LLM proposes the next candidate each step
      - "llm_as_a_hyperheuristic_policy_updater": LLM updates policy at cadence; local sampler draws candidates

    Keep this class *thin*:
      - setup(): wire model + search space
      - train(I, O, remaining): delegate to model.train(I, O, ...)
      - generate_next_normalized(): delegate to model.generate_next(...)
    """

    default_parameters = {}

    def __init__(
        self,
        models: List[BaseModel] | BaseModel | None = None,
        parameters: Optional[dict] = None,
        model_parameters: Optional[dict] = None,
    ):
        # Default to your preset if caller didn’t pass generator params
        if parameters is None:
            parameters = get_parameters("openai")["generator_parameters"]

        super().__init__(models=models, parameters=parameters)

        if len(self.models) > 1:
            raise NotImplementedError("LLM generator currently supports only a single model.")
        if len(self.models) == 0:
            # Create our model with the caller-provided model_parameters
            self.models = [LLM_Model(parameters=model_parameters)]

        # Convenience
        self._model: Optional[LLM_Model] = None

    def setup(self, search_space: SearchSpace = None, input_dimension: int = 0):
        if self.setup_done:
            return
        super().setup(search_space=search_space, input_dimension=input_dimension)

        # One model
        self._model = self.get_models()[0]  # type: ignore[assignment]
        assert isinstance(self._model, LLM_Model)

        # Pass the generator parameters down once here (discipline, history window, schemas, mode, etc.)
        self._model.set_generator_parameters(self.parameters)

        logging.info(
            f"LLM generator ready: mode={self.parameters.get('generator_mode', 'llm_as_a_generator')}, dim={int(self.search_space.input_vector.dimension)}, names={list(self.search_space.input_vector.names)}"
        )

    # --- training (called by TSG via train_on_search_space -> train) ---------

    def train(self, I: np.ndarray, O: np.ndarray, remaining: float = 1.0, **kwargs) -> Dict[str, Any]:
        """
        For LLM, 'training' = policy rethink/update using *entire* history (I, O).
        Keep simple: just forward to the model.
        """
        performance = {}
        model = self.get_models()[0]
        time_start = time.perf_counter()
        performance.update(model.train(I, O, remaining=remaining, **kwargs))
        performance["training_time"] = time.perf_counter() - time_start

        return performance

    # --- candidate generation ------------------------------------------------

    def generate_next_normalized(self, remaining: float = 1.0) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        """
        Delegate to the model which returns a normalized vector already.
        """
        model = self.get_models()[0]
        nv, est, perf = model.generate_next(remaining=remaining)
        return nv.reshape(-1), float(est or 0.0), perf

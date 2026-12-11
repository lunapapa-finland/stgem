import time
from typing import List

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from stgem import logging, SearchSpace
from stgem.exceptions import GenerationException
from stgem.testgenerator import TestGenerator
from stgem.testgenerator.bo.model import GP_Model
from stgem.testgenerator.model import Model


class BayesianOptimization(TestGenerator):
    """Test generator based on Bayesian optimization.

    A Gaussian process (GP) surrogate is fitted to the tests executed so far
    and the next test is chosen by maximizing an acquisition function that
    balances exploitation (low predicted objective) against exploration (high
    predictive uncertainty). The objective is minimized, so a test with
    objective (robustness) 0 is a falsifying test.

    The acquisition function is maximized by evaluating it on a set of random
    valid candidates and then refining the best of them with L-BFGS-B inside
    the normalized input space [-1, 1]^d. Refined points that violate the
    search space constraint are discarded.

    Parameters:
        acquisition (str): "EI" (expected improvement, default), "PI"
            (probability of improvement) or "LCB" (lower confidence bound).
        xi (float): Exploration margin for EI and PI.
        kappa (float): Exploration weight for LCB (mu - kappa * sigma).
        n_candidates (int): Number of random candidates on which the
            acquisition function is evaluated.
        n_local_restarts (int): Number of best candidates refined with local
            optimization. Set to 0 to disable local optimization.
        invalid_threshold (int): Maximum number of invalid candidates
            tolerated when sampling candidates before giving up.
    """

    default_parameters = {
        "acquisition": "EI",
        "xi": 0.01,
        "kappa": 2.0,
        "n_candidates": 1000,
        "n_local_restarts": 5,
        "invalid_threshold": 10000,
    }

    def __init__(self,
                 models: List[Model] | Model = None,
                 parameters: dict = None,
                 model_parameters: dict = None):
        super().__init__(models, parameters)
        if len(self.models) > 1:
            raise NotImplementedError("The Bayesian optimization generator supports only one model.")
        if len(self.models) == 0:
            self.models = [GP_Model(parameters=model_parameters)]

        if self.acquisition.upper() not in ("EI", "PI", "LCB"):
            raise ValueError(f"Unknown acquisition function '{self.acquisition}'.")

        self.best_objective = None

    def setup(self, search_space: SearchSpace = None, input_dimension: int = 0):
        if self.setup_done: return
        super().setup(search_space=search_space, input_dimension=input_dimension)

    def train(self, I: np.array, O: np.array, remaining: float = 1.0, **kwargs) -> dict:  # noqa: E741
        """Fit the GP to all the given tests and record the best objective.

        Args:
            I (np.ndarray): Normalized inputs of shape (N, input_dimension).
            O (np.ndarray): Objectives of shape (N,) or (N, 1).
            remaining (float): Unused.

        Returns:
            dict: The training time as "training_time".
        """

        model = self.get_models()[0]
        time_start = time.perf_counter()

        O = np.asarray(O, dtype=float).reshape(-1)  # noqa: E741
        model.train_with_batch(I, O)
        self.best_objective = float(np.min(O)) if len(O) > 0 else None

        return {"training_time": time.perf_counter() - time_start}

    def acquisition_function(self, X: np.array) -> np.array:
        """Evaluate the acquisition function on the given inputs. Larger values
        are better.

        Args:
            X (np.ndarray): Array of shape (N, input_dimension).

        Returns:
            np.ndarray: Array of shape (N,).
        """

        model = self.get_models()[0]
        mu, sigma = model.predict(X)
        best = self.best_objective if self.best_objective is not None else 1.0

        match self.acquisition.upper():
            case "EI":
                improvement = best - mu - self.xi
                Z = improvement / sigma
                return improvement * norm.cdf(Z) + sigma * norm.pdf(Z)
            case "PI":
                return norm.cdf((best - mu - self.xi) / sigma)
            case "LCB":
                return -(mu - self.kappa * sigma)

        raise ValueError(f"Unknown acquisition function '{self.acquisition}'.")

    def _is_valid(self, x: np.array) -> bool:
        return bool(self.search_space.is_valid(x))

    def _sample_candidates(self, model):
        """Sample n_candidates valid tests uniformly from the input space."""

        candidates = []
        N_invalid = 0
        while len(candidates) < self.n_candidates:
            batch = model.generate_test(self.n_candidates - len(candidates))
            for x in batch:
                if self._is_valid(x):
                    candidates.append(x)
                else:
                    N_invalid += 1
            if N_invalid >= self.invalid_threshold and len(candidates) == 0:
                raise GenerationException(f"Could not generate a valid test within {N_invalid} tests.")
            if N_invalid >= self.invalid_threshold:
                # Settle for the valid candidates found so far.
                break

        return np.array(candidates), len(candidates) + N_invalid, N_invalid

    def generate_next_normalized(self, remaining: float = 1.0) -> tuple[np.array, float, dict]:
        """Return the valid test that maximizes the acquisition function.

        The acquisition function is evaluated on n_candidates random valid
        tests and the n_local_restarts best of them are refined with
        L-BFGS-B. Before any training, a random valid test is returned.

        Args:
            remaining (float): Unused.

        Returns:
            tuple: The normalized test of shape (input_dimension,), its
                predicted objective and a performance dictionary.
        """

        model = self.get_models()[0]
        time_start = time.perf_counter()

        candidates, N_generated, N_invalid = self._sample_candidates(model)

        if not model.trained:
            # Without data the acquisition function is flat: sample uniformly.
            best_x = candidates[0]
        else:
            values = self.acquisition_function(candidates)
            order = np.argsort(-values)
            best_x = candidates[order[0]]
            best_value = values[order[0]]

            def objective(x):
                return -self.acquisition_function(x.reshape(1, -1))[0]

            bounds = [(-1.0, 1.0)] * self.search_space.input_dimension
            for idx in order[:self.n_local_restarts]:
                try:
                    result = minimize(objective, candidates[idx], method="L-BFGS-B", bounds=bounds)
                except Exception as e:  # pragma: no cover - numerical failures are rare
                    logging.debug(f"Acquisition optimization failed: {e}")
                    continue
                x = np.clip(result.x, -1.0, 1.0)
                value = -result.fun
                if value > best_value and self._is_valid(x):
                    best_x, best_value = x, value

        estimated_objective = float(model.predict_objective(best_x.reshape(1, -1))[0, 0])

        performance = {
            "N_tests_generated": N_generated,
            "N_invalid_tests_generated": N_invalid,
            "generation_time": time.perf_counter() - time_start,
        }

        return best_x.reshape(-1), estimated_objective, performance

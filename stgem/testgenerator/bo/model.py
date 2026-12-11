import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel

from stgem import SearchSpace
from stgem.testgenerator.model import Model


class GP_Model(Model):
    """A Gaussian process surrogate model of the objective function.

    The model maps normalized inputs in [-1, 1]^d to the objective (usually
    robustness normalized to [0, 1]). It is used by the BayesianOptimization
    generator, which needs both the predicted mean and the predicted standard
    deviation of the objective.

    Parameters:
        kernel (str): "matern" (default) or "rbf".
        nu (float): Smoothness parameter of the Matern kernel. Defaults to 2.5.
        length_scale_bounds (tuple): Bounds for the kernel length scales.
        noise_level (float): Initial noise level of the white noise kernel. Set
            to 0 to use a noise-free GP (alpha is still added for numerical
            stability).
        noise_level_bounds (tuple): Bounds for the noise level.
        alpha (float): Value added to the diagonal of the kernel matrix.
        n_restarts_optimizer (int): Restarts of the kernel hyperparameter
            optimizer.
        ard (bool): If True, use a separate length scale for each input
            dimension (automatic relevance determination).
    """

    default_parameters = {
        "kernel": "matern",
        "nu": 2.5,
        "length_scale_bounds": (1e-2, 1e2),
        "noise_level": 1e-4,
        "noise_level_bounds": (1e-8, 1e-1),
        "alpha": 1e-8,
        "n_restarts_optimizer": 2,
        "ard": True,
    }

    def __init__(self, parameters: dict = None):
        super().__init__(parameters)
        self.gp = None
        self.trained = False

    def setup(self, search_space: SearchSpace):
        super().setup(search_space)
        self.reset()

    def _build_kernel(self):
        d = self.search_space.input_dimension
        length_scale = np.ones(d) if self.ard else 1.0
        match self.kernel.lower():
            case "matern":
                base = Matern(length_scale=length_scale,
                              length_scale_bounds=self.length_scale_bounds,
                              nu=self.nu)
            case "rbf":
                base = RBF(length_scale=length_scale,
                           length_scale_bounds=self.length_scale_bounds)
            case _:
                raise ValueError(f"Unknown kernel '{self.kernel}'.")

        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * base
        if self.noise_level > 0:
            kernel = kernel + WhiteKernel(noise_level=self.noise_level,
                                          noise_level_bounds=self.noise_level_bounds)
        return kernel

    def reset(self):
        self.gp = None
        self.trained = False

    def train_with_batch(self, dataX, dataY, train_settings=None):
        """Fit the Gaussian process to the given data.

        Args:
            dataX (np.ndarray): Inputs of shape (N, input_dimension).
            dataY (np.ndarray): Objectives of shape (N,) or (N, 1).
        """

        dataX = np.asarray(dataX, dtype=float)
        dataY = np.asarray(dataY, dtype=float).reshape(-1)
        if len(dataX) == 0:
            self.reset()
            return

        # Use the search space RNG to seed the hyperparameter optimizer
        # restarts so that results are reproducible.
        seed = int(self.search_space.get_rng("numpy").randint(0, 2**31 - 1))
        self.gp = GaussianProcessRegressor(kernel=self._build_kernel(),
                                           alpha=self.alpha,
                                           normalize_y=True,
                                           n_restarts_optimizer=self.n_restarts_optimizer,
                                           random_state=seed)
        with warnings.catch_warnings():
            # Hyperparameters hitting their bounds is common with few samples
            # and not a problem for test generation.
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.gp.fit(dataX, dataY)
        self.trained = True

    def predict(self, test):
        """Predict the mean and standard deviation of the objective.

        Args:
            test (np.ndarray): Array of shape (N, input_dimension).

        Returns:
            tuple[np.ndarray, np.ndarray]: Means and standard deviations, both
                of shape (N,).
        """

        test = np.atleast_2d(test)
        if not self.trained:
            # Uninformative prior: everything is equally (un)promising.
            return np.ones(len(test)), np.ones(len(test))

        mu, sigma = self.gp.predict(test, return_std=True)
        return mu.reshape(-1), np.maximum(sigma.reshape(-1), 1e-12)

    def predict_objective(self, test):
        mu, _ = self.predict(test)
        return mu.reshape(-1, 1)

    def generate_test(self, N: int = 1):
        """Sample N tests uniformly from the input space. The GP is not a
        generative model, so the BayesianOptimization generator uses these
        samples as candidates for acquisition function optimization."""

        rng = self.search_space.get_rng("numpy")
        return rng.uniform(-1, 1, size=(N, self.search_space.input_dimension))

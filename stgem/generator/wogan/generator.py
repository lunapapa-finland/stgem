import heapq
import importlib

import numpy as np

from stgem import logging, SearchSpace
from stgem.exceptions import GenerationException
from stgem.generator import ZeroLevelGenerator
from stgem.generator.model import Model
from stgem.generator.wogan.model import WOGAN_Model
from stgem.generator.wogan.sampler import Sampler


class WOGAN(ZeroLevelGenerator):
    """Implements the test suite generation based on online Wasserstein
    generative adversarial networks."""

    default_parameters = {
        "wgan_batch_size": 32,
        "fitness_coef": 0.95,
        "train_delay": 3,
        "N_candidate_tests": 1,
        "invalid_threshold": 100,
        "sampler_id": "SBST_Sampler",
        "sampler_parameters": {
            "shift_function": "linear",
            "bins": 10,
            "sampling_bins": 10,
            "shift_function_parameters": {"initial": 0, "final": 3}
        }
    }

    sampler: Sampler
    objective_idx: int
    model_trained: int
    first_training: bool

    def __init__(self,
                 model: Model = None,
                 parameters: dict = None,
                 model_parameters: dict = None,
                 input_dimension: int = 0):
        if model is None:
            models = [WOGAN_Model(parameters=model_parameters)]
        elif isinstance(model, Model):
            models = [model]
        else:
            models = model
        super().__init__(models, parameters, input_dimension)

    def setup(self, search_space: SearchSpace):
        super().setup(search_space)

        # Load the sampler.
        module = importlib.import_module("stgem.generator.wogan.sampler")
        sampler_class = getattr(module, self.sampler_id)
        self.sampler = sampler_class(parameters=self.sampler_parameters)

        self.initialize()

    def initialize(self):
        self.model_trained = 0  # Keeps track on how many tests were generated when a model was previously trained.
        self.first_training = True
        self.objective_idx = 0  # WOGAN only supports one objective

    def train(self, I: np.array, O: np.array, remaining: float = 1.0) -> dict:
        self.performance.append({})

        analyzer_losses = []
        critic_losses = []
        generator_losses = []
        gradient_penalties = []

        self.performance[-1]["analyzer_loss"] = analyzer_losses
        self.performance[-1]["critic_loss"] = critic_losses
        self.performance[-1]["generator_loss"] = generator_losses
        self.performance[-1]["gradient_penalty"] = gradient_penalties

        # Currently we support only a single WOGAN model.
        model = self.get_models()[0]

        # Take into account how many tests have been generated so far.
        tests_generated = len(I)

        # We train only if there has been enough delay since the last training.
        # During the first training, we ignore the delay.1
        if self.first_training or tests_generated - self.model_trained >= self.train_delay:

            objectives_idx = list(range(tests_generated))
            latest = [tests_generated - 1 - i for i in
                      range(self.train_delay)] if not self.first_training else []

            BS = min(self.wgan_batch_size, len(O))

            if len(O) < 2:
                raise Exception("WOGAN needs at least two training data samples to train.")

            # Train the analyzer and the WGAN.
            # -----------------------------------------------------------------
            epochs = model.train_settings_init["epochs"] if self.first_training else model.train_settings["epochs"]
            train_settings = model.train_settings_init if self.first_training else model.train_settings
            for _ in range(epochs):
                # Train the analyzer.
                logging.debug("Training analyzer...")
                losses = model.train_analyzer_with_batch(I,
                                                         O,
                                                         train_settings=train_settings
                                                         )
                analyzer_losses.append(losses)

                # Train the WGAN.
                logging.debug("Training the WGAN model...")
                sample_idx = self.sampler(BS, O.flatten(), remaining, new=latest)
                train_X = np.array([I[i] for i in sample_idx])
                C_losses, G_losses, gps = model.train_with_batch(train_X,
                                                                 train_settings=train_settings
                                                                 )
                critic_losses.append(C_losses)
                generator_losses.append(G_losses)
                gradient_penalties.append(gps)

            self.model_trained = tests_generated

        self.first_training = False

    def generate_next_normalized(self, remaining: float = 1.0):
        performance = {}
        # We generate a new valid test as follows. For each active model, we
        # generate new tests using the model, discard invalid tests, and
        # estimate the corresponding objective function values. The test
        # closest to target fitness 0 (minimization) is treated as the
        # candidate, and the candidate is accepted if the estimate exceeds the
        # current target threshold. The target threshold is changed on each
        # loop execution in order to make acceptance easier. We use a priority
        # queue to track the best tests in case that an estimated good test was
        # generated just before the target threshold was changed enough for it
        # to be selected.
        heap = []
        target_fitness = 0
        entry_count = 0  # this is to avoid comparing tests when two tests added to the heap have the same predicted objective
        N_generated = 0
        N_invalid = 0
        logging.debug("Generating a test using the WOGAN model.")

        # Currently we support only a single WOGAN model.
        model = self.get_models()[0]

        # Performance information for the current test.
        self.performance.append({})

        while True:
            # TODO: Avoid selecting similar or same tests.
            while True:
                # If we have already generated many tests and all have been
                # invalid, we give up and hope that the next training phase
                # will fix things.
                if N_invalid >= self.invalid_threshold:
                    raise GenerationException("Could not generate a valid test within {} tests.".format(N_invalid))

                # Generate several tests and pick the one with best predicted
                # objective function component. We do this as long as we find
                # at least one valid test.
                try:
                    candidate_tests = model.generate_test(self.N_candidate_tests)
                except:
                    raise

                # Pick only the valid tests.
                valid_idx = [i for i in range(self.N_candidate_tests) if
                             self.search_space.is_valid(candidate_tests[i]) == 1]
                candidate_tests = candidate_tests[valid_idx]
                N_generated += self.N_candidate_tests
                N_invalid += self.N_candidate_tests - len(valid_idx)
                if candidate_tests.shape[0] == 0:
                    continue

                # Estimate objective function values and add the tests
                # to heap.
                tests_predicted_objective = model.predict_objective(candidate_tests)
                for i in range(len(tests_predicted_objective)):
                    heapq.heappush(heap, (tests_predicted_objective[i], entry_count, candidate_tests[i]))
                    entry_count += 1

                break

            # We go up from 0 like we would go down from 1 when multiplied by self.fitness_coef.
            target_fitness = 1 - self.fitness_coef * (1 - target_fitness)

            # Check if the best predicted test is good enough.
            # Without eps we could get stuck if prediction is always 1.0.
            eps = 1e-4
            if heap[0][0] - eps <= target_fitness: break

        # Save information on how many tests needed to be generated etc.
        # -----------------------------------------------------------------
        self.performance[-1]["N_tests_generated"] = N_generated
        self.performance[-1]["N_invalid_tests_generated"] = N_invalid

        best_next_input = heap[0][2]
        best_estimated_objective = heap[0][0]

        logging.debug(
            "Chose test {} with predicted minimum objective {}. Generated total {} tests of which {} were invalid.".format(
                best_next_input, best_estimated_objective, N_generated, N_invalid))

        return best_next_input, best_estimated_objective, performance


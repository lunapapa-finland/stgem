import heapq

from stgem import logging, SearchSpace
from stgem.exceptions import GenerationException
from stgem.generator import ZeroLevelGenerator
from stgem.generator.ogan.model import Model, OGAN_Model


class OGAN(ZeroLevelGenerator):
    """Implements the online generative adversarial network algorithm."""

    # Do not change the defaults
    default_parameters = {
        "fitness_coef": 0.95,
        "train_delay": 1,
        "N_candidate_tests": 1,
        "invalid_threshold": 100,
        "reset_each_training": False
    }

    def __init__(self, model: Model = None, parameters: dict = None, model_parameters: dict = None,
                 input_dimension: int = 0, search_space: SearchSpace = None):
        if model is None:
            models = [OGAN_Model(parameters=model_parameters)]
        elif isinstance(model, Model):
            models = [model]
        else:
            models = model
        super().__init__(models, parameters, input_dimension, search_space)

    def setup(self, search_space):
        super().setup(search_space)
        self.first_training = True
        self.model_trained = 0  # keeps track how many tests were generated when a model was previously trained

    def train(self, I, O, budget_remaining=1.0):

        self.performance.append({})
        discriminator_losses = []
        generator_losses = []
        self.performance[-1]["discriminator_loss"] = discriminator_losses
        self.performance[-1]["generator_loss"] = generator_losses

        # Currently we support only a single OGAN model.
        model = self.get_models(0)[0]

        # Take into account how many tests a previous step (usually random
        # search) has generated.
        self.tests_generated = len(I)

        # TODO: Check that we have previously generated at least a couple of
        #       tests. Otherwise we get a cryptic error.

        # Train the model with the initial tests.
        # ---------------------------------------------------------------------
        if self.first_training or self.tests_generated - self.model_trained >= self.train_delay:
            logging.debug("Training the OGAN model...")
            if not self.first_training and self.reset_each_training:
                # Reset the model.
                model.reset()
            epochs = model.train_settings["epochs"] if not self.first_training else model.train_settings_init["epochs"]
            train_settings = model.train_settings if not self.first_training else model.train_settings_init
            for epoch in range(epochs):
                D_losses, G_losses = model.train_with_batch(I,
                                                            O,
                                                            train_settings=train_settings
                                                            )
                discriminator_losses.append(D_losses)
                generator_losses.append(G_losses)
            self.model_trained = self.tests_generated
        self.first_training = False

    def generate_next_normalized(self, budget_remaining=1.0):

        heap = []
        target_fitness = 0
        entry_count = 0  # this is to avoid comparing tests when two tests added to the heap have the same predicted objective
        N_generated = 0
        N_invalid = 0
        logging.debug("Generating a test using the OGAN model.")

        # Currently we support only a single OGAN model.
        model = self.get_models(0)[0]

        # PerformanceRecordHandler for the current test.
        self.performance.append({})

        while True:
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

        best_test = heap[0][2]
        best_estimated_objective = heap[0][0]

        logging.debug(
            "Chose test {} with predicted minimum objective {}. Generated total {} tests of which {} were invalid.".format(
                best_test, best_estimated_objective, N_generated, N_invalid))

        return best_test, best_estimated_objective

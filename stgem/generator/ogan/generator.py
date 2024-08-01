from typing import List
import heapq, time

from stgem import logging
from stgem.exceptions import GenerationException
from stgem.generator import ZeroLevelGenerator
from stgem.generator.ogan.model import Model, OGAN_Model

class OGAN(ZeroLevelGenerator):
    """Implements the test generator for the online generative adversarial
    network (OGAN) algorithm."""

    default_parameters = {
        "objective_coef": 0.95,
        "N_candidate_tests": 1,
        "invalid_threshold": 100
    }

    def __init__(self,
                 models: List[Model] | Model = None,
                 parameters: dict = None,
                 model_parameters: dict = None):
        super().__init__(models, parameters)
        if len(self.models) > 1:
            raise NotImplementedError("The OGAN generator currently supports only one model.")
        if len(self.models) == 0:
            self.models = [OGAN_Model(parameters=model_parameters)]

    def train(self, I, O, remaining=1.0):
        performance = {}
        discriminator_losses = []
        generator_losses = []
        performance["discriminator_losses"] = discriminator_losses
        performance["generator_losses"] = generator_losses
        
        # Currently we support only a single OGAN model.
        model = self.get_models()[0]
        
        # TODO: Check that we have previously generated at least a couple of
        #       tests. Otherwise we get a cryptic error.
        
        time_start = time.perf_counter()
        
        logging.debug("Training the OGAN model...")
        train_settings = model.train_settings
        epochs = train_settings["epochs"]
        for _ in range(epochs):
            D_losses, G_losses = model.train_with_batch(I,
                                                        O,
                                                        train_settings=train_settings
                                                        )
            discriminator_losses.append(D_losses)
            generator_losses.append(G_losses)
        
        performance["training_time"] = time.perf_counter() - time_start
        
        return performance

    def generate_next_normalized(self, remaining=1.0):
        performance = {}

        heap = []
        target_objective = 0
        entry_count = 0  # this is to avoid comparing tests when two tests added to the heap have the same predicted objective
        N_generated = 0
        N_invalid = 0
        logging.debug("Generating a test using the OGAN model.")

        # Currently we support only a single OGAN model.
        model = self.get_models()[0]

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
                valid_idx = [i for i in range(self.N_candidate_tests) if self.search_space.is_valid(candidate_tests[i]) == 1]
                candidate_tests = candidate_tests[valid_idx]
                N_generated += self.N_candidate_tests
                N_invalid += self.N_candidate_tests - len(valid_idx)
                if candidate_tests.shape[0] == 0:
                    continue

                # Estimate objective function values and add the tests to heap.
                tests_predicted_objective = model.predict_objective(candidate_tests)
                for i in range(len(tests_predicted_objective)):
                    heapq.heappush(heap, (tests_predicted_objective[i], entry_count, candidate_tests[i]))
                    entry_count += 1

                break

            # We go up from 0 like we would go down from 1 when multiplied by self.fitness_coef.
            target_objective = 1 - self.objective_coef * (1 - target_objective)

            # Check if the best predicted test is good enough.
            # Without eps we could get stuck if prediction is always 1.0.
            eps = 1e-4
            if heap[0][0] - eps <= target_objective: break

        # Save information on how many tests needed to be generated etc.
        # -----------------------------------------------------------------
        performance["N_tests_generated"] = N_generated
        performance["N_invalid_tests_generated"] = N_invalid

        best_test = heap[0][2]
        best_estimated_objective = heap[0][0]

        logging.debug("Chose test {} with predicted minimum objective {}. Generated total {} tests of which {} were invalid.".format(best_test, best_estimated_objective, N_generated, N_invalid))

        return best_test, best_estimated_objective, performance

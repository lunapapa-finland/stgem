from typing import List
import time

from stgem import logging
from stgem.generator import ZeroLevelGenerator
from stgem.generator.ogan.model import Model, OGAN_Model

class OGAN(ZeroLevelGenerator):
    """Implements the test generator for the online generative adversarial
    network (OGAN) algorithm."""

    default_parameters = {}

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
        # Currently we support only a single OGAN model.
        model = self.get_models()[0]

        time_start = time.perf_counter()

        try:
            candidate_test = model.generate_test()
        except:
            raise

        estimated_objective = model.predict_objective(candidate_test)[0]
        
        return candidate_test.reshape(-1), estimated_objective, {"generation_time": time.perf_counter() - time_start}

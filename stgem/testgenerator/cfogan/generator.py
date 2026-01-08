from typing import List
from copy import deepcopy

from stgem.testgenerator.ogan.generator import OGAN
from stgem.testgenerator.cfogan.model import ContinousFalsification_Model
from stgem.testsuitegenerator.parameters import get_parameters

class ContinousFalsification(OGAN):
    """Implements the test generator for the Continous Falsification algorithm with transfer learning capabilities."""

    def __init__(self,
                models: List[ContinousFalsification_Model] | ContinousFalsification_Model = None,
                parameters: dict = None,
                model_parameters: dict = None,
                shrink_factor=None,
                freeze_except_last=False,
                generator_pretrained=None,
                discriminator_pretrained=None,
                adaptation_mode="both",
                verbose=False):

        self.shrink_factor = shrink_factor
        self.freeze_except_last = freeze_except_last
        self.generator_pretrained = generator_pretrained
        self.discriminator_pretrained = discriminator_pretrained
        self.adaptation_mode = adaptation_mode
        self.verbose = verbose

        if models is None:
            models = [ContinousFalsification_Model(
                        parameters=model_parameters, 
                        adaptation_mode=adaptation_mode,
                        shrink_factor=shrink_factor,
                        verbose=verbose)]
            
        super().__init__(models=models, parameters=parameters, model_parameters=model_parameters)
        
    def setup(self, search_space=None, input_dimension=0):
        """Set up the generator with a search space."""
        if self.setup_done: return
        super().setup(search_space=search_space, input_dimension=input_dimension)

        if self.generator_pretrained or self.discriminator_pretrained:
            if self.verbose:
                print(f"Loading pretrained weights - Generator: {self.generator_pretrained}, Discriminator: {self.discriminator_pretrained}")
            for model in self.models:
                model.load_pretrained_weights(
                    generator_path=self.generator_pretrained,
                    discriminator_path=self.discriminator_pretrained
                )
        if self.freeze_except_last:
                if self.verbose:
                    print("Applying layer freezing for transfer learning")
                for model in self.models:
                    model.freeze_layers()
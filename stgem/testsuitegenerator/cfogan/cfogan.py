import os

from stgem.testsuitegenerator.ogan.ogan import OGAN_TestSuiteGenerator
from stgem.testgenerator.cfogan.generator import ContinousFalsification
from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.sut import SystemUnderTest
from stgem.testsuitegenerator.parameters import get_parameters
from stgem.testgenerator.random import RandomGenerator, Uniform, LHS
from stgem.testsuitegenerator.cfogan.helpers import pretrained_weight_paths, save_cfogan_weights

from stgem.testsuitegenerator import TestSuiteGenerator

class ContinousFalsification_TestSuiteGenerator(OGAN_TestSuiteGenerator):
    """Implements the ContinousFalsification test suite generator with transfer learning capabilities."""

    default_parameters = {}

    def __init__(self,
                 # pylint: disable=too-many-arguments,too-many-positional-arguments,unused-argument
                 *,
                sut: SystemUnderTest | None = None,
                goal: Monitor | None = None,
                limit: Limit | None = None,
                parameters: dict = None,
                generator_parameters: dict = None,
                model_parameters: dict = None,
                freeze_except_last: bool = True,
                generator_pretrained: str = None,
                discriminator_pretrained: str = None,
                adaptation_mode: str = "both",
                random_search_proportion: float = None,
                shrink_factor: float = 0.85,
                pretrained_root: str = "pretrained_models",
                replica_idx: int = 0,
                formula_idx: int = 0,
                model_idx: int = 0,
                auto_transfer: bool = True,
                auto_save_weights: bool = True,
                verbose: bool = False):
        
        # Only create default parameters if none are provided
        if parameters is None:
            if verbose:
                print("WARNING: No parameters provided to ContinousFalsificationAlgorithm, using defaults")
            parameters = get_parameters(identifier="cf", execution_budget=1000, network_type="convolution")
            if generator_parameters is not None:
                parameters["generator_parameters"] = generator_parameters
            if model_parameters is not None:
                parameters["model_parameters"] = model_parameters
            if random_search_proportion is not None:
                parameters["random_search_proportion"] = random_search_proportion
        else:
            if verbose:
                print(f"Using provided parameters with execution_budget: {parameters.get('execution_budget', 'unknown')}")
            if generator_parameters is not None:
                parameters["generator_parameters"] = generator_parameters
            if model_parameters is not None:
                parameters["model_parameters"] = model_parameters
            if random_search_proportion is not None:
                parameters["random_search_proportion"] = random_search_proportion


        # Initialize with parent constructor
        super().__init__(sut=sut, goal=goal, limit=limit, parameters=parameters)

        # Store ContinousFalsification-specific parameters
        self.freeze_except_last = freeze_except_last
        self.generator_pretrained = generator_pretrained
        self.discriminator_pretrained = discriminator_pretrained
        self.adaptation_mode = adaptation_mode
        self.verbose = verbose
        self.shrink_factor = shrink_factor
        self.cfogan_selected = 0
        self.pretrained_root = pretrained_root
        self.replica_idx = replica_idx
        self.formula_idx = formula_idx
        self.model_idx = model_idx
        self.auto_transfer = auto_transfer
        self.auto_save_weights = auto_save_weights
        self._auto_generator_path = None
        self._auto_discriminator_path = None
        
    def initialize(self):
        if self.has_been_initialized: return

        TestSuiteGenerator.initialize(self)

        if self.search_space is None:
            raise RuntimeError("Search space not set up when initializing the test suite generator.")

        self.random_search_limit = (1 - self.random_search_proportion) * self.limit.remaining()
        random_search = self.random_search.lower()
        if random_search == "uniform":
            random_model = Uniform()
        elif random_search == "lhs":
            random_model = LHS({"samples": self.lhs_samples})
        else:
            raise ValueError(f"Unknown random search type '{random_search}'.")
        self.random_generator = RandomGenerator(random_model)
        self.random_generator.setup(search_space=self.search_space)

        if "random_exploration_probability" in self.parameters and self.random_exploration_probability > 0.0:
            self.random_exploration = True
            self.explore_generator = RandomGenerator(Uniform())
            self.explore_generator.setup(search_space=self.search_space)
            if "exploration_warm_up" not in self.parameters:
                self.parameters["exploration_warm_up"] = 30

        generator_parameters = self.parameters["generator_parameters"] if "generator_parameters" in self.parameters else None
        model_parameters = self.parameters["model_parameters"] if "model_parameters" in self.parameters else None

        if isinstance(generator_parameters, dict):
            if "generator_pretrained" in generator_parameters:
                self.generator_pretrained = generator_parameters.pop("generator_pretrained")
            if "discriminator_pretrained" in generator_parameters:
                self.discriminator_pretrained = generator_parameters.pop("discriminator_pretrained")

        if self.auto_transfer and self.generator_pretrained is None and self.discriminator_pretrained is None:
            if self.model_idx > 0:
                prev_gen, prev_disc = pretrained_weight_paths(
                    pretrained_root=self.pretrained_root,
                    replica_idx=self.replica_idx,
                    formula_idx=self.formula_idx,
                    model_idx=self.model_idx - 1,
                )
                self.generator_pretrained = prev_gen if os.path.exists(prev_gen) else None
                self.discriminator_pretrained = prev_disc if os.path.exists(prev_disc) else None

        if self.auto_save_weights:
            self._auto_generator_path, self._auto_discriminator_path = pretrained_weight_paths(
                pretrained_root=self.pretrained_root,
                replica_idx=self.replica_idx,
                formula_idx=self.formula_idx,
                model_idx=self.model_idx,
            )

        # Create ContinousFalsification generator with the specified parameters
        self.cfogan_generator = ContinousFalsification(
            parameters=generator_parameters,
            model_parameters=model_parameters,
            freeze_except_last=self.freeze_except_last, 
            generator_pretrained=self.generator_pretrained,
            discriminator_pretrained=self.discriminator_pretrained,
            adaptation_mode=self.adaptation_mode,
            shrink_factor=self.shrink_factor,
            verbose=self.verbose
        )
        self.cfogan_generator.setup(search_space=self.search_space)

        self.perform_generator_training = False
        self.never_trained = True
        self.not_trained_count = 0

    def get_generator(self):
        """Returns the underlying ContinousFalsification generator."""
        return self.cfogan_generator

    def finalize_run(self, data):
        if self.auto_save_weights and self._auto_generator_path and self._auto_discriminator_path:
            save_cfogan_weights(
                tsg=self,
                generator_path=self._auto_generator_path,
                discriminator_path=self._auto_discriminator_path,
            )

    def select_generator(self):
        if self.limit.remaining() > self.random_search_limit:
            generator = self.random_generator
            self.perform_generator_training = False
        else:
            if (
                self.random_exploration
                and self.cfogan_selected > self.exploration_warm_up
                and self.search_space.get_rng("numpy").uniform() <= self.random_exploration_probability
            ):
                generator = self.explore_generator
                self.perform_generator_training = False
            else:
                generator = self.cfogan_generator
                self.perform_generator_training = self.never_trained or self.not_trained_count >= self.train_delay - 1
                self.never_trained = False
                self.cfogan_selected += 1
    
        return generator


ContinousFalsificationAlgorithm = ContinousFalsification_TestSuiteGenerator

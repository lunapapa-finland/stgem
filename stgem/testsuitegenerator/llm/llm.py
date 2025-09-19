from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.rng import RandomNumberGenerator
from stgem.sut import SystemUnderTest
from stgem.testgenerator.llm.generator import LLM
from stgem.testgenerator.random import RandomGenerator, Uniform, LHS
from stgem.testsuitegenerator import TestSuiteGenerator, ExploreExploitOneGoal
from stgem.testsuitegenerator.parameters import get_LLM_parameters as get_parameters
from stgem import logging


class LLM_TestSuiteGenerator(ExploreExploitOneGoal):
    """
    Hyper-heuristic TSG (cadence only) for LLM-based search.

    - Phase 1: initial random search for a fraction of the budget.
    - Phase 2: use LLM generator for all subsequent steps.
    - Policy updates: trigger after every `policy_update_frequency` executed LLM steps.
      The first LLM usage does NOT train (initial policy is set up by generator/model on setup()).

    All policy content (initial/rethink prompts, parsing) lives in the generator/model.
    This TSG only decides when to call `generator.train_on_search_space()`.
    """

    default_parameters = {}

    def __init__(
        self,
        *,
        sut: SystemUnderTest | None = None,
        goal: Monitor | None = None,
        limit: Limit | None = None,
        parameters: dict | None = None,
    ):
        if parameters is None:
            parameters = get_parameters("default")

        TestSuiteGenerator.__init__(  
            self, sut=sut, goal=goal, limit=limit, parameters=parameters
        )

        # Generators
        self.random_generator: RandomGenerator | None = None
        self.llm_generator: LLM | None = None

        # Random search config (defaults finalized in initialize())
        self.random_search_proportion: float = getattr(self, "random_search_proportion", 0.0)
        self.random_search: str = getattr(self, "random_search", "uniform")
        self.lhs_samples: int = getattr(self, "lhs_samples", 1)
        self.random_search_limit: float = 0.0  # set in initialize()

        # Policy update cadence
        self.policy_update_frequency: int = 0  # set in initialize()
        self._llm_steps_since_update: int = 0  # increments in finalize_step()
        self._training_due: bool = False       # set in finalize_step(), consumed in select_generator()

        # Per-iteration flags (for finalize accounting)
        self._selected_llm_this_step: bool = False
        self._trained_this_step: bool = False

        # Global counter 
        self._total_steps_executed: int = 0

        # Flags used by ExploreExploitOneGoal.step()
        self.perform_llm_generator_policy_update: bool = False
        self.perform_generator_training: bool = False
        self.not_trained_count: int = 0

        # Other defaults some code may read
        self.reset_each_training: bool = getattr(self, "reset_each_training", False)
        self.robustness_threshold: float = 0.0

    def __str__(self):
        return f"{self.__class__.__name__}"

    def setup(
        self,
        sut: SystemUnderTest | None = None,
        goal: Monitor | None = None,
        limit: Limit | None = None,
        seed: int | None = None,
        rng: RandomNumberGenerator | None = None,
    ):
        TestSuiteGenerator.setup(self, sut=sut, goal=goal, limit=limit, seed=seed, rng=rng)

    def initialize(self):
        if self.has_been_initialized:
            return
        TestSuiteGenerator.initialize(self)

        if self.search_space is None:
            raise RuntimeError("Search space not set up when initializing the LLM_TestSuiteGenerator.")

        # -------- Initial random search portion --------
        # Pull from self.parameters if these weren't set on self already
        self.random_search_proportion = float(
            getattr(self, "random_search_proportion", self.parameters.get("random_search_proportion", 0.0))
        )
        self.random_search = str(
            getattr(self, "random_search", self.parameters.get("random_search", "uniform"))
        ).lower()
        self.lhs_samples = int(
            getattr(self, "lhs_samples", self.parameters.get("lhs_samples", 1))
        )

        self.random_search_limit = (1.0 - self.random_search_proportion) * self.limit.remaining()

        if self.random_search == "uniform":
            random_model = Uniform()
        elif self.random_search == "lhs":
            random_model = LHS({"samples": self.lhs_samples})
        else:
            raise ValueError(f"Unknown random search type '{self.random_search}'.")

        self.random_generator = RandomGenerator(random_model)
        self.random_generator.setup(search_space=self.search_space)

        # -------- LLM generator wiring --------
        if "policy_update_frequency" not in self.parameters or self.parameters["policy_update_frequency"] is None:
            raise ValueError("The parameter 'policy_update_frequency' must be specified for LLM test suite generator.")
        self.policy_update_frequency = int(self.parameters["policy_update_frequency"])
        if self.policy_update_frequency < 1:
            raise ValueError("'policy_update_frequency' must be >= 1.")

        generator_parameters = self.parameters.get("generator_parameters")
        model_parameters = self.parameters.get("model_parameters")

        self.llm_generator = LLM(parameters=generator_parameters, model_parameters=model_parameters)
        self.llm_generator.setup(search_space=self.search_space)

        # Cadence/reset
        self._llm_steps_since_update = 0
        self._training_due = False
        self._selected_llm_this_step = False
        self._trained_this_step = False
        self._total_steps_executed = 0

        self.perform_llm_generator_policy_update = False
        self.perform_generator_training = False
        self.not_trained_count = 0

    def set_generator(self, random_generator=None, generator=None):
        # Managed internally
        raise NotImplementedError()

    def select_generator(self):
        # Reset per-iteration markers (finalize_step will set them based on what happens this round)
        self._selected_llm_this_step = False
        self._trained_this_step = False

        # Phase 1 — random search
        if self.limit.remaining() > self.random_search_limit:
            self.perform_llm_generator_policy_update = False
            self.perform_generator_training = False
            return self.random_generator

        # Phase 2 — LLM generator
        self._selected_llm_this_step = True

        # BUGFIX: Force initial training on first LLM selection
        first_llm_selection = (self._llm_steps_since_update == 0 and not self._trained_this_step)
        
        # If a multiple of frequency was reached on the previous iteration
        # OR this is the first time we're using the LLM, schedule training
        self.perform_llm_generator_policy_update = self._training_due or first_llm_selection
        self.perform_generator_training = self._training_due or first_llm_selection

        return self.llm_generator

    def train_generator(self, generator):
        """
        For LLM, training == request the generator/model to update its policy using history.
        """
        if not self.perform_llm_generator_policy_update or isinstance(generator, RandomGenerator):
            self.not_trained_count += 1
            self._trained_this_step = False
            return {}

        # Optional reset compatibility (usually NOP for LLM)
        # if self.reset_each_training:
        #     try:
        #         for model in generator.get_models():
        #             model.reset()
        #     except AttributeError:
        #         pass

        perf = generator.train_on_search_space(remaining=self.limit.remaining())
        # Log both the completed LLM batch size and the global step index
        logging.info(
            f"LLM policy updated at global step {self._total_steps_executed} after {self._llm_steps_since_update} executed using LLM generator."
        )

        # We trained this iteration, so a new cycle starts now.
        self._trained_this_step = True
        self._training_due = False
        self._llm_steps_since_update = 0

        # Clear flags expected by parent loop
        self.perform_llm_generator_policy_update = False
        self.perform_generator_training = False
        self.not_trained_count = 0
        return perf


    def finalize_step(self, data, step_result):
        """
        Called by the runner after each executed step.
        We:
          - increment a global step counter (random + LLM),
          - count one LLM step if the LLM generator was used,
          - when the count hits an exact multiple of policy_update_frequency,
            mark that next iteration should train.
        """
        self._total_steps_executed += 1

        if self._selected_llm_this_step:
            self._llm_steps_since_update += 1
            if self.policy_update_frequency > 0 and (self._llm_steps_since_update % self.policy_update_frequency) == 0:
                self._training_due = True

        # keep parent hook (currently a no-op, but future-proof)
        return super().finalize_step(data, step_result)

LLMAlgorithm = LLM_TestSuiteGenerator

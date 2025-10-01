from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.rng import RandomNumberGenerator
from stgem.sut import SystemUnderTest
from stgem.testgenerator.llm.llmpolicyupdater import LLM_as_Policy_Updater
from stgem.testgenerator.llm.llmgenerator import LLM_as_Generator
from stgem.testgenerator.random import RandomGenerator, Uniform, LHS
from stgem.testsuitegenerator import TestSuiteGenerator, ExploreExploitOneGoal
from stgem.testsuitegenerator.parameters import get_LLM_parameters as get_parameters
from stgem import logging
from stgem.limit import CombinedLimit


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
        robustness_threshold: float = 0.0,
    ):
        if parameters is None:
            parameters = get_parameters("default")

        TestSuiteGenerator.__init__(  
            self, sut=sut, goal=goal, limit=limit, parameters=parameters
        )
        # legacy parameters
        self.random_search_limit: float = 0.0
        self.robustness_threshold: float = robustness_threshold

        # Generators
        self.random_generator: RandomGenerator | None = None
        self.llm_generator: LLM_as_Policy_Updater | LLM_as_Generator | None = None

        # Policy update cadence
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
        if self.policy_update_frequency is None:
            raise ValueError("The parameter 'policy_update_frequency' must be specified for LLM test suite generator.")
        if not isinstance(self.policy_update_frequency, int):
            raise ValueError("The parameter 'policy_update_frequency' must be an integer.")
        if self.policy_update_frequency < 1:
            raise ValueError("'policy_update_frequency' must be >= 1.")
        if self.generator_type not in ["LLM_as_Generator", "LLM_as_Policy_Updater"]:
            raise ValueError(f"Unknown generator_type '{self.generator_type}'. Must be 'LLM_as_Generator' or 'LLM_as_Policy_Updater'.")
        if self.generator_type == "LLM_as_Generator":
            self.llm_generator = LLM_as_Generator(
                generator_parameters=self.generator_parameters,
                client_parameters=self.client_parameters,
                prompt_parameters=self.prompt_parameters,
            )
        else:
            self.llm_generator = LLM_as_Policy_Updater(
                generator_parameters=self.generator_parameters,
                client_parameters=self.client_parameters,
                prompt_parameters=self.prompt_parameters,
            )

        if isinstance(self.limit, CombinedLimit): 
            resource_limits, goal_limits = self.limit.get_limits()
            search_limit_count = round((1 - self.random_search_limit) * resource_limits.get_limit("executed_tests"))
        else:
            search_limit_count = round((1 - self.random_search_limit) * self.limit.get_limit("executed_tests"))
        
        self.llm_generator.setup(sut=self.sut, search_space=self.search_space, 
                                 limit = self.limit, goal = self.goal, 
                                 robustness_threshold=self.robustness_threshold, 
                                 random_search_limit=search_limit_count,
                                 policy_update_frequency = self.policy_update_frequency
                                 )

        # Informative log: show per-run UUID and resolved log paths (interactions/strategy/policy)
        try:
            client = getattr(self.llm_generator, "client", None)
            cparams = getattr(client, "parameters", {}) if client is not None else {}
            run_id = cparams.get("run_id")
            logging.info(
                f"LLM run initialized: run_id={run_id}\n"
            )
            # Extra debug for limits state at init
            try:
                logging.debug(f"LLM TSG init: limit.used={self.limit.used()} limits={self.limit.limits}")
            except Exception:
                pass
        except Exception:
            pass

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
        rem = self.limit.remaining() if hasattr(self, "limit") and self.limit is not None else 0.0
        try:
            logging.debug(f"LLM TSG select_generator: remaining={rem:.4f}, random_threshold={getattr(self, 'random_search_limit', None)}")
        except Exception:
            pass
        if rem > self.random_search_limit:
            self.perform_llm_generator_policy_update = False
            self.perform_generator_training = False
            try:
                logging.debug("LLM TSG select_generator: using RANDOM generator phase")
            except Exception:
                pass
            return self.random_generator

        # Phase 2 — LLM generator
        self._selected_llm_this_step = True

        # BUGFIX: Force initial training on first LLM selection
        first_llm_selection = (self._llm_steps_since_update == 0 and not self._trained_this_step)
        
        # If a multiple of frequency was reached on the previous iteration
        # OR this is the first time we're using the LLM, schedule training
        self.perform_llm_generator_policy_update = self._training_due or first_llm_selection
        self.perform_generator_training = self._training_due or first_llm_selection

        try:
            logging.debug(
                f"LLM TSG select_generator: using LLM generator | due={self._training_due} first={(self._llm_steps_since_update == 0 and not self._trained_this_step)}"
            )
        except Exception:
            pass
        return self.llm_generator

    def train_generator(self, generator):
        """
        For LLM, training == request the generator/model to update its policy using history.
        """
        if not self.perform_llm_generator_policy_update or isinstance(generator, RandomGenerator):
            self.not_trained_count += 1
            self._trained_this_step = False
            try:
                logging.debug("LLM TSG train_generator: skipped training (either not due or random phase)")
            except Exception:
                pass
            return {}

        # Provide explicit context so downstream can classify/log properly
        context = {
            "is_training": True,
            "origin": self.__class__.__name__,
            "role": getattr(generator, "__class__", type(generator)).__name__,
        }
        perf = generator.train_on_search_space(remaining=self.limit.remaining(), **context)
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

        return super().finalize_step(data, step_result)

LLMAlgorithm = LLM_TestSuiteGenerator

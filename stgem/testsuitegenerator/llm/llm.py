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
        - Policy updates: triggered when the LLM has failed to improve robustness for
            `n_no_improve` consecutive steps (first LLM usage still performs an initial training).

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

        # Training cadence state
        self._should_train_next: bool = False  # Raised by finalize_step when patience threshold reached
        self._should_train_now: bool = False   # Consumed by train_generator within the next iteration
        self._has_trained: bool = False        # Tracks whether at least one training round has been executed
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

        try:
            if isinstance(self.limit, CombinedLimit): 
                resource_limits, goal_limits = self.limit.get_limits()
                initial_random_search_count = round((1 - self.random_search_limit) * resource_limits.get_limit("executed_tests"))
            else:
                initial_random_search_count = round((1 - self.random_search_limit) * self.limit.get_limit("executed_tests"))
        except Exception as e:
            raise RuntimeError(f"Currently only supports limit object which include 'executed_tests': {e}")

        patience_value = getattr(self, "n_no_improve", 1)
        try:
            training_patience = max(1, int(patience_value))
        except (TypeError, ValueError):
            raise ValueError("The parameter 'n_no_improve' must be a positive integer.")

        self.llm_generator.setup(
            sut=self.sut,
            search_space=self.search_space,
            limit=self.limit,
            goal=self.goal,
            robustness_threshold=self.robustness_threshold,
            initial_random_search_count=initial_random_search_count,
            training_patience=training_patience,
            n_no_improve=self.n_no_improve
        )

        # Informative log: show per-run UUID and resolved log paths (interactions/strategy/policy)
        logging.info(f"LLM run initialized: run_id={self.llm_generator.client.parameters.get('run_id')}\n")


        # Cadence/reset
        self._not_improved_count = 0
        self._should_train_next = False
        self._should_train_now = False
        self._has_trained = False
        self.not_trained_count = 0


    def select_generator(self):
        # Phase 1 — random search
        remaining = self.limit.remaining() if hasattr(self, "limit") and self.limit is not None else 0.0
        try:
            logging.debug(
                f"LLM TSG select_generator: remaining={remaining:.4f}, random_threshold={getattr(self, 'random_search_limit', None)}"
            )
        except Exception:
            pass

        if remaining > self.random_search_limit:
            # Still in random warm-up phase; defer any pending LLM training.
            self._should_train_now = False
            try:
                logging.debug("LLM TSG select_generator: using RANDOM generator phase")
            except Exception:
                pass
            return self.random_generator

        # Phase 2 — LLM generator
        if not self._has_trained:
            # Always run an initial training round the first time we rely on the LLM.
            self._should_train_now = True
        elif self._should_train_next:
            self._should_train_now = True
        else:
            self._should_train_now = False

        try:
            logging.debug(
                f"LLM TSG select_generator: using LLM generator | should_train={self._should_train_now} pending={self._should_train_next}"
            )
        except Exception:
            pass
        return self.llm_generator

    def train_generator(self, generator):
        """
        For LLM, training == request the generator/model to update its strategies/policy using history.
        """
        if generator is None:
            return {}

        if generator is self.random_generator:
            self.not_trained_count += 1
            try:
                logging.debug("LLM TSG train_generator: skipped training (random phase)")
            except Exception:
                pass
            return {}

        if generator is not self.llm_generator or not self._should_train_now:
            self.not_trained_count += 1
            try:
                logging.debug("LLM TSG train_generator: skipped training (patience not met)")
            except Exception:
                pass
            return {}

        trigger_count = self._not_improved_count
        reason = (
            "initial LLM warm-up"
            if not self._has_trained
            else f"{max(trigger_count, self.n_no_improve)} consecutive non-improving LLM steps"
        )

        perf = generator.train_on_search_space(remaining=self.limit.remaining())
        logging.info(f"LLM policy updated ({reason}).")

        # Reset cadence state after training
        self._has_trained = True
        self._should_train_now = False
        self._should_train_next = False
        self._not_improved_count = 0
        self.not_trained_count = 0

        return perf


    def _best_robustness(self, data):

        try:
            # Check if 'robustness' column exists
            if 'robustness' not in data.columns:
                raise KeyError("Column 'robustness' not found in DataFrame")
            
            # Convert robustness column to float, raising ValueError if conversion fails
            robustness_values = data['robustness'].astype(float)
            
            # Return the maximum robustness value
            return robustness_values.min()  # Assuming lower robustness is better (falsification)
                
        except (KeyError, ValueError) as e:
            # Re-raise the exception to be caught by the caller
            raise


    def finalize_step(self, data, step_result):
        """Update patience counters after each executed step."""

        try:
            best_robustness = self._best_robustness(data)
        except Exception as e:
            raise RuntimeError(f"Error obtaining best robustness: {e}") from e

        try:
            current_robustness = float(step_result["robustness"])
        except (KeyError, TypeError, ValueError) as e:
            raise RuntimeError(f"Error processing step_result['robustness']: {e}") from e

        generator_name = step_result.get("generator")
        llm_active = (
            self.llm_generator is not None
            and generator_name == self.llm_generator.__class__.__name__
        )

        if llm_active:
            if best_robustness <= current_robustness:
                self._not_improved_count += 1
                if self._not_improved_count >= self.n_no_improve:
                    if not self._should_train_next:
                        logging.debug(
                            f"LLM TSG: No improvement in best robustness for {self._not_improved_count} consecutive LLM steps. Scheduling training."
                        )
                    self._should_train_next = True
            else:
                self._not_improved_count = 0
                self._should_train_next = False
        else:
            # Random exploration or other generators reset the patience window.
            self._not_improved_count = 0
            self._should_train_next = False

        return super().finalize_step(data, step_result)

LLMAlgorithm = LLM_TestSuiteGenerator

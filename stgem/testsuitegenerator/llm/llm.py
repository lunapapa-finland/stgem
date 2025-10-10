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
import random
import pandas as pd

class LLM_TestSuiteGenerator(ExploreExploitOneGoal):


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
        self.robustness_threshold: float = robustness_threshold

        # Generators
        self.random_generator: RandomGenerator | None = None
        self.llm_generator: LLM_as_Policy_Updater | LLM_as_Generator | None = None
        
        # internal results storage for prompting
        self.internal_results = pd.DataFrame()

        # min robustness observed so far
        self.min_robustness: float = 1.0

        # no of steps
        self.step_count: int = 0

        # intermediate state for patience counting
        self.llm_generation_configuration_mode: str | None = None
        self.training_patience: int | None = None
        self._not_improved_count: int = 0
        self._should_train_next: bool = False  # Raised by finalize_step when patience threshold reached
        self._has_trained : bool = False        # Tracks whether at least one training round for LLM generator with strict mode has been executed

        # Exploration probability 
        self.exploration_probability: float = 1.0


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


        if self.random_search == "uniform":
            random_model = Uniform()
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

        if self.generator_parameters['llm_generation_configuration']['mode'] == 'strict':
            self.llm_generation_configuration_mode = 'strict'
            self.training_patience = self.generator_parameters['llm_generation_configuration']['strict']['training_patience']
        elif self.generator_parameters['llm_generation_configuration']['mode'] == 'relaxed':
            self.llm_generation_configuration_mode = 'relaxed'
            self.training_patience = None


        self.llm_generator.setup(
            sut=self.sut,
            search_space=self.search_space,
            limit=self.limit,
            goal=self.goal,
            robustness_threshold=self.robustness_threshold,
            training_patience=self.training_patience,
        )

        # Informative log: show per-run UUID and resolved log paths (interactions/strategy/policy)
        logging.info(f"LLM run initialized: run_id={self.llm_generator.client.parameters.get('run_id')}\n")

    def step(self):
        """
        overwrite the step function for LLM-specific explore-exploit strategy.
        """

        # Select the generator to be trained and which is to be used to
        # generate a test with.
        generator = self.select_generator()


        # Train the selected generator.
        training_performance = self.train_generator(generator, internal_history=self.internal_results)
        if "training_time" in training_performance:
            self.limit.add("training_time", training_performance["training_time"])

        if "strategies" in training_performance:
            internal_results_entry = {
                "type": "training",
                "generator": generator.__class__.__name__,
                "strategies": training_performance["strategies"]
            }
            self.internal_results = pd.concat([self.internal_results, pd.DataFrame([internal_results_entry])], ignore_index=True)

        resources_remaining = self.limit.remaining()

        # Generate the next test.
        if not isinstance(generator, LLM_as_Generator): # Random generator training and generation phase
            input_fv, robustness_estimate, generation_performance = generator.generate_next(remaining=resources_remaining)
            generation_performance["reason"] = "This inputs are generated by random generator."
        else: # LLM generator training and generation phase 
            input_fv, robustness_estimate, generation_performance = generator.generate_next(remaining=resources_remaining, internal_history=self.internal_results)
            assert "reason" in generation_performance, "LLM_as_Generator must provide a reason for generation."
        if "generation_time" in generation_performance:
            self.limit.add("generation_time", generation_performance["generation_time"])

        # Execute a test.
        output_fv, output_features = self.sut.execute_test_fv(input_fv)
        self.limit.add("executed_tests")
        if "execution_time" in output_features:
            self.limit.add("execution_time", output_features["execution_time"])

        # Find robustness for the system trace.
        robustness = self.goal(input_fv | output_fv)
        if robustness <= self.robustness_threshold:
            self.limit.add("critical_test_count")
        self.min_robustness = min(robustness, self.min_robustness)

        self.search_space.record(input_fv, robustness)

        internal_results_entry = {
            "type": "generation",
            "generator": generator.__class__.__name__,
            "inputs": input_fv.pack(),
            "robustness": robustness,
            "estimated_robustness": robustness_estimate,
            "reason": generation_performance["reason"],
        }
        self.internal_results = pd.concat([self.internal_results, pd.DataFrame([internal_results_entry])], ignore_index=True)

        r = {
            "generator": generator.__class__.__name__,
            "robustness": robustness,
            "estimated_robustness": robustness_estimate
        }
        r = r | input_fv.to_dict() | output_fv.to_dict()
        return r


    def select_generator(self):
        
        if random.random() < self.exploration_probability:
            return self.random_generator
        else:
            return self.llm_generator


    def train_generator(self, generator, internal_history: pd.DataFrame | None = None):
        """
        For LLM, training == request the generator/model to update its strategies/policy using history.
        """
        if generator is None:
            raise ValueError("Generator is None in LLM_TestSuiteGenerator.train_generator(), there must be a generator set all the time.")
        
        if not isinstance(generator, LLM_as_Generator): 
            logging.debug("LLM TSG train_generator: skipped training (random phase)")
            return {}
        elif self.llm_generation_configuration_mode == 'relaxed':
            logging.debug("LLM TSG train_generator: skipped training (relaxed mode)")
            return {}
        elif self.llm_generation_configuration_mode == 'strict':
            if not self._has_trained:
                reason = "initial LLM training to ask for strategies"
                # generator.set_warmup_number(init_no_of_random_search=self.step_count)  # Ensure any warm-up steps are done before first training
                perf = generator.train_on_search_space(remaining=self.limit.remaining(), internal_history=internal_history)
                logging.info(f"{self.llm_generation_configuration_mode} is choosen, LLM strategies are requested to be updated due to ({reason}).")
                self._has_trained = True
                return perf
            else:
                if self._should_train_next:
                    try: 
                        reason = f"{self.training_patience} consecutive non-improving LLM steps"
                        perf = generator.train_on_search_space(remaining=self.limit.remaining(), internal_history=internal_history)
                        logging.info(f"{self.llm_generation_configuration_mode} is choosen, LLM strategies are requested to be updated due to ({reason}).")
                        self._not_improved_count = 0
                        self._should_train_next = False
                    except Exception as e:
                        raise RuntimeError(f"Error during LLM training: {str(e)}")
                    return perf
                else:
                    logging.debug("LLM TSG train_generator: skipped training (patience not met)")
                    return {}
        else:
            raise ValueError("LLM generation configuration mode not set correctly.")

    def finalize_step(self, data, step_result):
        # update the exploration probability based on decay, this is a global step counter
        self.step_count += 1
        self.exploration_probability = self.min_robustness * self.decay_rate ** self.step_count

        # Update patience counters _not_improved_count after each executed step only if llm_generation_configuration_mode is strict.
        if step_result.get("generator") == 'LLM_as_Generator':
            if self.llm_generation_configuration_mode == 'strict':
                if self.min_robustness <= float(step_result["robustness"]):
                    self._not_improved_count += 1
                    if self._not_improved_count >= self.training_patience:
                        self._should_train_next = True
                else:
                    self._not_improved_count = 0
                    self._should_train_next = False

        return super().finalize_step(data, step_result)

LLMAlgorithm = LLM_TestSuiteGenerator

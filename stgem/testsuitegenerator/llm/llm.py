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
import math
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

        # --- EXP3 state tracking ---
        self._exp3_weights: list[float] | None = None
        self._exp3_probabilities: list[float] | None = None
        self._exp3_last_selected_index: int | None = None
        self._exp3_last_probability: float | None = None
        self._exp3_last_selected_label: str | None = None
        self._exp3_arm_names: list[str] | None = None
        self._exp3_previous_min: float | None = None
        self._exp3_gamma: float = 0.0
        self._exp3_epsilon: float = 0.0
        self._exp3_arm_count: int = 0
        self._exp3_last_reward: float | None = None
        self._exp3_use_dynamic_window: bool = False
        self._exp3_reward_histories: list[list[float]] | None = None
        self._exp3_window_min: int = 1
        self._exp3_window_max: int | None = None
        self._exp3_window_shrink_target: float | None = None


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

        self._initialize_exp3()

        # Informative log: show per-run UUID and resolved log paths (interactions/strategy/policy)
        logging.info(f"LLM run initialized: run_id={self.llm_generator.client.parameters.get('run_id')}\n")

    def _initialize_exp3(self):
        arm_names = list(getattr(self, "exp3_arms", []) or [])
        if not arm_names:
            raise ValueError("EXP3 configuration requires at least one arm.")
        arm_count = len(arm_names)

        weights = list(getattr(self, "exp3_weight", []) or [])

        # If no weights are provided, start with uniform weights.
        if not weights:
            weights = [1.0 for _ in range(arm_count)]

        if len(weights) != arm_count:
            raise ValueError("Mismatch between 'exp3_arm_length' and number of provided 'exp3_weight' entries.")

        sanitized_weights: list[float] = []
        for weight in weights:
            w = float(weight)
            if not math.isfinite(w) or w <= 0.0:
                w = 1e-6
            sanitized_weights.append(w)

        gamma_param = getattr(self, "exp3_gamma", None)
        if gamma_param is not None:
            try:
                gamma = float(gamma_param)
            except (TypeError, ValueError):
                raise ValueError("EXP3 gamma override must be a real number.")
        else:
            gamma = math.sqrt(
                arm_count * math.log(arm_count)
                / max((math.e - 1.0) * max(int(self.execution_budget), 1), 1.0)
            )
        gamma = min(1.0, max(0.0, gamma))

        epsilon = float(getattr(self, "exp3_epsilon", 0.05))
        epsilon = min(1.0, max(0.0, epsilon))

        window_min_param = getattr(self, "exp3_window_min", 1)
        try:
            window_min = int(window_min_param)
        except (TypeError, ValueError):
            raise ValueError("EXP3 window minimum must be an integer")
        window_min = max(1, window_min)

        window_max_param = getattr(self, "exp3_window_max", None)
        if window_max_param is not None:
            try:
                window_max = int(window_max_param)
            except (TypeError, ValueError):
                raise ValueError("EXP3 window maximum must be an integer")
            if window_max < window_min:
                window_max = window_min
        else:
            window_max = None

        shrink_target_param = getattr(self, "exp3_window_shrink_target", None)
        if shrink_target_param is not None:
            try:
                shrink_target = float(shrink_target_param)
            except (TypeError, ValueError):
                raise ValueError("EXP3 window shrink target must be a real number")
            if shrink_target <= 0.0:
                raise ValueError("EXP3 window shrink target must be positive")
        else:
            shrink_target = None

        self._exp3_weights = sanitized_weights
        self._exp3_probabilities = [1.0 / arm_count for _ in range(arm_count)]
        self._exp3_last_selected_index = None
        self._exp3_last_probability = None
        self._exp3_last_selected_label = None
        self._exp3_previous_min = None
        self._exp3_last_reward = None
        self._exp3_gamma = gamma
        self._exp3_epsilon = epsilon
        self._exp3_arm_count = arm_count
        self._exp3_arm_names = arm_names
        self._exp3_window_min = window_min
        self._exp3_window_max = window_max
        self._exp3_window_shrink_target = shrink_target
        self._exp3_use_dynamic_window = (
            window_min > 1 or window_max is not None or shrink_target is not None
        )
        self._exp3_reward_histories = (
            [[] for _ in range(arm_count)] if self._exp3_use_dynamic_window else None
        )

    def _exp3_lookup_generator(self, label: str):
        label_lower = label.lower()

        candidate_map = {
            "randomgenerator": self.random_generator,
            "llm_as_generator": self.llm_generator,
        }
        
        generator = candidate_map.get(label_lower)
        if generator is None:
            raise ValueError(f"EXP3 generator lookup failed for label '{label}'.")

        return generator    

    def _exp3_compute_probabilities(self) -> list[float]:
        if self._exp3_weights is None or self._exp3_arm_count <= 0:
            raise RuntimeError("EXP3 weights not initialised.")

        weight_sum = sum(self._exp3_weights)
        if weight_sum <= 0.0:
            self._exp3_weights = [1.0 for _ in range(self._exp3_arm_count)]
            weight_sum = float(self._exp3_arm_count)

        base_probs = [w / weight_sum for w in self._exp3_weights]

        probabilities: list[float] = []
        for base in base_probs:
            prob = (1.0 - self._exp3_gamma) * base + (self._exp3_gamma / self._exp3_arm_count)
            probabilities.append(prob)

        total = sum(probabilities)
        if total <= 0.0:
            probabilities = [1.0 / self._exp3_arm_count for _ in range(self._exp3_arm_count)]
        else:
            probabilities = [p / total for p in probabilities]

        self._exp3_probabilities = probabilities
        return probabilities

    def _exp3_update_weights(self, reward: float):
        if (
            self._exp3_weights is None
            or self._exp3_last_selected_index is None
            or self._exp3_last_probability is None
        ):
            return

        probability = max(self._exp3_last_probability, 1e-12)
        estimated_reward = reward / probability
        weight_factor = math.exp((self._exp3_gamma * estimated_reward) / self._exp3_arm_count)
        self._exp3_weights[self._exp3_last_selected_index] *= weight_factor
        self._exp3_last_reward = reward

        max_weight = max(self._exp3_weights)
        if max_weight > 1e9:
            self._exp3_weights = [w / max_weight for w in self._exp3_weights]

        logging.debug(
            f"EXP3 update | arm={self._exp3_last_selected_label} | reward={reward:.3f} | "
            f"p={probability:.3f} | weights={[round(w, 6) for w in self._exp3_weights]}"
        )

    def _exp3_compute_reward(self, step_result: dict) -> float | None:
        if self._exp3_last_selected_index is None:
            return None

        robustness_value = step_result.get("robustness")
        if robustness_value is None:
            return None

        robustness = float(robustness_value)

        if robustness <= self.robustness_threshold:
            return 1.0

        previous_min = self._exp3_previous_min
        if previous_min is None:
            previous_min = robustness

        improvement = previous_min - robustness
        if improvement <= 0.0:
            return 0.0

        scale = max(abs(previous_min), abs(robustness), abs(improvement), 1e-9)
        reward = improvement / scale

        return self._exp3_adjust_reward(self._exp3_last_selected_index, reward)

    def _exp3_dynamic_window_size(self, arm_index: int) -> int:
        if not self._exp3_use_dynamic_window or self._exp3_reward_histories is None:
            return 1

        history = self._exp3_reward_histories[arm_index]
        history_len = len(history)
        if history_len == 0:
            return 1

        window_max = self._exp3_window_max if self._exp3_window_max is not None else history_len
        window_max = max(1, min(window_max, history_len))
        window_min = max(1, min(self._exp3_window_min, window_max))

        if self._exp3_window_shrink_target is None:
            return window_max

        distance = max(float(self.min_robustness) - float(self.robustness_threshold), 0.0)
        if distance >= self._exp3_window_shrink_target:
            return window_max

        return window_min

    def _exp3_adjust_reward(self, arm_index: int, reward: float) -> float:
        clamped = max(0.0, min(1.0, reward))

        if not self._exp3_use_dynamic_window or self._exp3_reward_histories is None:
            return clamped

        history = self._exp3_reward_histories[arm_index]
        history.append(clamped)
        window_size = self._exp3_dynamic_window_size(arm_index)

        if window_size <= 0:
            return clamped

        return sum(history[-window_size:]) / window_size

    def step(self):
        """
        overwrite the step function for LLM-specific explore-exploit strategy.
        """

        self._exp3_previous_min = self.min_robustness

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
            generation_performance["reason"] = "Exploration using random generator."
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

    def _exp3_select_generator(self):
        if self._exp3_weights is None or self._exp3_arm_names is None:
            raise RuntimeError("EXP3 state not initialised before selection.")

        probabilities = self._exp3_compute_probabilities()

        rng = self.rng.get_rng("python")
        if rng is None:
            raise RuntimeError("RNG not set up for EXP3 selection.")

        if self._exp3_epsilon > 0.0 and rng.random() < self._exp3_epsilon:
            selected_index = rng.randrange(self._exp3_arm_count)
        else:
            draw = rng.random()
            cumulative = 0.0
            selected_index = self._exp3_arm_count - 1
            for idx, prob in enumerate(probabilities):
                cumulative += prob
                if draw <= cumulative:
                    selected_index = idx
                    break

        selected_label = self._exp3_arm_names[selected_index]
        selected_probability = probabilities[selected_index]

        generator = self._exp3_lookup_generator(selected_label)
        if generator is None:
            raise RuntimeError(f"EXP3 selected generator '{selected_label}' is not available.")

        self._exp3_last_selected_index = selected_index
        self._exp3_last_probability = selected_probability
        self._exp3_last_selected_label = selected_label

        logging.debug(
            f"EXP3 select | arm={selected_label} | p={selected_probability:.3f} | weights="
            f"{[round(w, 6) for w in self._exp3_weights] if self._exp3_weights else None}"
        )

        return generator

    def select_generator(self):
        return self._exp3_select_generator()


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
        # self.exploration_probability = self.min_robustness * self.decay_rate ** self.step_count

        if step_result is not None:
            reward = self._exp3_compute_reward(step_result)
            if reward is not None:
                self._exp3_update_weights(reward)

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

        self._exp3_previous_min = self.min_robustness

        return super().finalize_step(data, step_result)

LLMAlgorithm = LLM_TestSuiteGenerator

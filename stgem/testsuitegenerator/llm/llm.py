import math

import numpy as np
import pandas as pd
import os

from stgem import logging
from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.rng import RandomNumberGenerator
from stgem.sut import SystemUnderTest
from stgem.testgenerator.llm.llmgenerator import LLM_as_Generator
from stgem.testgenerator.llm.llmpolicyupdater import LLM_as_Policy_Updater
from stgem.testgenerator.random import RandomGenerator, Uniform, LHS  # noqa: F401
from stgem.testsuitegenerator import ExploreExploitOneGoal, TestSuiteGenerator
from stgem.testsuitegenerator.parameters import get_LLM_parameters as get_parameters

from .exp3 import EXP3Controller, distance_based_exploration_prob, get_selector_rng
from .resampler import feature_dicts_equal, resample_output_signals
from .stl2formula import goal_equation_string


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
        self.robustness_threshold: float = robustness_threshold

        self.random_generator: RandomGenerator | None = None
        self.llm_generator: LLM_as_Policy_Updater | LLM_as_Generator | None = None

        self.internal_results = pd.DataFrame()
        self.min_robustness: float = 1.0
        self.step_count: int = 0

        self.llm_generation_configuration_mode: str | None = None
        self.training_patience: int | None = None
        self._not_improved_count: int = 0
        self._should_train_next: bool = False
        self._has_trained: bool = False

        self.exploration_probability: float = 1.0
        self.output_resample_frequency: float | None = None
        self.stl_equation: str | None = None

        self.exp3 = EXP3Controller()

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
            raise RuntimeError(
                "Search space not set up when initializing the LLM_TestSuiteGenerator."
            )

        if self.random_search == "uniform":
            random_model = Uniform()
        else:
            raise ValueError(f"Unknown random search type '{self.random_search}'.")

        self.random_generator = RandomGenerator(random_model)
        self.random_generator.setup(search_space=self.search_space)
        self.stl_equation = goal_equation_string(self.goal)
        self.output_resample_frequency = self.parameters.get("output_resample_frequency", None)

        if self.generator_type not in ["LLM_as_Generator", "LLM_as_Policy_Updater"]:
            raise ValueError(
                f"Unknown generator_type '{self.generator_type}'. Must be 'LLM_as_Generator' or 'LLM_as_Policy_Updater'."
            )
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

        generation_config = self.generator_parameters["llm_generation_configuration"]
        if generation_config["mode"] == "strict":
            self.llm_generation_configuration_mode = "strict"
            self.training_patience = generation_config["strict"]["training_patience"]
        elif generation_config["mode"] == "relaxed":
            self.llm_generation_configuration_mode = "relaxed"
            self.training_patience = None

        self.llm_generator.setup(
            sut=self.sut,
            search_space=self.search_space,
            limit=self.limit,
            goal=self.goal,
            robustness_threshold=self.robustness_threshold,
            training_patience=self.training_patience,
            stl_equation=self.stl_equation,
            output_resample_frequency=self.output_resample_frequency,
        )

        self.exp3.initialize(self)

        logging.info(
            f"LLM run initialized: run_id={self.llm_generator.client.parameters.get('run_id')}\n"
        )

    def step(self):
        """Overwrite the step function for LLM-specific explore-exploit strategy."""

        generator, choosing_reason = self.select_generator()

        training_performance = self.train_generator(
            generator, internal_history=self.internal_results
        )
        if "training_time" in training_performance:
            self.limit.add("training_time", training_performance["training_time"])

        if "strategies" in training_performance:
            internal_results_entry = {
                "type": "training",
                "generator": generator.__class__.__name__,
                "strategies": training_performance["strategies"],
            }
            self.internal_results = pd.concat(
                [self.internal_results, pd.DataFrame([internal_results_entry])],
                ignore_index=True,
            )

        resources_remaining = self.limit.remaining()

        if not isinstance(generator, LLM_as_Generator):
            input_fv, robustness_estimate, generation_performance = generator.generate_next(
                remaining=resources_remaining
            )
            generation_performance["reason"] = "Exploration using random generator."
        else:
            (
                input_fv,
                robustness_estimate,
                generation_performance,
            ) = generator.generate_next(
                remaining=resources_remaining, internal_history=self.internal_results
            )
            assert "reason" in generation_performance, (
                "LLM_as_Generator must provide a reason for generation."
            )
        if "generation_time" in generation_performance:
            self.limit.add("generation_time", generation_performance["generation_time"])

        output_fv, output_features = self.sut.execute_test_fv(input_fv)
        self.limit.add("executed_tests")
        if "execution_time" in output_features:
            self.limit.add("execution_time", output_features["execution_time"])

        robustness = self.goal(input_fv | output_fv)
        if robustness <= self.robustness_threshold:
            self.limit.add("critical_test_count")
        self.min_robustness = min(robustness, self.min_robustness)

        self.search_space.record(input_fv, robustness)
        output_dict = output_fv.to_dict()

        resample_frequency = getattr(self, "output_resample_frequency", None)
        try:
            if resample_frequency is not None:
                resample_frequency = float(resample_frequency)
        except (TypeError, ValueError):
            resample_frequency = None

        if (
            (not resample_frequency or resample_frequency <= 0)
            and hasattr(self.goal, "default_sampling_period")
        ):
            sampling_period = getattr(self.goal, "default_sampling_period")
            if sampling_period:
                try:
                    sampling_period = float(sampling_period)
                except (TypeError, ValueError):
                    sampling_period = None
            if sampling_period and sampling_period > 0:
                resample_frequency = 1.0 / sampling_period

        resampled_outputs = resample_output_signals(output_dict, resample_frequency)

        if resample_frequency is not None and math.isclose(
            resample_frequency, 100.0, rel_tol=0.0, abs_tol=1e-9
        ):
            assert feature_dicts_equal(
                resampled_outputs, output_dict
            ), "Resampled outputs differ from raw SUT outputs despite 100 Hz resample frequency."

        dirty_inputs = input_fv.to_dict()
        clean_inputs = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in dirty_inputs.items()
        }

        dirty_outputs = resampled_outputs
        clean_outputs = {
            k: (
                v[1].tolist()
                if getattr(v, "ndim", 0) == 2
                else (v.tolist() if hasattr(v, "tolist") else list(v))
            )
            for k, v in dirty_outputs.items()
        }

        internal_results_entry = {
            "type": "generation",
            "generator": generator.__class__.__name__,
            "choosing_reason": choosing_reason,
            "inputs": clean_inputs,
            "robustness": robustness,
            "estimated_robustness": robustness_estimate,
            "reason": generation_performance["reason"],
        }
        if self.parameters.get("output_data", False):
            internal_results_entry["resampled_outputs"] = clean_outputs
            internal_results_entry["sampling_frequency_for_output_in_hz"] = resample_frequency
        self.internal_results = pd.concat(
            [self.internal_results, pd.DataFrame([internal_results_entry])],
            ignore_index=True,
        )
        # Incase for rebooting if needed
        temp_internal_record = os.path.join(os.path.dirname(self.llm_generator.client.parameters.get('log_jsonl_path')), "temp_internal.csv")
        pd.DataFrame([internal_results_entry]).to_csv(
            temp_internal_record,
            mode='a',
            header=not os.path.exists(temp_internal_record),
            index=False
)
        result = {
            "generator": generator.__class__.__name__,
            "robustness": robustness,
            "estimated_robustness": robustness_estimate,
        }
        result = result | dirty_inputs | output_fv.to_dict()
        return result

    def select_generator(self):
        if self.generator_selection_strategy == "MINROBUSTNESS":
            rng = get_selector_rng(self.rng)
            if rng.random() < self.exploration_probability:
                return self.random_generator, "exploration_random"
            return self.llm_generator, "exploitation_llm"
        if self.generator_selection_strategy == "EXP3":
            return self.exp3.select_generator(self, self.random_generator, self.llm_generator)
        raise ValueError(
            f"Unknown generator selection strategy '{self.generator_selection_strategy}'."
        )

    def train_generator(
        self, generator, internal_history: pd.DataFrame | None = None
    ):
        if generator is None:
            raise ValueError(
                "Generator is None in LLM_TestSuiteGenerator.train_generator(), there must be a generator set all the time."
            )

        if not isinstance(generator, LLM_as_Generator):
            logging.debug("LLM TSG train_generator: skipped training (random phase)")
            return {}
        if self.llm_generation_configuration_mode == "relaxed":
            logging.debug("LLM TSG train_generator: skipped training (relaxed mode)")
            return {}
        if self.llm_generation_configuration_mode == "strict":
            if not self._has_trained:
                reason = "initial LLM training to ask for strategies"
                perf = generator.train_on_search_space(
                    remaining=self.limit.remaining(), internal_history=internal_history
                )
                logging.info(
                    f"{self.llm_generation_configuration_mode} is choosen, LLM strategies are requested to be updated due to ({reason})."
                )
                self._has_trained = True
                return perf
            if self._should_train_next:
                try:
                    reason = f"{self.training_patience} consecutive non-improving LLM steps"
                    perf = generator.train_on_search_space(
                        remaining=self.limit.remaining(), internal_history=internal_history
                    )
                    logging.info(
                        f"{self.llm_generation_configuration_mode} is choosen, LLM strategies are requested to be updated due to ({reason})."
                    )
                    self._not_improved_count = 0
                    self._should_train_next = False
                except Exception as exc:  # pylint: disable=broad-except
                    raise RuntimeError(f"Error during LLM training: {str(exc)}") from exc
                return perf
            logging.debug("LLM TSG train_generator: skipped training (patience not met)")
            return {}
        raise ValueError("LLM generation configuration mode not set correctly.")

    def finalize_step(self, data, step_result):
        self.step_count += 1
        self.exploration_probability = distance_based_exploration_prob(
            min_robustness=self.min_robustness,
            robustness_threshold=self.robustness_threshold,
            eps_floor=float(getattr(self, "selector_epsilon_floor", 0.02)),
            eps_max=float(getattr(self, "selector_epsilon_max", 0.20)),
            distance_ref=float(getattr(self, "selector_distance_ref", 0.20)),
            beta=float(getattr(self, "selector_distance_beta", 1.5)),
        )

        if step_result is not None:
            reward = self.exp3.compute_reward(self, step_result)
            if reward is not None:
                self.exp3.update_weights(reward, self)

        if step_result and step_result.get("generator") == "LLM_as_Generator":
            if self.llm_generation_configuration_mode == "strict":
                if self.min_robustness <= float(step_result["robustness"]):
                    self._not_improved_count += 1
                    if (
                        self.training_patience is not None
                        and self._not_improved_count >= self.training_patience
                    ):
                        self._should_train_next = True
                else:
                    self._not_improved_count = 0
                    self._should_train_next = False

        return super().finalize_step(data, step_result)


LLMAlgorithm = LLM_TestSuiteGenerator

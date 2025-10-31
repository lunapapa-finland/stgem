import ast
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
        if self.parameters.get("check_point_id") is not None:
            try:
                temp_internal_record_path = os.path.join(os.path.dirname(os.path.dirname(self.llm_generator.client.parameters.get('log_jsonl_path'))), self.parameters.get("check_point_id"),"temp_internal.csv")
                self.internal_results = pd.read_csv(temp_internal_record_path)
                self.step_count = len(self.internal_results)
                self.internal_results.to_csv(
                    os.path.join(os.path.dirname(self.llm_generator.client.parameters.get('log_jsonl_path')), "temp_internal.csv"),
                    index=False
                )   
                self._restore_exp3_state_from_internal()
            except Exception as e:
                logging.error(f"Error initializing temp internal record: {e}")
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
            "step": self.step_count+1,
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
            self._record_stagnation_metadata()
            # Incase for rebooting if needed
            temp_internal_record = os.path.join(os.path.dirname(self.llm_generator.client.parameters.get('log_jsonl_path')), "temp_internal.csv")
            try:
                pd.DataFrame([self.internal_results.iloc[-1] if not self.internal_results.empty else None]).to_csv(
                    temp_internal_record,
                    mode='a',
                    header=not os.path.exists(temp_internal_record),
                    index=False
                )
            except:
                pass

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

    def _record_stagnation_metadata(self) -> None:
        if self.internal_results.empty:
            return
        idx = len(self.internal_results) - 1
        if idx < 0:
            return
        try:
            row_type = self.internal_results.at[idx, "type"]
        except KeyError:
            return
        if row_type != "generation":
            return

        state = self.exp3.stagnation_state()
        streak = state.get("steps")
        patience = state.get("patience")
        active = state.get("active")
        tolerance = state.get("tolerance")

        if streak is not None:
            try:
                self.internal_results.at[idx, "no_improve_streak"] = int(streak)
            except (TypeError, ValueError):
                self.internal_results.at[idx, "no_improve_streak"] = streak
        if patience is not None:
            try:
                self.internal_results.at[idx, "stagnation_patience"] = int(patience)
            except (TypeError, ValueError):
                self.internal_results.at[idx, "stagnation_patience"] = patience
        if tolerance is not None:
            self.internal_results.at[idx, "stagnation_tolerance"] = float(tolerance)
        if active is not None:
            self.internal_results.at[idx, "stagnation_active"] = bool(active)

    def _restore_exp3_state_from_internal(self) -> None:
        if self.internal_results.empty:
            return

        try:
            generation_rows = self.internal_results[self.internal_results["type"] == "generation"]
        except KeyError:
            return

        if generation_rows.empty:
            return

        try:
            robustness_series = pd.to_numeric(generation_rows["robustness"], errors="coerce")
        except KeyError:
            robustness_series = pd.Series(dtype=float)

        valid_robustness = robustness_series.dropna()
        if not valid_robustness.empty:
            self.min_robustness = float(valid_robustness.min())

        tau = float(self.robustness_threshold)
        distances: list[float] = []
        llm_distances: list[float] = []
        for idx, row in generation_rows.iterrows():
            try:
                robustness_value = float(row.get("robustness"))
            except (TypeError, ValueError):
                continue
            distance = max(robustness_value - tau, 0.0)
            if not math.isfinite(distance):
                continue
            distances.append(distance)
            if row.get("generator") == "LLM_as_Generator":
                llm_distances.append(distance)

        if distances:
            history_limit = getattr(self.exp3, "distance_history_limit", len(distances))
            self.exp3.distance_history = distances[-history_limit:]
            self.exp3.global_best_distance = min(distances)
        else:
            self.exp3.distance_history = []
            self.exp3.global_best_distance = math.inf

        self.exp3.step_count = len(generation_rows)
        if llm_distances:
            self.exp3.stagnation_llm_best_distance = min(llm_distances)
        else:
            self.exp3.stagnation_llm_best_distance = math.inf

        last_row = generation_rows.iloc[-1]
        streak_value = last_row.get("no_improve_streak")
        if pd.notna(streak_value):
            try:
                self.exp3.stagnation_steps = max(0, int(streak_value))
            except (TypeError, ValueError):
                pass

        tolerance_value = last_row.get("stagnation_tolerance")
        if pd.notna(tolerance_value):
            try:
                self.exp3.stagnation_last_tolerance = float(tolerance_value)
            except (TypeError, ValueError):
                self.exp3.stagnation_last_tolerance = None
        else:
            self.exp3.stagnation_last_tolerance = None

        active_value = last_row.get("stagnation_active")
        if pd.notna(active_value):
            active_flag = bool(active_value)
            self.exp3.stagnation_active_flag = active_flag
            self.exp3.stagnation_force_random = (
                active_flag and self.exp3.stagnation_force_random_enabled
            )
        else:
            self.exp3.stagnation_active_flag = False
            self.exp3.stagnation_force_random = False

        self.exp3_no_improve_streak = self.exp3.stagnation_steps
        self.exp3_stagnation_active = self.exp3.stagnation_active_flag
        self.exp3_stagnation_tolerance = self.exp3.stagnation_last_tolerance

        self._replay_rng_streams(generation_rows)

    def _replay_rng_streams(self, generation_rows: pd.DataFrame) -> None:
        if generation_rows.empty:
            return

        selector_rng = None
        if self.rng is not None:
            try:
                selector_rng = self.rng.get_rng("selector")
            except Exception:  # pylint: disable=broad-except
                selector_rng = None

        default_remaining = self.limit.remaining() if self.limit is not None else 1.0

        for _, row in generation_rows.iterrows():
            reason = row.get("choosing_reason")
            if selector_rng is not None:
                if reason == "force_random_stagnation":
                    pass
                elif reason == "epsilon_explore_random":
                    selector_rng.random()
                elif reason == "probability_draw":
                    eps_value = float(getattr(self.exp3, "epsilon", 0.0))
                    eps_min_close = float(getattr(self, "exp3_epsilon_min_close", 0.0))
                    if eps_value > 0.0 or eps_min_close > 0.0:
                        selector_rng.random()
                    selector_rng.random()
                elif reason is not None:
                    selector_rng.random()

            generator_name = row.get("generator")
            if generator_name in {"Random", "RandomGenerator"} and self.random_generator is not None:
                try:
                    generated_ifv, _, _ = self.random_generator.generate_next(remaining=default_remaining)
                except Exception as exc:  # pylint: disable=broad-except
                    logging.warning(
                        "Random generator replay failed during checkpoint restore: %s", exc
                    )
                    break

                recorded_inputs = row.get("inputs")
                if recorded_inputs:
                    self._verify_random_replay(recorded_inputs, generated_ifv)

    @staticmethod
    def _verify_random_replay(recorded_inputs: dict, generated_ifv) -> None:
        if isinstance(recorded_inputs, str):
            try:
                recorded_inputs = ast.literal_eval(recorded_inputs)
            except (ValueError, SyntaxError):
                return
        try:
            generated_inputs = generated_ifv.to_dict()
        except AttributeError:
            return

        try:
            for key, recorded_value in recorded_inputs.items():
                if key not in generated_inputs:
                    continue
                generated_value = generated_inputs[key]
                recorded_array = np.asarray(recorded_value, dtype=float)
                generated_array = np.asarray(generated_value, dtype=float)
                if recorded_array.shape != generated_array.shape:
                    logging.warning(
                        "Replay mismatch for input '%s': shape %s vs %s",
                        key,
                        recorded_array.shape,
                        generated_array.shape,
                    )
                    return
                if not np.allclose(recorded_array, generated_array, atol=1e-8, rtol=1e-6):
                    logging.warning(
                        "Replay mismatch for input '%s': expected %s, got %s",
                        key,
                        recorded_array,
                        generated_array,
                    )
                    return
        except Exception:  # pylint: disable=broad-except
            logging.debug("Unable to verify random replay consistency.")


LLMAlgorithm = LLM_TestSuiteGenerator

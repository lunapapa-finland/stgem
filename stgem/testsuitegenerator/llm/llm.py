import math
import random

import numpy as np
import pandas as pd

import stgem.monitor.pystl.robustness as pystl
from stgem import logging
from stgem.features import FeatureVector, Signal, SignalRepresentation
from stgem.limit import Limit
from stgem.monitor import Monitor
from stgem.rng import RandomNumberGenerator
from stgem.sut import SystemUnderTest
from stgem.testgenerator.llm.llmgenerator import LLM_as_Generator
from stgem.testgenerator.llm.llmpolicyupdater import LLM_as_Policy_Updater
from stgem.testgenerator.random import RandomGenerator, Uniform, LHS
from stgem.testsuitegenerator import ExploreExploitOneGoal, TestSuiteGenerator
from stgem.testsuitegenerator.parameters import get_LLM_parameters as get_parameters


def _format_scalar(value: float) -> str:
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, float):
        if math.isfinite(value) and math.isclose(value, round(value), rel_tol=0.0, abs_tol=1e-9):
            return str(int(round(value)))
        return f"{value:g}"
    return str(value)


def _ensure_parentheses(expr: str) -> str:
    expr = expr.strip()
    if expr.startswith("(") and expr.endswith(")"):
        return expr
    return f"({expr})"


def _next_var(counter: dict[str, int], prefix: str) -> str:
    idx = counter.get(prefix, 0)
    counter[prefix] = idx + 1
    return f"{prefix}{idx if idx else ''}"


def _stl_formula_to_equation_str(formula, time_expr: str = "t", counter: dict[str, int] | None = None) -> str:
    if counter is None:
        counter = {}

    if isinstance(formula, pystl.Signal):
        return f"{formula.name}[{time_expr}]"

    if isinstance(formula, pystl.Constant):
        return _format_scalar(formula.val)

    if isinstance(formula, pystl.Sum):
        left = _stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        right = _stl_formula_to_equation_str(formula.formulas[1], time_expr, counter)
        return f"({left} + {right})"

    if isinstance(formula, pystl.Subtract):
        left = _stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        right = _stl_formula_to_equation_str(formula.formulas[1], time_expr, counter)
        return f"({left} - {right})"

    if isinstance(formula, pystl.Multiply):
        left = _stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        right = _stl_formula_to_equation_str(formula.formulas[1], time_expr, counter)
        return f"({left} * {right})"

    if isinstance(formula, pystl.Divide):
        left = _stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        right = _stl_formula_to_equation_str(formula.formulas[1], time_expr, counter)
        return f"({left} / {right})"

    if isinstance(formula, pystl.LessThan):
        left = _stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        right = _stl_formula_to_equation_str(formula.formulas[1], time_expr, counter)
        return f"({right} - {left})"

    if isinstance(formula, pystl.GreaterThan):
        left = _stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        right = _stl_formula_to_equation_str(formula.formulas[1], time_expr, counter)
        return f"({left} - {right})"

    if isinstance(formula, pystl.Abs):
        inner = _stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        return f"abs({inner})"

    if isinstance(formula, pystl.Not):
        inner = _stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        return f"-({inner})"

    if isinstance(formula, pystl.And):
        parts = [_stl_formula_to_equation_str(f, time_expr, counter) for f in formula.formulas]
        return "min(" + ", ".join(parts) + ")"

    if isinstance(formula, pystl.Or):
        parts = [_stl_formula_to_equation_str(f, time_expr, counter) for f in formula.formulas]
        return "max(" + ", ".join(parts) + ")"

    if isinstance(formula, pystl.Implication):
        left = _stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        right = _stl_formula_to_equation_str(formula.formulas[1], time_expr, counter)
        return f"max(-({left}), {right})"

    if isinstance(formula, pystl.Global):
        tau = _next_var(counter, "tau")
        lower = _format_scalar(formula.lower_time_bound)
        upper = _format_scalar(formula.upper_time_bound)
        inner = _ensure_parentheses(
            _stl_formula_to_equation_str(formula.formulas[0], f"{time_expr}+{tau}", counter)
        )
        return f"min_{{{tau} in [{lower},{upper}]}} {inner}"

    if isinstance(formula, pystl.Finally):
        tau = _next_var(counter, "tau")
        lower = _format_scalar(formula.lower_time_bound)
        upper = _format_scalar(formula.upper_time_bound)
        inner = _ensure_parentheses(
            _stl_formula_to_equation_str(formula.formulas[0], f"{time_expr}+{tau}", counter)
        )
        return f"max_{{{tau} in [{lower},{upper}]}} {inner}"

    if isinstance(formula, pystl.Next):
        inner = _stl_formula_to_equation_str(formula.formulas[0], f"{time_expr}+1", counter)
        return inner

    if isinstance(formula, pystl.Until):
        tau = _next_var(counter, "tau")
        theta = _next_var(counter, "theta")
        lower = _format_scalar(formula.lower_time_bound)
        upper = _format_scalar(formula.upper_time_bound)
        right_expr = _stl_formula_to_equation_str(formula.formulas[1], f"{time_expr}+{tau}", counter)
        left_expr = _ensure_parentheses(
            _stl_formula_to_equation_str(formula.formulas[0], f"{time_expr}+{theta}", counter)
        )
        inner_min = f"min_{{{theta} in [0,{tau}]}} {left_expr}"
        right_expr_wrapped = _ensure_parentheses(right_expr)
        inner_min_wrapped = _ensure_parentheses(inner_min)
        return f"max_{{{tau} in [{lower},{upper}]}} min({right_expr_wrapped}, {inner_min_wrapped})"

    if isinstance(formula, pystl.Equals):
        left = _stl_formula_to_equation_str(formula.formulas[0], time_expr, counter)
        right = _stl_formula_to_equation_str(formula.formulas[1], time_expr, counter)
        return f"equals({left}, {right})"

    return f"<{formula.__class__.__name__}>"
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
        self._exp3_last_selected_index: int | None = None
        self._exp3_last_probability: float | None = None
        self._exp3_last_selected_label: str | None = None
        self._exp3_arm_names: list[str] | None = None
        self._exp3_gamma: float = 0.0
        self._exp3_epsilon: float = 0.0
        self._exp3_arm_count: int = 0
        self._exp3_use_dynamic_window: bool = False
        self._exp3_reward_histories: list[list[float]] | None = None
        self._exp3_window_min: int = 1
        self._exp3_window_max: int | None = None
        self._exp3_window_shrink_target: float | None = None
        self._exp3_eta: float = 0.0
        self.output_resample_frequency: float | None = None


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
        self.stl_equation = self._goal_equation_string()
        self.output_resample_frequency = self.parameters.get("output_resample_frequency", None)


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
            stl_equation=self.stl_equation,
            output_resample_frequency=self.output_resample_frequency,
        )

        self._initialize_exp3()

        # Informative log: show per-run UUID and resolved log paths (interactions/strategy/policy)
        logging.info(f"LLM run initialized: run_id={self.llm_generator.client.parameters.get('run_id')}\n")

    def _resample_output_signals(self, feature_dict: dict, frequency: float | None):
        """Resample signal entries using STL-style zero-order hold on a uniform grid."""

        if frequency is None:
            sampling_period = None
        else:
            try:
                frequency = float(frequency)
            except (TypeError, ValueError):
                return feature_dict
            if frequency <= 0:
                return feature_dict
            sampling_period = 1.0 / frequency

        signal_entries: dict[str, tuple[tuple[str, ...], np.ndarray, np.ndarray]] = {}

        def _collect(value, path: tuple[str, ...]):
            if isinstance(value, dict):
                return {k: _collect(v, path + (k,)) for k, v in value.items()}

            array = np.asarray(value)
            if isinstance(array, np.ndarray) and array.ndim == 2 and array.shape[0] == 2:
                name = ".".join(path)
                times = np.asarray(array[0], dtype=float)
                values = np.asarray(array[1], dtype=float)
                sort_idx = np.argsort(times, kind="mergesort")
                times = times[sort_idx]
                values = values[sort_idx]
                signal_entries[name] = (path, times, values)
            return value

        _collect(feature_dict, tuple())

        if not signal_entries:
            return feature_dict

        def _default_sampling_period() -> float:
            m = float("inf")
            for _, (_, times, _) in signal_entries.items():
                if times.size > 1:
                    diffs = np.diff(times)
                    if diffs.size:
                        m = min(m, float(np.mean(diffs)))
                else:
                    m = min(m, 1.0)
            if not math.isfinite(m) or m <= 0:
                return 1.0
            return 10 ** (round(math.log10(m), 0))

        period = sampling_period if sampling_period is not None else _default_sampling_period()
        if period is None or not math.isfinite(period) or period <= 0:
            return feature_dict

        try:
            max_time = max(times[-1] for _, (_, times, _) in signal_entries.items())
            if max_time < 0:
                max_time = 0.0
            steps = int(max_time / period)
            uniform_times = np.array([i * period for i in range(steps + 1)], dtype=float)
            if uniform_times.size == 0:
                uniform_times = np.array([0.0], dtype=float)

            eps = 1e-5
            resampled_signals: dict[str, np.ndarray] = {}

            for name, (_, times, values) in signal_entries.items():
                if times.size == 0:
                    continue
                if times[0] > eps:
                    # align with STL expectations by prepending t=0.
                    times = np.insert(times, 0, 0.0)
                    values = np.insert(values, 0, values[0])

                pos = 0
                samples = np.empty_like(uniform_times)
                for idx, t in enumerate(uniform_times):
                    while pos < times.size and times[pos] <= t + eps:
                        pos += 1
                    src_idx = max(min(pos - 1, times.size - 1), 0)
                    samples[idx] = values[src_idx]

                resampled_signals[name] = np.vstack((uniform_times, samples))

        except Exception:  # pylint: disable=broad-except
            return feature_dict

        def _rebuild(value, path: tuple[str, ...]):
            if isinstance(value, dict):
                return {k: _rebuild(v, path + (k,)) for k, v in value.items()}

            name = ".".join(path)
            if name in resampled_signals:
                return resampled_signals[name]
            return value

        return _rebuild(feature_dict, tuple())

    def _feature_dicts_equal(self, first: dict, second: dict) -> bool:
        """Return True when both nested feature dictionaries match exactly."""

        if first.keys() != second.keys():
            return False

        for key in first:
            left = first[key]
            right = second[key]

            if isinstance(left, dict) and isinstance(right, dict):
                if not self._feature_dicts_equal(left, right):
                    return False
                continue

            left_arr = np.asarray(left)
            right_arr = np.asarray(right)

            if left_arr.shape == right_arr.shape and left_arr.ndim >= 1:
                if not np.array_equal(left_arr, right_arr):
                    return False
                continue

            if isinstance(left, (float, int)) and isinstance(right, (float, int)):
                if not math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12):
                    return False
                continue

            if left != right:
                return False

        return True

    def _goal_equation_string(self) -> str | None:
        formula = getattr(self.goal, "formula", None)
        if formula is None:
            return None
        try:
            return _stl_formula_to_equation_str(formula)
        except Exception:  # pylint: disable=broad-except
            return None

    def _distance_based_exploration_prob(self) -> float:
        """
        Exploration probability ε(distance): increases when far from threshold,
        shrinks to a hard floor near the threshold.
        """
        # Defaults; you can move these into parameters.py if you like
        eps_floor = float(getattr(self, "selector_epsilon_floor", 0.02))   # hard min x%
        eps_max   = float(getattr(self, "selector_epsilon_max",   0.20))   # max explore when far
        d_ref     = float(getattr(self, "selector_distance_ref",  0.20))   # like your shrink target
        beta      = float(getattr(self, "selector_distance_beta", 1.5))    # curvature (1=linear, >1 steeper)

        tau = float(self.robustness_threshold)
        # distance from threshold (0 when we’re at/under τ)
        d = max(float(self.min_robustness) - tau, 0.0)
        D = max(d_ref, 1e-9)  # normalize around your "close to threshold" notion

        # ε(distance): eps_floor when d≈0, smoothly grows to eps_max as d≥d_ref
        x = min(1.0, (d / D) ** beta)
        eps = eps_floor + (eps_max - eps_floor) * x

        # keep in [0,1]
        return max(0.0, min(1.0, eps))

    def _get_selector_rng(self):
        # Prefer a deterministic, seeded RNG from the framework.
        # Fall back to Python's random if not available.
        rng = None
        try:
            rng = self.rng.get_rng("selector")  # distinct substream from "python"
        except Exception:
            pass
        return rng or random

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
            raise ValueError("Mismatch between number of exp3_arms and exp3_weight entries.")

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

        eta_param = getattr(self, "exp3_eta", None)
        if eta_param is not None:
            try:
                eta = float(eta_param)
            except (TypeError, ValueError):
                raise ValueError("EXP3 eta override must be a real number.")
            # prevent negative/NaN
            if not math.isfinite(eta) or eta <= 0.0:
                raise ValueError("EXP3 eta must be positive.")
        else:
            eta = 0.2  # sensible default for faster adaptation near threshold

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
        self._exp3_last_selected_index = None
        self._exp3_last_probability = None
        self._exp3_last_selected_label = None
        self._exp3_gamma = gamma
        self._exp3_eta = eta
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
        """
        Compute EXP3 probabilities from weights with optional prior blend near τ.
        """
        if not self._exp3_weights or sum(self._exp3_weights) <= 0:
            self._exp3_weights = [1.0 for _ in range(self._exp3_arm_count)]

        W_sum = float(sum(self._exp3_weights))
        base = [w / W_sum for w in self._exp3_weights]  # normalized weights

        # Optional prior toward LLM when near the threshold
        if getattr(self, "exp3_prior_enabled", True):
            shrink_target = float(getattr(self, "exp3_window_shrink_target", 0.2))
            distance = max(float(self.min_robustness) - float(self.robustness_threshold), 0.0)
            if distance < shrink_target:
                # Build a mild prior [Random, LLM, ...] (default two arms)
                prior_llm_bias = float(getattr(self, "exp3_prior_llm_bias", 0.7))  # LLM mass
                prior = [0.0 for _ in base]
                try:
                    idx_random = self._exp3_arm_names.index("RandomGenerator")
                    idx_llm = self._exp3_arm_names.index("LLM_as_Generator")
                except ValueError:
                    idx_random, idx_llm = 0, len(base) - 1
                if len(base) == 2:
                    prior[idx_random] = 1.0 - prior_llm_bias
                    prior[idx_llm] = prior_llm_bias
                else:
                    # Multi-arm: spread remaining mass uniformly except LLM gets bias
                    remain = 1.0 - prior_llm_bias
                    for i in range(len(base)):
                        prior[i] = remain / (len(base) - 1)
                    prior[idx_llm] = prior_llm_bias

                alpha = float(getattr(self, "exp3_prior_alpha", 0.2))  # blend strength 0..1
                base = [(1 - alpha) * b + alpha * q for b, q in zip(base, prior)]

        # EXP3 mixing with gamma
        gamma = float(self._exp3_gamma)
        K = float(self._exp3_arm_count)
        p = [(1.0 - gamma) * b + gamma / K for b in base]

        # Renormalize for safety
        s = sum(p)
        if s > 0:
            p = [x / s for x in p]
        else:
            p = [1.0 / self._exp3_arm_count] * self._exp3_arm_count

        return p

    def _exp3_update_weights(self, reward: float):
        if (
            self._exp3_weights is None
            or self._exp3_last_selected_index is None
            or self._exp3_last_probability is None
        ):
            return
        # Importance probability actually used to sample this arm (after epsilon mixing)
        p_eff = max(float(self._exp3_last_probability), 1e-12)

        # OPTIONAL CLIP (set via parameters.py, default 5.0)
        importance_clip = float(getattr(self, "exp3_importance_clip", 5.0))
        est = reward / p_eff
        if importance_clip > 0:
            est = min(est, importance_clip)

        # η controls update strength; K in the denominator (standard for EXP3)
        K = int(self._exp3_arm_count)
        eta = float(self._exp3_eta)                 # e.g., 0.2–0.4 recommended
        factor = math.exp((eta * est) / K)

        self._exp3_weights[self._exp3_last_selected_index] *= factor

        # Optional renorm to avoid huge numbers
        max_w = max(self._exp3_weights)
        if max_w > 1e9:
            self._exp3_weights = [w / max_w for w in self._exp3_weights]

        # (optional) debug
        if getattr(self, "debug_exp3", False):
            logging.debug(
                f"[EXP3] update arm={self._exp3_last_selected_label} "
                f"reward={reward:.4f} p_eff={p_eff:.4f} est={est:.4f} "
                f"eta={eta:.3f} weights={[round(w,6) for w in self._exp3_weights]}"
            )

        # probability = max(self._exp3_last_probability, 1e-12)
        # estimated_reward = reward / probability


        # OLD:
        # weight_factor = math.exp((self._exp3_gamma * estimated_reward) / self._exp3_arm_count)

        # NEW: separate learning rate (eta) controls update strength
        # weight_factor = math.exp((self._exp3_eta * estimated_reward) / self._exp3_arm_count)

        # self._exp3_weights[self._exp3_last_selected_index] *= weight_factor

        # max_weight = max(self._exp3_weights)
        # if max_weight > 1e9:
        #     self._exp3_weights = [w / max_weight for w in self._exp3_weights]

        # # logging.debug(
        # #     f"EXP3 update | arm={self._exp3_last_selected_label} | reward={reward:.3f} | "
        # #     f"p={probability:.3f} | weights={[round(w, 6) for w in self._exp3_weights]}"
        # # )

        # logging.debug(
        #     f"EXP3 update | arm={self._exp3_last_selected_label} | reward={reward:.3f} | "
        #     f"p={probability:.3f} | eta={self._exp3_eta:.3f} | "
        #     f"weights={[round(w, 6) for w in self._exp3_weights]}"
        # )

    


    def _exp3_compute_reward(self, step_result: dict) -> float | None:
        if self._exp3_last_selected_index is None:
            return None

        robustness_value = step_result.get("robustness")
        if robustness_value is None:
            return None

        robustness = float(robustness_value)

        tau = float(self.robustness_threshold)         # e.g., 0.0
        D = max(1e-9, 1.0 - tau)
        d = max(float(robustness) - tau, 0.0)
        base = 1.0 - (d / D)                           # ∈[0,1], larger when closer to threshold
        # ALWAYS smooth (lets the window shrink kick in when min_robustness is near tau)

        return self._exp3_adjust_reward(self._exp3_last_selected_index, base)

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
        return window_min if distance < self._exp3_window_shrink_target else window_max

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


        # Select the generator to be trained and which is to be used to
        # generate a test with.
        generator, choosing_reason = self.select_generator()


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
        output_dict = output_fv.to_dict()

        resample_frequency = getattr(self, "output_resample_frequency", None)
        try:
            if resample_frequency is not None:
                resample_frequency = float(resample_frequency)
        except (TypeError, ValueError):
            resample_frequency = None

        if (not resample_frequency or resample_frequency <= 0) and hasattr(self.goal, "default_sampling_period"):
            sampling_period = getattr(self.goal, "default_sampling_period")
            if sampling_period:
                try:
                    sampling_period = float(sampling_period)
                except (TypeError, ValueError):
                    sampling_period = None
            if sampling_period and sampling_period > 0:
                resample_frequency = 1.0 / sampling_period

        resampled_outputs = self._resample_output_signals(output_dict, resample_frequency)

        if resample_frequency is not None and math.isclose(resample_frequency, 100.0, rel_tol=0.0, abs_tol=1e-9):
            assert self._feature_dicts_equal(resampled_outputs, output_dict), (
                "Resampled outputs differ from raw SUT outputs despite 100 Hz resample frequency."
            )

        
        

        dirty_inputs = input_fv.to_dict()
        clean_inputs = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in dirty_inputs.items()}

        dirty_outputs = resampled_outputs
        clean_outputs = {
            k: (v[1].tolist() if getattr(v, "ndim", 0) == 2 else (v.tolist() if hasattr(v, "tolist") else list(v)))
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
            "sampling_frequency_for_output_in_hz": resample_frequency,
            "resampled_outputs": clean_outputs,
        }
        self.internal_results = pd.concat([self.internal_results, pd.DataFrame([internal_results_entry])], ignore_index=True)

        r = {
            "generator": generator.__class__.__name__,
            "robustness": robustness,
            "estimated_robustness": robustness_estimate
        }
        r = r | dirty_inputs | output_fv.to_dict()
        return r

    def _exp3_select_generator(self):
        if self._exp3_weights is None or self._exp3_arm_names is None:
            raise RuntimeError("EXP3 state not initialised before selection.")

        p_exp3 = self._exp3_compute_probabilities()

        # Reproducible RNG for selection
        rng = self._get_selector_rng()

        eps = self._effective_epsilon()
        if eps > 0.0 and rng.random() < eps:
            # Force Random for exploration
            try:
                selected_index = self._exp3_arm_names.index("RandomGenerator")
            except ValueError:
                selected_index = 0
            choosing_reason = "epsilon_explore_random"
            p_mix = eps + (1.0 - eps) * p_exp3[selected_index]
        else:
            # Categorical draw over p_exp3
            draw = rng.random()
            cumulative = 0.0
            selected_index = self._exp3_arm_count - 1
            for i, prob in enumerate(p_exp3):
                cumulative += prob
                if draw <= cumulative:
                    selected_index = i
                    break
            choosing_reason = "probability_draw"
            p_mix = (1.0 - eps) * p_exp3[selected_index]

        selected_label = self._exp3_arm_names[selected_index]
        selected_probability = max(1e-12, float(p_mix))

        generator = self._exp3_lookup_generator(selected_label)
        if generator is None:
            raise RuntimeError(f"EXP3 selected generator '{selected_label}' is not available.")

        # Record for weight update
        self._exp3_last_selected_index = selected_index
        self._exp3_last_selected_label = selected_label
        self._exp3_last_probability = selected_probability

        return generator, choosing_reason

    
    def _effective_epsilon(self) -> float:
        """
        Return exploration epsilon reduced near τ, without mutating base epsilon.
        """
        base = float(self._exp3_epsilon)  # from parameters.py
        shrink_target = float(getattr(self, "exp3_window_shrink_target", 0.2))
        eps_min_close = float(getattr(self, "exp3_epsilon_min_close", 0.01))  # floor near τ
        distance = max(float(self.min_robustness) - float(self.robustness_threshold), 0.0)
        return min(base, eps_min_close) if distance < shrink_target else base


    def select_generator(self):
        if self.generator_selection_strategy == "MINROBUSTNESS":
            rng = self._get_selector_rng() 
            if rng is None:
                raise RuntimeError("RNG not set up for MINROBUSTNESS selection.")

            if rng.random() < self.exploration_probability:
                return self.random_generator, "exploration_random"
            else:
                return self.llm_generator, "exploitation_llm"
        elif self.generator_selection_strategy == "EXP3":
            return self._exp3_select_generator()
        else:
            raise ValueError(f"Unknown generator selection strategy '{self.generator_selection_strategy}'.")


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
        self.exploration_probability = self._distance_based_exploration_prob()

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


        return super().finalize_step(data, step_result)

LLMAlgorithm = LLM_TestSuiteGenerator

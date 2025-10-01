import time
import json
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import os
from stgem.limit import Limit
from stgem.search import SearchSpace
from stgem.monitor.stl import STLRobustness as Goal
from stgem.sut import SystemUnderTest

from stgem import logging
from stgem.search import SearchSpace
from stgem.testgenerator.llm.client import LLM_Client

from stgem.testgenerator import TestGenerator
from stgem.testsuitegenerator.parameters import get_LLM_parameters as get_parameters
from stgem.testgenerator.llm.factory import make_client
from stgem.testgenerator.llm.promptbuilder import PromptBuilder
import re
from stgem.testgenerator.llm.policyrules import PolicyRules


class LLM_as_Policy_Updater(TestGenerator):
    # The default parameters will be fetched via the function get_parameters.
    default_parameters = {}
    def __init__(self, 
                 generator_parameters: Dict[str, Any] = None,
                 client_parameters: Dict[str, Any] = None,
                 prompt_parameters: Dict[str, Any] = None,
                 client=None):
        if generator_parameters is None:
            generator_parameters = get_parameters("default")["generator_parameters"]
        super().__init__(parameters=generator_parameters)

        self.client_parameters = client_parameters
        self.prompt_parameters = prompt_parameters
        self.prompt_builder = PromptBuilder(parameters=self.prompt_parameters)
        # Instantiate client via factory or use injected client
        if client is not None:
            self.client = client
        else:
            self.client = make_client(client_parameters)
        

        self.mode = "llm_as_policy_updater"
        self.input_features: Dict[str, Dict[str, Any]] = {}
        self.limit: Optional[Limit] = None
        self.sut: Optional[SystemUnderTest] = None
        self.goal: Optional[Goal] = None
        self.goal_str: Optional[str] = None
        self.robustness_threshold = 0.0
        # Initialized in setup() using feature names and parameters
        self.policy_rules = None

    def setup(self, sut: SystemUnderTest, search_space: SearchSpace, limit: Limit, goal: Goal, robustness_threshold: float = 0.0, random_search_limit: int = None, policy_update_frequency: int = None):
        if random_search_limit is None or policy_update_frequency is None: 
            raise ValueError("Both random_search_limit and policy_update_frequency must be provided for LLM_as_Policy_Updater.")

        # Normalize input representation into flattened named features like generator does
        for feature in search_space.new_ifv():
            for dim in range(1, feature.dimension + 1):
                self.input_features[f"{feature.name}{dim}"] = {
                    "range": "[-1 , 1]",
                    "type": "real number",
                }
        self.search_space = search_space
        self.sut = sut
        self.limit = limit
        self.goal = goal
        self.goal_str = str(goal)
        self.robustness_threshold = robustness_threshold

        # Build rules from parameters and feature names
        feature_names = list(self.input_features.keys())
        rules_cfg = (self.prompt_parameters or {}).get("policy_rules") or (self.parameters or {}).get("policy_rules")
        self.policy_rules = PolicyRules.from_context(rules_cfg, feature_names=feature_names, goal_str=self.goal_str)

        # Attach a short rules description to the prompt header via goal extension
        # so that the LLM is informed about time/coupling constraints.
        if self.policy_rules:
            rules_desc = self.policy_rules.describe()
            augmented_goal = f"{self.goal_str} | CouplingRules: {rules_desc}"
        else:
            augmented_goal = self.goal_str


        self.prompt_builder.setup(inputs=self.input_features, goal=augmented_goal, 
                                  limit=self.limit, robustness_threshold=self.robustness_threshold, 
                                  default_rules=self.default_policy_for_llm_as_policy_updater, mode = self.mode,
                                  random_search_limit=random_search_limit, policy_update_frequency=policy_update_frequency)
        self.client.setup(prompt_builder=self.prompt_builder)
  


    def train(self, I: np.array, O: np.array, remaining: float = 1.0, **kwargs):
        performance = {}
        time_start = time.perf_counter()
        logging.debug("Updating LLM-based policy parameters...")

        # Choose best-k to summarize history
        k = getattr(self, "k", 20)
        best_k = self._best_k_candidates(I=I, O=O, k=k)
        # Load prior policy versions from the per-run JSONL log if available
        prior_policies = []
        try:
            log_path = self.client.parameters.get("policy_version_log_full_path") if hasattr(self, "client") and hasattr(self.client, "parameters") else None
            if log_path and os.path.exists(log_path):
                with open(log_path, "r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                            # Prefer 'after' as the post-update policy snapshot
                            pol = rec.get("after") or rec.get("policy") or rec.get("current_policy")
                            if isinstance(pol, dict):
                                prior_policies.append(pol)
                        except Exception:
                            # skip malformed lines
                            pass
        except Exception:
            prior_policies = []

        prompt = self.prompt_builder.build_llm_as_policy_updater_prompt(
            I=I, O=O,
            current_policy=self._policy_params(),
            best_k_candidates=best_k, k=k,
            prior_policies=prior_policies,
        )
        # Provide explicit context for training calls from Policy Updater role
        ctx = {"is_training": True, "role": self.__class__.__name__}
        # If upstream provided additional context (e.g., origin), merge it
        if isinstance(kwargs, dict):
            for k, v in kwargs.items():
                ctx.setdefault(k, v)
        response = self.client.send_request(prompt, context=ctx)

        # Try to parse JSON updates
        try:
            updates = json.loads(response)
        except Exception:
            updates = {}

        # Apply updates with validation
        before = self._policy_params()
        for key, val in updates.items():
            # Accept both legacy 'temperature' and new 'sampler_temperature' for compatibility
            if key in ("temperature", "sampler_temperature"):
                self.parameters["sampler_temperature"] = max(0.1, min(5.0, float(val)))
            elif key == "exploration_weight":
                self.parameters["exploration_weight"] = max(0.0, min(1.0, float(val)))
            elif key == "boundary_focus":
                self.parameters["boundary_focus"] = max(0.0, min(1.0, float(val)))
            elif key == "perturbation_scale":
                self.parameters["perturbation_scale"] = max(0.01, min(1.0, float(val)))
            elif key == "selection_pressure":
                self.parameters["selection_pressure"] = max(0.0, min(1.0, float(val)))

        # Version log policy change
        try:
            after = self._policy_params()
            # Use client-resolved per-run path for policy versioning logs
            log_path = self.client.parameters.get("policy_version_log_full_path") if hasattr(self, "client") and hasattr(self.client, "parameters") else None
            if log_path and before != after:
                # Ensure directory exists
                try:
                    dname = os.path.dirname(log_path)
                    if dname and not os.path.exists(dname):
                        os.makedirs(dname, exist_ok=True)
                except Exception:
                    pass
                rec = {
                    "ts": time.time(),
                    "run_id": getattr(self.client, "parameters", {}).get("run_id"),
                    "event": "policy_update",
                    "before": before,
                    "after": after,
                    "history_size": len(I),
                }
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

        performance["training_time"] = time.perf_counter() - time_start
        return performance 
    
    def generate_next_normalized(self, remaining: float = 1.0) -> tuple[np.array, float]:
        """Sample next candidate in normalized space using current fixed policy rules."""
        d = len(self.input_features)
        # base random sample in [-1,1]
        nv = 2 * np.random.rand(d) - 1

        # Apply boundary focus occasionally
        if np.random.rand() < self.parameters.get("boundary_focus", 0.2):
            for i in range(d):
                if np.random.rand() < 0.5:
                    nv[i] = -1 + np.random.rand() * 0.2
                else:
                    nv[i] = 1 - np.random.rand() * 0.2

        # Exploitation: perturb around best candidate
        I = self.search_space.known_inputs()
        O = self.search_space.known_outputs()
        temp = float(self.parameters.get("sampler_temperature", self.parameters.get("temperature", 1.0)))
        # Exploration/exploitation mixing influenced by sampler_temperature
        # Higher temp => more exploration
        explore_bias = np.clip((temp - 1.0) * 0.15, -0.3, 0.3)
        explore_threshold = np.clip(self.parameters.get("exploration_weight", 0.5) + explore_bias, 0.0, 1.0)
        if len(I) > 0 and np.random.rand() > explore_threshold:
            best_idx = int(np.argmin(np.array(O).flatten()))
            base = np.array(I[best_idx], dtype=float)
            base_scale = float(self.parameters.get("perturbation_scale", 0.1))
            # Temperature scales the local noise
            scale = np.clip(base_scale * (0.5 + 0.5 * temp), 0.01, 1.0)
            noise = np.random.normal(0, scale, size=d)
            nv = np.clip(base + noise, -1.0, 1.0)

        # Apply policy rules repair for time/coupling constraints
        if self.policy_rules is not None:
            nv, _ = self.policy_rules.repair_candidate(nv)

        # Estimate robustness using a very simple linear regression on normalized space
        est = self._estimate_r(nv)
        return nv, est, {"policy": "local"}

    # helpers
    def _policy_params(self) -> Dict[str, Any]:
        return {
            # Emit the new name; also fall back to legacy key for older runs
            "sampler_temperature": self.parameters.get("sampler_temperature", self.parameters.get("temperature", 1.0)),
            "exploration_weight": self.parameters.get("exploration_weight", 0.5),
            "boundary_focus": self.parameters.get("boundary_focus", 0.2),
            "perturbation_scale": self.parameters.get("perturbation_scale", 0.1),
            "selection_pressure": self.parameters.get("selection_pressure", 0.8),
        }

    def _best_k_candidates(self, I: List[np.array], O: List[np.array], k: int) -> List[Tuple[np.array, float]]:
        candidates = list(zip(I, O))
        candidates.sort(key=lambda x: x[1])
        return candidates[:k]

    def _estimate_r(self, x: np.ndarray) -> float:
        # Fit least-squares r = a0 + a^T x on history; fall back to mean if ill-conditioned
        I = self.search_space.known_inputs()
        O = self.search_space.known_outputs()
        try:
            if len(I) >= 2:
                X = np.hstack([np.ones((len(I), 1)), np.array(I)])
                y = np.array(O).reshape(-1, 1)
                # Solve normal equations with ridge for stability
                ridge = 1e-6 * np.eye(X.shape[1])
                beta = np.linalg.solve(X.T @ X + ridge, X.T @ y)
                xv = np.hstack([1.0, np.array(x)])
                # Compute scalar prediction safely, avoiding deprecated float(ndarray) conversion
                pred_val = np.dot(xv, beta).ravel()[0]
                pred = float(np.clip(pred_val, 0.0, 1.0))
                return pred
            elif len(I) == 1:
                return float(np.array(O).reshape(-1)[0])
            else:
                return 0.5
        except Exception:
            return 0.5

    def _process_limit_string(self, limit_str: str) -> str:
        if 'WT' in limit_str:
            raise ValueError('limit cannot contain WallTime')
        exec_match = re.search(r'E:(\d+)/(\d+)', limit_str)
        crit_match = re.search(r'C:(\d+)/(\d+)', limit_str)
        has_exec = has_crit = False
        parts = []
        if exec_match:
            cur, tot = map(int, exec_match.groups())
            has_exec = True
            parts.append(f"Total execution budget is {tot}, currently, {cur} tests have been executed")
        if crit_match:
            cur, tot = map(int, crit_match.groups())
            has_crit = True
            parts.append(f"Total critical test count is {tot}, currently, {cur} tests have been found")
        if not (has_exec or has_crit):
            raise ValueError(f"No valid execution or critical test counts found in limit string: {limit_str}")
        return "; ".join(parts) + "."
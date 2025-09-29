from typing import Dict, Any, List, Tuple
import os
import yaml
from stgem.testsuitegenerator.parameters import get_LLM_parameters as get_parameters
from stgem.util import merge_dictionary
import numpy as np
from stgem.limit import Limit
from stgem.search import SearchSpace
from stgem.monitor.stl import STLRobustness as Goal
from stgem.sut import SystemUnderTest
import re

class PromptBuilder:
    default_parameters = {}
    def __init__(self, parameters: Dict[str, Any] = None):
        if parameters is None:
            parameters = get_parameters("default")["prompt_parameters"]
        self.parameters = merge_dictionary(parameters, self.default_parameters)
        self.inputs = {}
        self.goal = ""
        self.limit = None
        self.header = ""
        self.robustness_threshold = 0.0
        self.number_of_candidates = 1
        self.input_dimension = 0
        # controlled via version logs; free-form text captured per training
        self.searching_strategy = ""
        self.templates = {}
        # optional prompt knobs
        try:
            self.reason_words_limit = int((self.parameters or {}).get("reason_words_limit", 20))
        except Exception:
            self.reason_words_limit = 20

    def setup(self, inputs: Dict[str, Dict[str, Any]], goal: str, limit: Limit, robustness_threshold: float):
        self.inputs = inputs
        self.input_dimension = len(inputs)
        if self.input_dimension == 0:
            raise ValueError("Input dimension cannot be zero.")
        self.goal = goal
        self.limit = limit
        self.robustness_threshold = robustness_threshold
        self._load_templates()
        self.header = self._build_prompt_header()

    def build_prompt(self, user_input: str) -> str:
        return self.header + f"User Input: {user_input}\n"

    def _build_prompt_header(self) -> str:
        # If YAML template for header exists, format it; else use default
        tmpl = None
        if self.templates and isinstance(self.templates, dict):
            tmpl = self.templates.get("header")

        if tmpl:
            # allow placeholders {goal}, {robustness_threshold}, {limit}, {inputs}
            inputs_desc = "\n".join([f" {name} in {details['range']}, type is {details['type']}" for name, details in self.inputs.items()])
            try:
                header = tmpl.format(goal=self.goal,
                                     robustness_threshold=self.robustness_threshold,
                                     limit=self._process_limit_string(str(self.limit)),
                                     inputs=inputs_desc)
                if not header.endswith("\n"):
                    header += "\n"
                return header
            except Exception:
                pass

        # Fallback default header
        header = "Role: You are an expert test case generator.\n"
        header += f"Formula: {self.goal}\n"
        header += f"Objective: Minimize robustness r in [0,1] (smaller is better). A 'critical' test is r equals to or less than {self.robustness_threshold} \n"
        header += f"Budget: {self._process_limit_string(str(self.limit))}\n"
        header += f"Inputs format:\n"
        for name, details in self.inputs.items():
            header += f" {name} in {details['range']}, type is {details['type']}\n"
        return header

    def _load_templates(self):
        path = self.parameters.get("yaml_path")
        if not path:
            self.templates = {}
            return
        # Resolve path relative to CWD
        if not os.path.isabs(path):
            path = os.path.abspath(path)
        if not os.path.exists(path):
            self.templates = {}
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            # Expect keys like header, training, generation, policy_update
            self.templates = data
        except Exception:
            self.templates = {}
    

    def build_training_prompt(self, I: np.array, O: np.array, prior_strategies: List[str] | None = None) -> str:
        prompt = self._build_prompt_header()
        body = None
        if isinstance(self.templates, dict):
            tmpl = self.templates.get("training")
            if tmpl:
                try:
                    body = tmpl.format(strategy=self.searching_strategy)
                except Exception:
                    body = None
        if not body:
            body = (
                "Output format: Free Form of Searching Strategies, separated using numbers \n"
                "Instructions: Based on the entire history, refine the searching strategies. \n"
            )
        prompt += body
        # attach prior strategies history if provided
        if prior_strategies:
            prompt += "Prior Strategy Versions (most recent last):\n"
            for i, s in enumerate(prior_strategies[-10:], 1):
                prompt += f"(v{-len(prior_strategies)+i}) {s}\n"
        prompt += "History(Time Sequenced):\n"
        # I and O are all the executed test cases and their robustness values
        for idx, (i, o) in enumerate(zip(I, O)):
            prompt += f"#{idx + 1} Input={np.array2string(i, separator=',', formatter={'all': lambda x: str(x)})[1:-1]} r={o[0]}\n"
        return prompt



    def build_generation_prompt_body(self, best_k_candidates: List[Tuple[np.array, float]], k: int) -> str:
        prompt = self._build_prompt_header()
        prompt += f"Searching Strategy: {self.searching_strategy}\n"
        if isinstance(self.templates, dict) and self.templates.get("generation"):
            try:
                prompt += self.templates["generation"].format(
                    input_dimension=self.input_dimension,
                    number_of_candidates=self.number_of_candidates,
                    reason_words_limit=self.reason_words_limit,
                )
            except Exception:
                prompt += (
                    "Return ONLY a valid JSON object per candidate with keys 'input' (array of length {d}), 'est_r' (number), 'reason' (string). No extra text.\n".format(d=self.input_dimension)
                )
        else:
            prompt += (
                "Return ONLY a valid JSON object per candidate with keys 'input' (array of length {d}), 'est_r' (number), 'reason' (string). No extra text.\n".format(d=self.input_dimension)
            )

        prompt += f"Instructions: Propose exactly {self.number_of_candidates} next input vector to minimize robustness given the history. \n"
        prompt += f"History(Best {k} with lowest robustness):\n"
        # I and O are all the executed test cases and their robustness values
        for (i, o) in best_k_candidates:
            prompt += f"Input={np.array2string(i, separator=',', formatter={'all': lambda x: str(x)})[1:-1]} r={o[0]}\n"
        return prompt

    def build_policy_update_prompt(self, I: np.array, O: np.array, current_policy: Dict[str, Any], best_k_candidates: List[Tuple[np.array, float]], k: int, prior_policies: List[Dict[str, Any]] | None = None) -> str:
        prompt = self._build_prompt_header()
        prompt += "Policy Update: Please return ONLY a JSON object with numeric fields to update policy parameters.\n"
        # Accept both legacy 'temperature' and new 'sampler_temperature' for clarity and compatibility
        prompt += "Allowed keys: sampler_temperature (or temperature), exploration_weight, boundary_focus, perturbation_scale, selection_pressure.\n"
        prompt += f"Current policy: {current_policy}\n"
        # attach prior policy versions if provided
        if prior_policies:
            prompt += "Prior Policy Versions (most recent last):\n"
            for i, pol in enumerate(prior_policies[-10:], 1):
                prompt += f"(v{-len(prior_policies)+i}) {pol}\n"
        # Use full time-sequenced history for policy updates as per design
        prompt += "History(Time Sequenced):\n"
        for idx, (i, o) in enumerate(zip(I, O)):
            prompt += f"#{idx + 1} Input={np.array2string(i, separator=',', formatter={'all': lambda x: str(x)})[1:-1]} r={o[0]}\n"
        prompt += "Return JSON only.\n"
        return prompt


    

    def __getattr__(self, name):
        if name in self.__dict__:
            return self.__dict__.get(name)
        elif "parameters" in self.__dict__ and name in self.parameters:
            return self.parameters.get(name)
        else:
            raise AttributeError(name)
        

    def _process_limit_string(self, limit_str: str) -> str:
        """
        Process the limit string and return a formatted description.

        Args:
            limit_str: String representation of the limit (e.g., 'E:0/400 C:0/1').

        Returns:
            Formatted string describing execution and critical test counts, or a default message if no counts are found.

        Raises:
            ValueError: If the limit string contains 'WT' or has invalid count formats.
        """
        if 'WT' in limit_str:
            raise ValueError('limit cannot contain WallTime')

        # Initialize default values
        current_exec, total_exec = 0, 0
        current_crit, total_crit = 0, 0
        has_exec, has_crit = False, False

        # Try to extract E:current/total and C:current/total using regex
        exec_match = re.search(r'E:(\d+)/(\d+)', limit_str)
        crit_match = re.search(r'C:(\d+)/(\d+)', limit_str)

        # Parse execution counts if present
        if exec_match:
            try:
                current_exec, total_exec = map(int, exec_match.groups())
                has_exec = True
            except ValueError:
                raise ValueError(f"Invalid execution counts in limit string: {limit_str}")

        # Parse critical test counts if present
        if crit_match:
            try:
                current_crit, total_crit = map(int, crit_match.groups())
                has_crit = True
            except ValueError:
                pass # Ignore invalid critical counts since calling critical tests will not include this by default

        # If neither E nor C is found, return the original string as a safe default
        if not (has_exec or has_crit):
            return limit_str.strip().rstrip('.') + '.'

        # Build the formatted string based on available counts
        parts = []
        if has_exec:
            parts.append(f"Total execution budget is {total_exec}, currently, {current_exec} tests have been executed")
        if has_crit:
            parts.append(f"Total critical test count is {total_crit}, currently, {current_crit} tests have been found")

        return "; ".join(parts) + "."
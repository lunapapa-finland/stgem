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
import json
import pandas as pd

class PromptBuilder:
    default_parameters = {}
    def __init__(self, parameters: Dict[str, Any] = None):
        if parameters is None:
            parameters = get_parameters("default")["prompt_parameters"]
        self.parameters = merge_dictionary(parameters, self.default_parameters)
        self.inputs = {}
        self.goal = ""
        self.limit = None
        self.mode = ""
        self.header = ""
        self.robustness_threshold = 0.0
        self.number_of_candidates = 1
        self.input_dimension = 0
        # controlled via version logs; free-form text captured per training
        self.searching_strategy = ""
        self.templates = {}
        # self.warmup_n: int = 0
        # optional prompt knobs
        try:
            self.reason_words_limit = int((self.parameters or {}).get("reason_words_limit", 20))
        except Exception:
            self.reason_words_limit = 20

    def setup(
        self,
        inputs: Dict[str, Dict[str, Any]],
        goal: str,
        limit: Limit,
        robustness_threshold: float,
        mode: str | None = None,
        training_patience: int | None = None,
    ):
        if mode is None:
            raise ValueError("Mode cannot be None.")
        else:
            self.mode = mode

        # if training_patience is None:
        #     raise ValueError("training_patience must be provided.")


        self.training_patience = training_patience


        self.inputs = inputs
        self.input_dimension = len(inputs)
        if self.input_dimension == 0:
            raise ValueError("Input dimension cannot be zero.")
        self.goal = goal
        self.limit = limit
        self.robustness_threshold = robustness_threshold
        self._load_templates()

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

    def __getattr__(self, name):
        if name in self.__dict__:
            return self.__dict__.get(name)
        elif "parameters" in self.__dict__ and name in self.parameters:
            return self.parameters.get(name)
        else:
            raise AttributeError(name)
        

    def _process_limit_string(self, limit_str: str) -> str:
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
        if has_crit:
            if total_crit == 1:
                parts.append(f"to find 1 critical test AS SOON AS POSSIBLE and before running out of execution budget.")
            else:
                parts.append(f"to find {total_crit} critical tests AS SOON AS POSSIBLE and before running out of execution budget.")
        else:
            raise ValueError("limit must contain critical test count C:current/total")
        if has_exec:
            parts.append(f"Total execution budget is {total_exec}")

        return " ".join(parts)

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
                raise ValueError("Error formatting header template with provided parameters.")





    def _build_prompt_body(self, internal_history: pd.DataFrame | None = None, log_path: str | None = None) -> str:

        history_block = []
        s_count = 0  # strategy count
        for _, row in internal_history.iterrows():
            if row['type'] == 'generation':
                # Format generation entry: inputs, robustness, reason
                inputs_str = str(row['inputs'])
                robustness_str = str(row['robustness']) 
                if  row['generator'] == 'Random':
                    reason_str = "Exploration, " + str(row['reason'])
                elif row['generator'] == 'LLM_as_Generator':
                    reason_str = "Exploitation, " + str(row['reason'])
                line = f"Inputs: {inputs_str}, r: {robustness_str}, Reason: {reason_str}"
            elif row['type'] == 'training':
                strategies_str = str(row['strategies']) 
                line = f"Strategies V{s_count}: {strategies_str}"
                s_count += 1
            else:
                raise ValueError(f"Unknown entry type in history: {row['type']}")
            history_block.append(line)
        if history_block == []:
            history_block.append("No history available yet.")
        return '\n'.join(history_block)

   




    def build_llm_as_generator_training_prompt(self, internal_history: pd.DataFrame | None = None, log_path: str | None = None, ) -> str:

        # Assemble final prompt using YAML template
        header = self._build_prompt_header()
        history_block= self._build_prompt_body(internal_history, log_path)
        instructions = self.templates.get("llm_as_generator_training_instructions") if (self.templates and isinstance(self.templates, dict)) else None
        instructions = instructions.format(number_of_candidates=self.training_patience)

        if not instructions:
            raise ValueError("No training template found in loaded templates (key: 'llm_as_generator_training_instructions').")

        tmpl = self.templates.get("body") if (self.templates and isinstance(self.templates, dict)) else None
        if not tmpl:
            raise ValueError("No training template found in loaded templates (key: 'body').")

        try:
            body = tmpl.format(
                number_of_candidates=self.training_patience,
                history_block=history_block,
                instructions=instructions,
            )
        except Exception as e:
            raise ValueError(f"Error formatting training template with provided parameters: {e}")

        return header + body



    def build_llm_as_generator_generation_prompt(
        self,
        internal_history: pd.DataFrame | None = None,
        log_path: str | None = None,
    ) -> str:
        # Assemble final prompt using YAML template
        header = self._build_prompt_header()
        history_block = self._build_prompt_body(internal_history, log_path)
        instructions = self.templates.get("llm_as_generator_generation_instructions") if (self.templates and isinstance(self.templates, dict)) else None

        try: 
            # Identify the area with lowest robustness from history
            min_robustness_idx = internal_history['robustness'].idxmin()
            # Get the corresponding value in column 'inputs'
            lowest_robustness_area = internal_history.loc[min_robustness_idx, 'inputs']
            lowest_robustness = internal_history.loc[min_robustness_idx, 'robustness']
        except Exception:
            lowest_robustness_area = "Not Available Yet"
            lowest_robustness = 1.0
        instructions = instructions.format(number_of_candidates=1, reason_words_limit=self.reason_words_limit, lowest_robustness_area=lowest_robustness_area, lowest_robustness=lowest_robustness)

        if not instructions:
            raise ValueError("No training template found in loaded templates (key: 'llm_as_generator_generation_instructions').")

        tmpl = self.templates.get("body") if (self.templates and isinstance(self.templates, dict)) else None
        if not tmpl:
            raise ValueError("No training template found in loaded templates (key: 'body').")
        


        try:
            body = tmpl.format(
                number_of_candidates=1,
                history_block=history_block,
                instructions=instructions,

            )
        except Exception as e:
            raise ValueError(f"Error formatting training template with provided parameters: {e}")
        return header + body

    def load_prompt_instruction_from_llm_as_generator_training_stage(self) -> str:
        instructions = self.templates.get("llm_as_generator_training_instructions_in_prompt_request") if (self.templates and isinstance(self.templates, dict)) else None
        try:
            instructions = instructions.format(n_no_improve=self.training_patience)
        except Exception as e:
            raise ValueError(f"Error formatting training template with provided parameters: {e}")
        if not instructions:
            raise ValueError("No prompt instruction template found in loaded templates (key: 'llm_as_generator_training_instructions_in_prompt_request').")
        return instructions
    


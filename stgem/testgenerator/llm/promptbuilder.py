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
        self.stl_equation = ""
        self.output_resample_frequency: int | None = None
        self.test_duration: float | None = None
        # optional prompt knobs
        try:
            self.reason_words_limit = int((self.parameters or {}).get("reason_words_limit", 20))
        except Exception:
            self.reason_words_limit = 20

    def setup(
        self,
        inputs: Dict[str, Dict[str, Any]],
        outputs: Dict[str, Dict[str, Any]],
        goal: str,
        limit: Limit,
        robustness_threshold: float,
        mode: str | None = None,
        training_patience: int | None = None,
        stl_equation: str | None = None,
        output_resample_frequency: int | None = None,
        test_duration: float | None = None
    ):
        if mode is None:
            raise ValueError("Mode cannot be None.")
        else:
            self.mode = mode

        # if training_patience is None:
        #     raise ValueError("training_patience must be provided.")
        self.test_duration = test_duration
        self.output_resample_frequency = output_resample_frequency
        self.training_patience = training_patience
        self.stl_equation = stl_equation

        self.inputs = inputs
        self.outputs = outputs
        self.input_dimension = len(inputs)
        if self.input_dimension == 0:
            raise ValueError("Input dimension cannot be zero.")
        self.goal = goal
        self.limit = limit
        self.robustness_threshold = robustness_threshold
        self._load_templates()
        # allow placeholders {goal}, {robustness_threshold}, {limit}, {inputs}
        self.inputs_desc = json.dumps(self.inputs, indent=2)
        self.output_desc = json.dumps(self.outputs, indent=2)
        # Get input keys string
        self.input_keys = list(self.inputs.keys())
        self.input_keys_string = ", ".join(self.input_keys) if self.input_keys else ""

        # Get output keys string
        self.output_keys = list(self.outputs.keys())
        self.output_keys_string = ", ".join(self.output_keys) if self.output_keys else ""

        # Get all keys string (combine and remove duplicates)
        self.all_keys = sorted(set(self.input_keys + self.output_keys))  # Sorted for consistency
        self.all_keys_string = ", ".join(self.all_keys) if self.all_keys else ""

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
                raise ValueError(f"Invalid critical counts in limit string: {limit_str}, you are calling critical not falsification task.")

        # # If neither E nor C is found, return the original string as a safe default
        # if not (has_exec or has_crit):
        #     return limit_str.strip().rstrip('.') + '.'

        # # Build the formatted string based on available counts
        # parts = []
        # if has_crit:
        #     if total_crit == 1:
        #         parts.append(f"to find one critical test-input pair ({self.input_keys_string}) AS SOON AS POSSIBLE and before running out of execution budget.")
        #     else:
        #         parts.append(f"to find {total_crit} critical test-input pairs ({self.input_keys_string}) AS SOON AS POSSIBLE and before running out of execution budget.")
        # else:
        #     raise ValueError("limit must contain critical test count C:current/total")
        # if has_exec:
        #     parts.append(f"Total execution budget is {total_exec} evaluations.")

        return total_crit, total_exec

    def _build_prompt_header(self) -> str:
        # If YAML template for header exists, format it; else use default
        tmpl = None
        if self.templates and isinstance(self.templates, dict):
            tmpl = self.templates.get("header")

        if tmpl:

            try:
                total_critical, total_executions = self._process_limit_string(str(self.limit))
                header = tmpl.format(goal=self.goal,
                                     robustness_threshold=self.robustness_threshold,
                                     total_critical=total_critical,
                                     total_executions=total_executions,
                                     inputs=self.inputs_desc,
                                     outputs=self.output_desc,
                                     stl_equation=self.stl_equation,
                                     all_keys_string=self.all_keys_string,
                                     input_keys_string=self.input_keys_string,
                                     output_keys_string=self.output_keys_string,
                                     output_resample_frequency=self.output_resample_frequency,
                                     test_duration=self.test_duration,
                )
                if not header.endswith("\n"):
                    header += "\n"
                return header
            except Exception:
                raise ValueError("Error formatting header template with provided parameters.")





    def _build_prompt_body(self, internal_history: pd.DataFrame | None = None, log_path: str | None = None) -> str:

        history_block = []
        s_count = 0  # strategy count
        for idx, row in internal_history.iterrows():
            if row['type'] == 'generation':
                # Format generation entry: inputs, robustness, reason
                inputs_str = str(row['inputs'])
                resampled_outputs_str = str(row['resampled_outputs']) if 'resampled_outputs' in row else None
                robustness_str = str(row['robustness']) 
                if  row['generator'] == 'Random':
                    reason_str = "Exploration, " + str(row['reason'])
                elif row['generator'] == 'LLM_as_Generator':
                    reason_str = "Exploitation, " + str(row['reason'])
                if resampled_outputs_str is not None:
                    line = f"#{row['step']} Evaluation\n Tested Inputs: {inputs_str}\n Resampled Outputs: {resampled_outputs_str}\n Robustness: {robustness_str}\n Reason: {reason_str}"
                else:
                    line = f"#{row['step']} Evaluation\n Tested Inputs: {inputs_str}\n Resampled Outputs: 'Too large to Present, skipping'\n Robustness: {robustness_str}\n Reason: {reason_str}"
            elif row['type'] == 'training':
                strategies_str = str(row['strategies']) 
                line = f"Strategies V{s_count}: {strategies_str}"
                s_count += 1
            else:
                raise ValueError(f"Unknown entry type in history: {row['type']}")
            history_block.append(line)
        if history_block == []:
            history_block.append("No history available yet.")
        return '\n'.join(history_block)+ '\n', internal_history.iloc[-1].get('stagnation_active', False) if internal_history is not None and not internal_history.empty else False

   




    # def build_llm_as_generator_training_prompt(self, internal_history: pd.DataFrame | None = None, log_path: str | None = None, ) -> str:

    #     # Assemble final prompt using YAML template
    #     header = self._build_prompt_header()
    #     history_block= self._build_prompt_body(internal_history, log_path)
    #     instructions = self.templates.get("llm_as_generator_training_instructions") if (self.templates and isinstance(self.templates, dict)) else None
    #     instructions = instructions.format(number_of_candidates=self.training_patience)

    #     if not instructions:
    #         raise ValueError("No training template found in loaded templates (key: 'llm_as_generator_training_instructions').")

    #     tmpl = self.templates.get("body") if (self.templates and isinstance(self.templates, dict)) else None
    #     if not tmpl:
    #         raise ValueError("No training template found in loaded templates (key: 'body').")
    #     try:
    #         body = tmpl.format(
    #             number_of_candidates=self.training_patience,
    #             history_block=history_block,
    #             instructions=instructions,
    #         )
    #     except Exception as e:
    #         raise ValueError(f"Error formatting training template with provided parameters: {e}")

    #     return header + body



    def build_llm_as_generator_generation_prompt(
        self,
        internal_history: pd.DataFrame | None = None,
        log_path: str | None = None,
    ) -> str:
        # Assemble final prompt using YAML template
        header = self._build_prompt_header()
        history_block, stagnation_status = self._build_prompt_body(internal_history, log_path)
        # instructions = self.templates.get("llm_as_generator_generation_instructions") if (self.templates and isinstance(self.templates, dict)) else None

        # try: 
        #     # Identify the area with lowest robustness from history
        #     min_robustness_idx = internal_history['robustness'].idxmin()
        #     # Get the corresponding value in column 'inputs'
        #     lowest_robustness_area = internal_history.loc[min_robustness_idx, 'inputs']
        #     lowest_robustness = internal_history.loc[min_robustness_idx, 'robustness']
        # except Exception:
        #     lowest_robustness_area = "Not Available Yet"
        #     lowest_robustness = 1.0
        # instructions = instructions.format(number_of_candidates=1, reason_words_limit=self.reason_words_limit, lowest_robustness_area=lowest_robustness_area, lowest_robustness=lowest_robustness)

        # if not instructions:
        #     raise ValueError("No training template found in loaded templates (key: 'llm_as_generator_generation_instructions').")

        body_tmpl = self.templates.get("body") if (self.templates and isinstance(self.templates, dict)) else None
        if not stagnation_status: 
            exploitation_content = self.templates.get("exploitationTrack1") if (self.templates and isinstance(self.templates, dict)) else None
        else:
            exploitation_content = self.templates.get("exploitationTrack2") if (self.templates and isinstance(self.templates, dict)) else None
        if not body_tmpl or not exploitation_content:
            raise ValueError("No template found in loaded templates.")
        total_critical, total_executions = self._process_limit_string(str(self.limit))
        try:
            body = body_tmpl.format(
                history_block=history_block,
                exploitation_content=exploitation_content,
                total_executions=total_executions,
                no_of_candidates=1,
                input_keys_string=self.input_keys_string,
            )
            
        except Exception as e:
            raise ValueError(f"Error formatting training template with provided parameters: {e}")
        return header + '\n' + body

    def load_prompt_instruction_from_llm_as_generator_training_stage(self) -> str:
        instructions = self.templates.get("llm_as_generator_training_instructions_in_prompt_request") if (self.templates and isinstance(self.templates, dict)) else None
        try:
            instructions = instructions.format(n_no_improve=self.training_patience)
        except Exception as e:
            raise ValueError(f"Error formatting training template with provided parameters: {e}")
        if not instructions:
            raise ValueError("No prompt instruction template found in loaded templates (key: 'llm_as_generator_training_instructions_in_prompt_request').")
        return instructions
    


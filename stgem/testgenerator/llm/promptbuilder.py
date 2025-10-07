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
        initial_random_search_count: int | None = None,
        training_patience: int | None = None,
        n_no_improve: int | None = None,
    ):
        if mode is None:
            raise ValueError("Mode cannot be None.")
        else:
            self.mode = mode

        if initial_random_search_count is None:
            raise ValueError("initial_random_search_count must be provided.")
        if training_patience is None:
            raise ValueError("training_patience must be provided.")
        if n_no_improve is None:
            raise ValueError("n_no_improve must be provided.")

        self.initial_random_search_count = initial_random_search_count
        self.training_patience = training_patience
        self.n_no_improve = n_no_improve

        self.inputs = inputs
        self.input_dimension = len(inputs)
        if self.input_dimension == 0:
            raise ValueError("Input dimension cannot be zero.")
        self.goal = goal
        self.limit = limit
        self.robustness_threshold = robustness_threshold
        self._load_templates()
        # self.header = self._build_prompt_header()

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
                raise ValueError("Error formatting header template with provided parameters.")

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



    def _build_prompt_body(self, I: np.array, O: np.array, log_path: str | None = None) -> str:
        # Helper to format an input/robustness pair consistently
        def fmt_pair(idx: int, i_vec: np.ndarray, o_val: Any) -> str:
            try:
                r_val = o_val[0] if isinstance(o_val, (list, tuple, np.ndarray)) else o_val
            except Exception:
                r_val = o_val
            i_txt = np.array2string(i_vec, separator=',', formatter={'all': lambda x: str(x)})[1:-1]
            return f"#{idx} Input=[{i_txt}] r={r_val}"

        # Derive counts directly
        total_n = len(I)
        warmup_n = self.initial_random_search_count
        iter_block = self.training_patience

        # STEP 1: Warm-up block
        warmup_lines: List[str] = []
        if warmup_n and warmup_n > 0:
            warmup_lines.append(f"Phase1: Warm-up random search results (N={warmup_n}):")
            for idx in range(min(warmup_n, total_n)):
                warmup_lines.append(fmt_pair(idx + 1, I[idx], O[idx]))
        warmup_block = "\n".join(warmup_lines)

        # STEP 2 and 3: Read strategies log (JSONL) and attach time-sequenced history
        if log_path is None:
            raise ValueError("log_path must be provided for strategy/history reconstruction.")

        strategies: List[Dict[str, Any]] = []
        if os.path.exists(log_path):
            with open(log_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        rec = {"raw": line}

                    # Extract the strategy content if present
                    strat = None
                    if isinstance(rec, dict):
                        s = rec.get("strategy")
                        if isinstance(s, dict):
                            strat = s
                        elif isinstance(s, str) and s.strip().startswith("{"):
                            try:
                                strat = json.loads(s)
                            except Exception:
                                strat = {"strategy1": s.strip()}
                        elif isinstance(s, str) and s.strip():
                            strat = {"strategy1": s.strip()}
                        elif "raw" in rec and isinstance(rec["raw"], str):
                            raw = rec["raw"].strip()
                            if raw.startswith("{"):
                                try:
                                    strat = json.loads(raw)
                                except Exception:
                                    strat = {"strategy1": raw}
                            elif raw:
                                strat = {"strategy1": raw}
                    if isinstance(strat, dict):
                        if not any(k.startswith("strategy") for k in strat.keys()):
                            strat = {"strategy1": json.dumps(strat, ensure_ascii=False)}
                        strategies.append(strat)

        strategy_and_history_block = ""
        if strategies:
            # Build strategy-and-history block by partitioning I/O after warm-up
            strategy_lines: List[str] = []
            ptr_start = warmup_n or 0
            for v_idx, strat in enumerate(strategies, start=1):
                strategy_lines.append(f"Phase{v_idx+1}: Based on the previous Phases, LLM offered such Searching Strategies v{v_idx}:")
                strategy_lines.append(json.dumps(strat, ensure_ascii=False))

                # Attach subsequent execution history
                attach_n = min(iter_block, total_n - ptr_start) if v_idx < len(strategies) else (total_n - ptr_start)
                if attach_n > 0 and ptr_start < total_n:
                    end = min(ptr_start + attach_n, total_n)  # Ensure we don't overshoot
                    strategy_lines.append(f"Correspondingly, the LLM used the Searching Strategies v{v_idx} to generate {attach_n} total test candidates, which are evaluated one by one with their real robustness r:")
                    for idx in range(ptr_start, end):
                        strategy_lines.append(fmt_pair(idx + 1, I[idx], O[idx]))
                    ptr_start = end
                else:
                    strategy_lines.append(f"Executed after proposed strategy version {v_idx} (N=0): no proposed test case yet")
            strategy_and_history_block = "\n".join(strategy_lines)
        else:
            strategy_and_history_block = "No prior searching strategies were logged; only warm-up random search results are available."

        return warmup_block, strategy_and_history_block


    def build_llm_as_generator_training_prompt(self, I: np.array, O: np.array, log_path: str | None = None, ) -> str:

        # Assemble final prompt using YAML template
        header = self._build_prompt_header()
        warmup_block, strategy_and_history_block = self._build_prompt_body(I, O, log_path)
        instructions = self.templates.get("llm_as_generator_training_instructions") if (self.templates and isinstance(self.templates, dict)) else None
        instructions = instructions.format(number_of_candidates=self.training_patience)

        if not instructions:
            raise ValueError("No training template found in loaded templates (key: 'llm_as_generator_training_instructions').")

        tmpl = self.templates.get("llm_as_generator_body") if (self.templates and isinstance(self.templates, dict)) else None
        if not tmpl:
            raise ValueError("No training template found in loaded templates (key: 'llm_as_generator_body').")

        try:
            body = tmpl.format(
                warmup_block=warmup_block,
                number_of_candidates=self.training_patience,
                strategy_and_history_block=strategy_and_history_block,
                instructions=instructions,
            )
        except Exception as e:
            raise ValueError(f"Error formatting training template with provided parameters: {e}")

        return header + body



    def build_llm_as_generator_generation_prompt_body(
        self,
        I: np.array,
        O: np.array,
        log_path: str | None = None,
    ) -> str:
        # Assemble final prompt using YAML template
        header = self._build_prompt_header()
        warmup_block, strategy_and_history_block = self._build_prompt_body(I, O, log_path)
        instructions = self.templates.get("llm_as_generator_generation_instructions") if (self.templates and isinstance(self.templates, dict)) else None
        instructions = instructions.format(number_of_candidates=1, reason_words_limit=self.reason_words_limit, n_no_improve=self.n_no_improve)

        if not instructions:
            raise ValueError("No training template found in loaded templates (key: 'llm_as_generator_generation_instructions').")

        tmpl = self.templates.get("llm_as_generator_body") if (self.templates and isinstance(self.templates, dict)) else None
        if not tmpl:
            raise ValueError("No training template found in loaded templates (key: 'llm_as_generator_body').")

        try:
            body = tmpl.format(
                warmup_block=warmup_block,
                number_of_candidates=1,
                strategy_and_history_block=strategy_and_history_block,
                instructions=instructions,
            )
        except Exception as e:
            raise ValueError(f"Error formatting training template with provided parameters: {e}")
        return header + body

    def build_llm_as_policy_updater_prompt(self, I: np.array, O: np.array, current_policy: Dict[str, Any], best_k_candidates: List[Tuple[np.array, float]], k: int, prior_policies: List[Dict[str, Any]] | None = None) -> str:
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

    def load_prompt_instruction_from_llm_as_generator_training_stage(self) -> str:
        instructions = self.templates.get("llm_as_generator_training_instructions_in_prompt_request") if (self.templates and isinstance(self.templates, dict)) else None
        try:
            instructions = instructions.format(n_no_improve=self.n_no_improve)
        except Exception as e:
            raise ValueError(f"Error formatting training template with provided parameters: {e}")
        if not instructions:
            raise ValueError("No prompt instruction template found in loaded templates (key: 'llm_as_generator_training_instructions_in_prompt_request').")
        return instructions
    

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
        if has_exec:
            parts.append(f"Total execution budget is {total_exec}")
        if has_crit:
            parts.append(f"You need to find {total_crit} critical tests before running out of execution budget")

        return "; ".join(parts) + "."
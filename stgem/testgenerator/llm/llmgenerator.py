import time
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from stgem.limit import Limit
from stgem.search import SearchSpace
from stgem.monitor.stl import STLRobustness as Goal
from stgem.sut import SystemUnderTest

from stgem import logging
from stgem.search import SearchSpace
from stgem.testgenerator.llm.client import LLM_Client

from stgem.testgenerator import TestGenerator
from stgem.testsuitegenerator.parameters import get_LLM_parameters
from stgem.testgenerator.llm.client import LLM_Client  
from stgem.testgenerator.llm.promptbuilder import PromptBuilder
import re


class LLM_as_Generator(TestGenerator):
    # The default parameters will be fetched via the function get_parameters.
    default_parameters = {}
    def __init__(self, 
                 generator_parameters: Dict[str, Any] = None,
                 client_parameters: Dict[str, Any] = None,
                 prompt_parameters: Dict[str, Any] = None):
        if generator_parameters is None:
            generator_parameters = get_LLM_parameters("default")["generator_parameters"]
        super().__init__(parameters=generator_parameters)

        self.client_parameters = client_parameters
        self.prompt_parameters = prompt_parameters

        self.prompt_builder = PromptBuilder(parameters=self.prompt_parameters)
        self.client = LLM_Client(parameters=self.client_parameters)

        self.input_features: Dict[str, Dict[str, Any]] = {}
        self.limit : Optional[Limit] = None
        self.sut : Optional[SystemUnderTest] = None
        self.goal : Optional[Goal] = None
        self.goal_str : str = None
        self.limit_str : str = None
        self.robustness_threshold: float = 0.0
        self.search_space : Optional[SearchSpace] = None

        

    def setup(self, sut: SystemUnderTest, search_space: SearchSpace, limit: Limit, goal: Goal, robustness_threshold: float = 0.0,):
        # set up basic information
        self.sut = sut
        self.limit = limit
        self.goal = goal
        self.goal_str = str(goal)
        self.limit_str = self._process_limit_string(str(limit))
        self.search_space = search_space
        self.robustness_threshold = robustness_threshold
        for feature in self.search_space.new_ifv():
            for dim in range(1, feature.dimension + 1):
                self.input_features[f"{feature.name}{dim}"] = {
                    "range": "[-1 , 1]",  # here cannot use feature.range directly, since the requested candidates are normalized
                    "type": "real number",  # currently only real features are supported
                }

        # set up prompt builder and client
        self.prompt_builder.setup(inputs=self.input_features, goal=self.goal_str, limit=self.limit_str, robustness_threshold=self.robustness_threshold)
        self.client.setup(prompt_builder=self.prompt_builder)





    def train(self, I: np.array, O: np.array, remaining: float = 1.0, **kwargs):

        performance = {}
        time_start = time.perf_counter()
        logging.debug("Training the LLM model...")

        training_prompt = self.prompt_builder.build_training_prompt(I=I, O=O)

        # Finish the implementation of sending request to LLM client and process the response
        response = self.client.send_request(training_prompt)
        # Parse the Response
        search_strategy = self.client.parse_search_strategy_response(response)
        # update the searching strategy in the prompt builder with version control, using JSONL
        # ????

        performance["training_time"] = time.perf_counter() - time_start

        return performance
    
    def generate_next_normalized(self, remaining: float = 1.0) -> tuple[np.array, float]:



        performance = {}
        time_start = time.perf_counter()
        logging.debug("Asking LLM for next normalized output...")
        best_k_candidates = self._best_k_candidates(I=self.search_space.known_inputs(), O=self.search_space.known_outputs(), k=self.k)

        generate_next_prompt = self.prompt_builder.build_generation_prompt_body(best_k_candidates=best_k_candidates, k=self.k)

        # Finish the implementation of sending request to LLM client and process the response
        response = self.client.send_request(generate_next_prompt)
        # Parse the Response
        next_candidate = self.client.parse_generation_next_response(response)

        # Validate the parsed response to ensure it meets the required format and constraints

        candidate_test, estimated_objective = self._candidate_validation(next_candidate)


        
        performance["generation_time"] = time.perf_counter() - time_start

        return candidate_test, estimated_objective, performance
    

    def _candidate_validation(self, candidate: Dict[str, Any]) -> Tuple[np.array, float]:

        return 2 * np.random.rand(len(self.input_features)) - 1, 0.5

    def _best_k_candidates(self, I: List[np.array], O: List[np.array], k: int) -> List[Tuple[np.array, float]]:
        """Select the best k candidates based on their objective values."""

        # Combine inputs and outputs into a list of tuples
        candidates = list(zip(I, O))
        # Sort candidates by their objective values (second element of the tuple)
        candidates.sort(key=lambda x: x[1])
        # Select the top k candidates
        best_k_candidates = candidates[:k]

        return best_k_candidates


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
                raise ValueError(f"Invalid critical test counts in limit string: {limit_str}")

        # If neither E nor C is found, return a default message
        if not (has_exec or has_crit):
            raise ValueError(f"No valid execution or critical test counts found in limit string: {limit_str}")

        # Build the formatted string based on available counts
        parts = []
        if has_exec:
            parts.append(f"Total execution budget is {total_exec}, currently, {current_exec} tests have been executed")
        if has_crit:
            parts.append(f"Total critical test count is {total_crit}, currently, {current_crit} tests have been found")

        return "; ".join(parts) + "."
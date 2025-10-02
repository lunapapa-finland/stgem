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
from stgem.testgenerator.llm.default_client import LLM_Client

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
        pass

    def train(self, I: np.array, O: np.array, remaining: float = 1.0):
        pass
    
    def generate_next_normalized(self, remaining: float = 1.0) -> tuple[np.array, float]:
        pass



    def _estimate_r(self, x: np.ndarray) -> float:
        pass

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


class LLM_as_Policy_Updater(TestGenerator):
    # The default parameters will be fetched via the function get_parameters.
    default_parameters = {}
    def __init__(self, 
                 generator_parameters: Dict[str, Any] = None,
                 client_parameters: Dict[str, Any] = None,
                 prompt_parameters: Dict[str, Any] = None):
        if generator_parameters is None:
            generator_parameters = get_parameters("default")["generator_parameters"]
        super().__init__(generator_parameters)

        self.client_parameters = client_parameters
        self.prompt_parameters = prompt_parameters
        self.prompt_builder = PromptBuilder(parameters=self.prompt_parameters)
        self.client = LLM_Client(parameters=client_parameters)

        self.input_features: Dict[str, Dict[str, Any]] = {}
        self.limit : Optional[Limit] = None
        self.sut : Optional[SystemUnderTest] = None
        self.goal : Optional[Goal] = None



    def setup(self, sut: SystemUnderTest, search_space: SearchSpace, limit: Limit, goal: Goal):
        for feature in search_space.new_ifv():
            self.input_features[feature.name] = {
                "range": feature.range,
                "dimension": feature.dimension
        }
        self.sut = sut
        self.limit = limit
        self.goal = goal

        self.client.setup()

        print(self.input_features)
        print(self.sut)
        print(self.limit)
        print(self.goal)
        

        pass
  


    def train(self, I: np.array, O: np.array, remaining: float = 1.0, **kwargs):

        pass 
    
    def generate_next_normalized(self, remaining: float = 1.0) -> tuple[np.array, float]:
        # prepare prompt for callling LLM to ask for next candidate
        pass
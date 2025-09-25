from typing import Dict, Any
from stgem.testsuitegenerator.parameters import get_LLM_parameters
from stgem.util import merge_dictionary
import numpy as np
from typing import List, Tuple

class PromptBuilder:
    default_parameters = {}
    def __init__(self, parameters: Dict[str, Any] = None):
        if parameters is None:
            parameters = get_parameters("default")["prompt_parameters"]
        self.parameters = merge_dictionary(parameters, self.default_parameters)
        self.inputs = {}
        self.goal = ""
        self.limit = ""
        self.header = ""
        self.robustness_threshold = 0.0
        self.number_of_candidates = 1
        self.input_dimension = 0
        self.searching_strategy = "" # this need to be changed to have verson contriling using Json

    def setup(self, inputs: Dict[str, Dict[str, Any]], goal: str, limit: str, robustness_threshold: float):
        self.inputs = inputs
        self.input_dimension = len(inputs)
        if self.input_dimension == 0:
            raise ValueError("Input dimension cannot be zero.")
        self.goal = goal
        self.limit = limit
        self.robustness_threshold = robustness_threshold
        self.header = self._build_prompt_header()

    def build_prompt(self, user_input: str) -> str:
        return self.header + f"User Input: {user_input}\n"

    def _build_prompt_header(self) -> str:
        header = "Role: You are an expert test case generator.\n"
        header += f"Formula: {self.goal}\n"
        header += f"Objective: Minimize robustness r in [0,1] (smaller is better). A 'critical' test is r equals to or less than {self.robustness_threshold} \n"
        header += f"Budget: {self.limit}\n"
        header += f"Inputs format:\n"
        for name, details in self.inputs.items():
            header += f" {name} in {details['range']}, type is {details['type']}\n"
        
        return header
    

    def build_training_prompt(self, I: np.array, O: np.array) -> str:
        prompt = self._build_prompt_header()
        prompt += f"Output format: Free Form of Searching Strategies, separated using numbers \n"
        prompt += f"Instructions: Based on the entire history, refine the searching strategies. \n"
        prompt += "History(Time Sequenced):\n"
        # I and O are all the executed test cases and their robustness values
        for idx, (i, o) in enumerate(zip(I, O)):
            prompt += f"#{idx + 1} Input={np.array2string(i, separator=',', formatter={'all': lambda x: str(x)})[1:-1]} r={o[0]}\n"
        return prompt



    def build_generation_prompt_body(self, best_k_candidates: List[Tuple[np.array, float]], k: int) -> str:
        prompt = self._build_prompt_header()
        prompt += f"Searching Strategy: {self.searching_strategy}\n"
        prompt += f"Output format: Stricly follow the History inputs. Output ONLY the {self.input_dimension} numbers for <input_vector>, comma-separated, no spaces, no units, no extra text. And the estimated est_r, space-separated, All use up to 10 decimal places. \n"
        prompt += f"Instructions: Propose exactly {self.number_of_candidates} next input vector to minimize robustness given the history. \n"
        prompt += f"History(Best {k} with lowest robustness):\n"
        # I and O are all the executed test cases and their robustness values
        for (i, o) in best_k_candidates:
            prompt += f"Input={np.array2string(i, separator=',', formatter={'all': lambda x: str(x)})[1:-1]} r={o[0]}\n"
        return prompt


    

    def __getattr__(self, name):
        if name in self.__dict__:
            return self.__dict__.get(name)
        elif "parameters" in self.__dict__ and name in self.parameters:
            return self.parameters.get(name)
        else:
            raise AttributeError(name)
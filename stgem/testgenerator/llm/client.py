
from stgem.util import merge_dictionary
from stgem.testgenerator.llm.promptbuilder import PromptBuilder

class LLM_Client:
    default_parameters = {}

    def __init__(self, parameters: dict = None):
        if parameters is None:
            parameters = get_parameters("default")["client_parameters"]
        self.parameters = merge_dictionary(parameters, self.default_parameters)


    def __str__(self):
        return f"LLM_Client(Client Type is {self.model_type}_{self.model})"

    def setup(self, prompt_builder: PromptBuilder = None):
        self.prompt_builder = prompt_builder

    def send_request(self, prompt: str) -> str:
        pass

    def parse_search_strategy_response(self, response: str) -> dict:
        pass

    def parse_generation_next_response(self, response: str) -> dict:
        pass

    def __getattr__(self, name):
        if name in self.__dict__:
            return self.__dict__.get(name)
        elif "parameters" in self.__dict__ and name in self.parameters:
            return self.parameters.get(name)
        else:
            raise AttributeError(name)
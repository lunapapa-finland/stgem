import os

from stgem.testsuitegenerator.llm import LLMTestSuiteGenerator
from stgem.testsuitegenerator.parameters import get_LLM_parameters
from stgem.testsuitegenerator.parameters import get_OGAN_parameters
from stgem.testsuitegenerator.ogan.ogan import OGAN_TestSuiteGenerator

llm_identifiers = {
    "DEEPSEEK-R1-8B",
    "OPENAI-GPT-5-2025-08-07",
    "OPENAI-GPT-5.4-2026-03-05",
    "ANTHROPIC-SONNET-4.6",
    "GEMMA4-E4B",
    "OPENCODE-GPT-5.4-MINI",
}

def build_tsg(identifier, results_dir, execution_budget, seed, alpha_renaming):
    """
    Initialize a Test Suite Generator for the selected model or baseline.
    """
    tsg_parameters = get_LLM_parameters()
    tsg_parameters["client_parameters"]["log_base_dir"] = results_dir
    tsg_parameters["execution_budget"] = execution_budget
    tsg_parameters["seed"] = seed
    tsg_parameters["interface_aliasing"]["enabled"] = alpha_renaming

    if identifier == "MOCK-LLM":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["client_parameters"]["model_type"] = "mock"
        tsg = LLMTestSuiteGenerator(parameters=tsg_parameters)

    elif identifier == "DEEPSEEK-R1-8B":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["client_parameters"].update(
            {
                "model_type": "ollama_env",
                "model": "deepseek-r1:8b",
                "base_url": "http://localhost:11434/v1",
                "temperature": 0.6,
                "top_p": 0.8,
                "top_k": 40,
                "repeat_penalty": 1.05,
                "presence_penalty": 0.1,
                "max_tokens": 4096,
                "request_timeout": 300,
                "ollama_response_format": "json_schema",
                "ollama_think": False,
                "ollama_debug_dump_raw_response": True,
            }
        )
        tsg = LLMTestSuiteGenerator(parameters=tsg_parameters)

    elif identifier == "OPENCODE-GPT-5.4-MINI":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["client_parameters"].update(
            {
                "model_type": "openai_env",
                "provider": "openai",
                "model": "gpt-5.4-mini",
                "base_url": "https://api.687786.xyz/v1",
                "api_key": os.getenv("OPENAI_API_KEY"),
                "default_headers": {"User-Agent": "STGEM/2.0"},
                "max_tokens": 25000,
                "request_timeout": 300,
            }
        )
        tsg = LLMTestSuiteGenerator(parameters=tsg_parameters)
    elif identifier == "GEMMA4-E4B":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["client_parameters"].update(
            {
                "model_type": "ollama_env",
                "model": "gemma4:e4b",
                "base_url": "http://100.88.28.11:11434/v1",
                "temperature": 0.6,
                "top_p": 0.8,
                "top_k": 20,
                "repeat_penalty": 1.1,
                "presence_penalty": 0.2,
                "max_tokens": 1024,
                "request_timeout": 600,
                "ollama_response_format": "json_schema",
                "ollama_think": False,
                "ollama_debug_dump_raw_response": True,
            }
        )
        tsg = LLMTestSuiteGenerator(parameters=tsg_parameters)
    elif identifier == "OPENAI-GPT-5-2025-08-07":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["client_parameters"].update(
            {
                "model_type": "openai_env",
                "model": "gpt-5-2025-08-07",
                "max_tokens": 25000,
            }
        )
        tsg = LLMTestSuiteGenerator(parameters=tsg_parameters)
    elif identifier == "OPENAI-GPT-5.4-2026-03-05":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["client_parameters"].update(
            {
                "model_type": "openai_env",
                "model": "gpt-5.4-2026-03-05",
                "max_tokens": 25000,
            }
        )
        tsg = LLMTestSuiteGenerator(parameters=tsg_parameters)
    elif identifier == "ANTHROPIC-SONNET-4.6":
        tsg_parameters["scheduler"]["q_min"] = 1.0
        tsg_parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
        tsg_parameters["client_parameters"].update(
            {
                "model_type": "anthropic_env",
                "model": "sonnet-4.6",
                "max_tokens": 25000,
            }
        )
        tsg = LLMTestSuiteGenerator(parameters=tsg_parameters)

    elif identifier == "STOCHASTIC-UNIFORM":
        tsg_parameters["scheduler"]["q_min"] = 0.0
        tsg_parameters["initial_weights"] = {"LLM": 0.0, "Stochastic": 1.0}
        tsg_parameters["client_parameters"]["model_type"] = "mock"
        tsg = LLMTestSuiteGenerator(parameters=tsg_parameters)

    elif identifier == "OGAN-ORIGINAL":
        network_type = "dense"
        tsg_parameters = get_OGAN_parameters(identifier="default", execution_budget=execution_budget, network_type=network_type)
        tsg_parameters["seed"] = seed
        tsg_parameters["random_search_proportion"] = 0.002
        tsg_parameters["reset_each_training"] = False
        tsg_parameters["log_base_dir"] = results_dir
        tsg = OGAN_TestSuiteGenerator(parameters=tsg_parameters)

    else:
        raise ValueError(f"Unsupported identifier: {identifier}")

    return tsg_parameters, tsg

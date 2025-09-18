import importlib
import json
import time
from typing import List
import numpy as np

from stgem import logging, SearchSpace
from stgem.testgenerator import TestGenerator
from stgem.testgenerator.llm.model import LLM_Model
from stgem.testsuitegenerator.parameters import get_LLM_parameters as get_parameters


class LLM(TestGenerator):
    """Implements the test generator for Large Language Model (LLM) based
    test generation. This generator uses LLMs to generate test inputs by
    prompting them with system information and previous test results."""

    # The default parameters will be fetched via the function get_parameters.
    default_parameters = {}

    def __init__(self,
                 models: List[LLM_Model] | LLM_Model = None,
                 parameters: dict = None,
                 model_parameters: dict = None):
        if parameters is None:
            parameters = get_parameters("default")["generator_parameters"]
        super().__init__(models, parameters)
        
        if len(self.models) > 1:
            raise NotImplementedError("The LLM generator currently supports only one model.")
        if len(self.models) == 0:
            self.models = [LLM_Model(parameters=model_parameters)]

        # Store historical test data for context
        self.test_history = []
        self.max_history_size = self.parameters.get("max_history_size", 50)
        
    def setup(self, search_space: SearchSpace = None, input_dimension: int = 0):
        if self.setup_done:
            return
        super().setup(search_space=search_space, input_dimension=input_dimension)


    def train(self, I: np.array, O: np.array, remaining: float = 1.0, **kwargs):  # noqa: E741
        """Update the LLM generator with new training data.
        
        For LLM generators, training involves updating the context/history
        rather than traditional model training.
        
        Args:
            I: Input test vectors
            O: Corresponding objective values
            remaining: Fraction of budget remaining
            **kwargs: Additional training parameters
            
        Returns:
            dict: Performance metrics
        """
        performance = {}
        time_start = time.perf_counter()
        
        # Update test history with new data
        self._update_test_history(I, O)
        
        # Currently we support only a single LLM model
        model = self.get_models()[0]
        
        logging.debug("Updating LLM context with new test data...")
        
        # Update the model's context with new training data
        try:
            model.update_context(I, O, self.test_history)
            performance["context_update_success"] = True
        except Exception as e:
            logging.warning(f"Failed to update LLM context: {e}")
            performance["context_update_success"] = False
            performance["error"] = str(e)
        
        performance["training_time"] = time.perf_counter() - time_start
        performance["history_size"] = len(self.test_history)
        
        return performance

    def generate_next_normalized(self, remaining=1.0):
        """Generate the next test case using the LLM.
        
        Args:
            remaining: Fraction of budget remaining
            
        Returns:
            tuple: (test_vector, estimated_objective, performance_metrics)
        """
        # Currently we support only a single LLM model
        model = self.get_models()[0]

        try:
            # Generate test using LLM
            candidate_test, estimated_objective, performance = model.generate_test(
                search_space=self.search_space,
                test_history=self.test_history,
                remaining=remaining
            )
        except Exception as e:
            raise RuntimeError(f"LLM test generation failed: {e}") from e

        # Ensure the generated test is properly shaped and normalized
        if candidate_test.ndim == 1:
            candidate_test = candidate_test.reshape(-1)
        else:
            candidate_test = candidate_test.flatten()

        return candidate_test, estimated_objective, performance

    def _update_test_history(self, I: np.array, O: np.array):
        """Update the test history with new test data.
        
        Args:
            I: Input test vectors
            O: Corresponding objective values
        """
        # Add new tests to history
        for i in range(len(I)):
            test_entry = {
                "input": I[i].tolist(),
                "objective": float(O[i]) if len(O.shape) == 1 else O[i].tolist(),
                "timestamp": time.time()
            }
            self.test_history.append(test_entry)
        
        # Keep only the most recent tests if history is too large
        if len(self.test_history) > self.max_history_size:
            # Remove oldest entries
            excess = len(self.test_history) - self.max_history_size
            self.test_history = self.test_history[excess:]
            
    def get_system_prompt_context(self) -> str:
        """Generate a system prompt context based on the search space and history.
        
        Returns:
            str: System prompt context for the LLM
        """
        context = []
        context.append("You are an expert test case generator for cyber-physical systems.")
        context.append("Your task is to generate test inputs that explore the system behavior effectively.")
        
        if self.search_space:
            context.append(f"\nSearch Space Information:")
            context.append(f"- Input dimension: {self.search_space.input_dimension}")
            
            # Add search space bounds information if available
            if hasattr(self.search_space, 'input_vector') and self.search_space.input_vector:
                bounds_info = []
                for i, feature in enumerate(self.search_space.input_vector.flatten_to_list()):
                    if hasattr(feature, 'bounds'):
                        bounds_info.append(f"  - Input {i}: bounds {feature.bounds}")
                if bounds_info:
                    context.append("- Input bounds:")
                    context.extend(bounds_info)
        
        if self.test_history:
            context.append(f"\nTest History (last {len(self.test_history)} tests):")
            # Add summary of recent tests
            recent_tests = self.test_history[-5:] if len(self.test_history) >= 5 else self.test_history
            for i, test in enumerate(recent_tests):
                context.append(f"  - Test {i+1}: input={test['input']}, objective={test['objective']}")
        
        return "\n".join(context)

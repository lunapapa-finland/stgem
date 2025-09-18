import json
import time
import numpy as np
from typing import Dict, List, Any, Optional, Tuple

from stgem import SearchSpace, logging
from stgem.testgenerator.model import Model
from stgem.testsuitegenerator.parameters import get_LLM_parameters as get_parameters


class LLM_Model(Model):
    """Model class for LLM-based test generation.
    
    This class handles the interaction with Large Language Models for generating
    test cases. It manages the prompts, API calls, and response parsing.
    """
    
    # The default parameters will be fetched via the function get_parameters.
    default_parameters = {}

    def __init__(self, parameters: dict = None):
        if parameters is None:
            parameters = get_parameters("default")["model_parameters"]
        super().__init__(parameters)
        
        # LLM client will be initialized during setup
        self.client = None
        self.model_name = None
        self.system_prompt = ""
        self.context_window = self.parameters.get("context_window", 4000)
        self.max_tokens = self.parameters.get("max_tokens", 500)
        self.temperature = self.parameters.get("temperature", 0.7)
        
    def setup(self, search_space: SearchSpace):
        """Setup the LLM model with the given search space."""
        super().setup(search_space)
        
        # Initialize the LLM client
        self._initialize_llm_client()
        
        # Setup system prompt
        self._setup_system_prompt()
        
    def _initialize_llm_client(self):
        """Initialize the appropriate LLM client based on configuration."""
        try:
            from stgem.testgenerator.llm.client import get_llm_client
            self.client = get_llm_client(
                provider=self.parameters.get("provider", "openai"),
                model_name=self.parameters.get("model_name", "gpt-4"),
                api_key=self.parameters.get("api_key"),
                **self.parameters.get("client_kwargs", {})
            )
            self.model_name = self.parameters.get("model_name", "gpt-4")
            logging.info(f"Initialized LLM client: {self.parameters.get('provider', 'openai')}/{self.model_name}")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize LLM client: {e}") from e
            
    def _setup_system_prompt(self):
        """Setup the base system prompt for test generation."""
        self.system_prompt = self._create_system_prompt()
        
    def _create_system_prompt(self) -> str:
        """Create a comprehensive system prompt for test generation."""
        prompt_parts = [
            "You are an expert test case generator for cyber-physical systems.",
            "Your task is to generate test inputs that thoroughly explore the system's behavior.",
            "",
            "Guidelines:",
            "1. Generate test inputs as numerical arrays that match the required input dimension",
            "2. Consider the search space bounds and constraints carefully",
            "3. Use previous test results to guide your generation strategy",
            "4. Focus on generating diverse and potentially critical test cases",
            "5. Return ONLY valid JSON in the specified format",
            "",
        ]
        
        # Add search space information
        if self.search_space:
            prompt_parts.append(f"Search Space Information:")
            prompt_parts.append(f"- Input dimension: {self.search_space.input_dimension}")

            print(self.search_space.input_vector)
            print(self.search_space.input_vector.ranges)
            print(self.search_space.input_vector.names)
            print(self.search_space.input_vector.dimension)

            # Add bounds information if available
            if hasattr(self.search_space, 'input_vector') and self.search_space.input_vector:
                bounds_info = []
                for i, feature in enumerate(self.search_space.input_vector.flatten_to_list()):
                    if hasattr(feature, 'bounds') and feature.bounds:
                        bounds_info.append(f"  - Input {i}: range [{feature.bounds[0]}, {feature.bounds[1]}]")
                    elif hasattr(feature, 'get_bounds'):
                        try:
                            bounds = feature.get_bounds()
                            if bounds:
                                bounds_info.append(f"  - Input {i}: range [{bounds[0]}, {bounds[1]}]")
                        except:
                            pass
                            
                if bounds_info:
                    prompt_parts.append("Input constraints:")
                    prompt_parts.extend(bounds_info)
            prompt_parts.append("")
        
        # Add response format specification
        prompt_parts.extend([
            "Response Format:",
            "Always respond with valid JSON in this exact format:",
            "{",
            '  "test_input": [numerical_array_matching_input_dimension],',
            '  "reasoning": "brief explanation of why this test case was chosen",',
            '  "estimated_objective": numerical_value_or_null',
            "}",
            "",
            "Example response:",
            "{",
            '  "test_input": [0.5, -0.2, 1.0],',
            '  "reasoning": "Testing boundary condition with mixed positive/negative values",',
            '  "estimated_objective": 0.3',
            "}"
        ])
        
        return "\n".join(prompt_parts)

    def generate_test(self, 
                     search_space: SearchSpace,
                     test_history: List[Dict] = None,
                     remaining: float = 1.0) -> Tuple[np.ndarray, float, Dict]:
        """Generate a test case using the LLM.
        
        Args:
            search_space: The search space for test generation
            test_history: Historical test data for context
            remaining: Fraction of budget remaining
            
        Returns:
            tuple: (generated_test_vector, estimated_objective, performance_metrics)
        """
        performance = {"generation_start_time": time.time()}
        
        try:
            # Create the user prompt with context
            user_prompt = self._create_user_prompt(test_history, remaining)
            
            # Generate response from LLM
            response = self._call_llm(user_prompt)
            performance["llm_call_time"] = time.time() - performance["generation_start_time"]
            
            # Parse the response
            test_vector, estimated_objective = self._parse_response(response, search_space)
            
            performance["success"] = True
            performance["response_length"] = len(response)
            performance["total_time"] = time.time() - performance["generation_start_time"]
            
            return test_vector, estimated_objective, performance
            
        except Exception as e:
            performance["success"] = False
            performance["error"] = str(e)
            performance["total_time"] = time.time() - performance["generation_start_time"]
            
            # Fallback to random generation
            logging.warning(f"LLM generation failed, falling back to random: {e}")
            test_vector = self._generate_random_fallback(search_space)
            return test_vector, 0.0, performance

    def _create_user_prompt(self, test_history: List[Dict] = None, remaining: float = 1.0) -> str:
        """Create a user prompt with context for test generation."""
        prompt_parts = []
        
        # Add context about remaining budget
        if remaining < 1.0:
            prompt_parts.append(f"Remaining test budget: {remaining:.1%}")
            if remaining < 0.1:
                prompt_parts.append("Focus on high-impact test cases as budget is very low.")
            elif remaining < 0.5:
                prompt_parts.append("Focus on promising areas based on previous results.")
        
        # Add test history context
        if test_history:
            prompt_parts.append(f"\nRecent test history ({len(test_history)} tests):")
            
            # Include recent tests with their objectives
            recent_count = min(10, len(test_history))  # Last 10 tests
            for i, test in enumerate(test_history[-recent_count:]):
                obj_str = f"{test['objective']:.4f}" if isinstance(test['objective'], (int, float)) else str(test['objective'])
                prompt_parts.append(f"  Test {i+1}: {test['input']} → objective: {obj_str}")
                
            # Add statistics about the test history
            objectives = [t['objective'] for t in test_history if isinstance(t['objective'], (int, float))]
            if objectives:
                best_obj = min(objectives)
                avg_obj = np.mean(objectives)
                prompt_parts.append(f"\nHistory statistics:")
                prompt_parts.append(f"  Best objective so far: {best_obj:.4f}")
                prompt_parts.append(f"  Average objective: {avg_obj:.4f}")
        else:
            prompt_parts.append("\nThis is the first test case - explore the space systematically.")
        
        prompt_parts.append("\nGenerate a new test case that explores the system effectively.")
        prompt_parts.append("Consider the search space constraints and previous results to guide your choice.")
        
        return "\n".join(prompt_parts)

    def _call_llm(self, user_prompt: str) -> str:
        """Make an API call to the LLM service."""
        if not self.client:
            raise RuntimeError("LLM client not initialized")
            
        try:
            response = self.client.generate(
                system_prompt=self.system_prompt,
                user_prompt=user_prompt,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            return response
        except Exception as e:
            raise RuntimeError(f"LLM API call failed: {e}") from e

    def _parse_response(self, response: str, search_space: SearchSpace) -> Tuple[np.ndarray, float]:
        """Parse the LLM response to extract test vector and estimated objective."""
        try:
            # Try to extract JSON from the response
            response = response.strip()
            
            # Handle cases where response might be wrapped in markdown code blocks
            if response.startswith("```json"):
                response = response[7:]
            if response.endswith("```"):
                response = response[:-3]
            response = response.strip()
            
            # Parse JSON
            parsed = json.loads(response)
            
            # Extract test input
            if "test_input" not in parsed:
                raise ValueError("Response missing 'test_input' field")
                
            test_input = np.array(parsed["test_input"], dtype=np.float64)
            
            # Validate dimensions
            if test_input.shape[0] != search_space.input_dimension:
                raise ValueError(f"Test input dimension {test_input.shape[0]} doesn't match expected {search_space.input_dimension}")
            
            # Extract estimated objective
            estimated_objective = parsed.get("estimated_objective", 0.0)
            if estimated_objective is None:
                estimated_objective = 0.0
            else:
                estimated_objective = float(estimated_objective)
            
            # Normalize test input to [-1, 1] range if needed
            test_input = self._normalize_test_input(test_input, search_space)
            
            return test_input, estimated_objective
            
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            raise ValueError(f"Failed to parse LLM response: {e}\nResponse: {response[:500]}...") from e

    def _normalize_test_input(self, test_input: np.ndarray, search_space: SearchSpace) -> np.ndarray:
        """Normalize test input to the expected range [-1, 1]."""
        # For now, assume the input is already in the correct range
        # In practice, you might need to apply search space specific normalization
        return np.clip(test_input, -1.0, 1.0)

    def _generate_random_fallback(self, search_space: SearchSpace) -> np.ndarray:
        """Generate a random test case as fallback when LLM fails."""
        return np.random.uniform(-1.0, 1.0, size=search_space.input_dimension)

    def update_context(self, I: np.array, O: np.array, test_history: List[Dict]):
        """Update the model context with new training data.
        
        Args:
            I: New input test vectors
            O: Corresponding objective values
            test_history: Updated test history
        """
        # For LLM models, context update might involve:
        # 1. Updating system prompt with new statistics
        # 2. Adjusting generation parameters based on performance
        # 3. Caching successful prompt patterns
        
        logging.debug(f"Updated LLM context with {len(I)} new tests. Total history: {len(test_history)}")
        
        # Optionally adjust temperature based on search progress
        if len(test_history) > 10:
            # Reduce temperature as we get more data to make generation more focused
            recent_objectives = [t['objective'] for t in test_history[-10:] 
                               if isinstance(t['objective'], (int, float))]
            if recent_objectives:
                obj_std = np.std(recent_objectives)
                # Higher variance suggests exploration is still needed
                if obj_std > 0.1:
                    self.temperature = max(0.3, self.temperature * 0.95)
                else:
                    self.temperature = min(1.0, self.temperature * 1.05)

    def predict_objective(self, test: np.ndarray) -> np.ndarray:
        """Predict objective function value for given tests.
        
        For LLM models, this could involve asking the LLM to estimate
        the objective value, but for now we return a neutral value.
        
        Args:
            test: Array of shape (N, input_dimension)
            
        Returns:
            Array of shape (N, 1) with predicted objectives
        """
        if test.ndim == 1:
            return np.array([[0.0]])
        else:
            return np.zeros((test.shape[0], 1))

    def generate_test_batch(self, N: int = 1) -> np.ndarray:
        """Generate N random test cases.
        
        Args:
            N: Number of tests to generate
            
        Returns:
            Array of shape (N, input_dimension)
        """
        if not self.search_space:
            raise RuntimeError("Search space not initialized")
            
        return np.random.uniform(-1.0, 1.0, size=(N, self.search_space.input_dimension))

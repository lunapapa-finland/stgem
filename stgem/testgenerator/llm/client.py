"""
LLM Client interface for different Large Language Model providers.

This module provides a unified interface for various LLM providers like OpenAI,
Anthropic, and others. It's equivalent to OGAN's mlm.py but for LLM services.
"""

import os
import json
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import requests
import time

from stgem import logging


class LLMClient(ABC):
    """Abstract base class for LLM clients."""
    
    def __init__(self, model_name: str, api_key: Optional[str] = None, **kwargs):
        self.model_name = model_name
        self.api_key = api_key
        self.request_timeout = kwargs.get('timeout', 30)
        self.max_retries = kwargs.get('max_retries', 3)
        
    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str, 
                max_tokens: int = 500, temperature: float = 0.7) -> str:
        """Generate a response from the LLM.
        
        Args:
            system_prompt: System/instruction prompt
            user_prompt: User query prompt  
            max_tokens: Maximum tokens in response
            temperature: Sampling temperature
            
        Returns:
            Generated response text
        """
        pass


class OpenAIClient(LLMClient):
    """Client for OpenAI GPT models."""
    
    def __init__(self, model_name: str = "gpt-4", api_key: Optional[str] = None, **kwargs):
        super().__init__(model_name, api_key, **kwargs)
        
        # Get API key from environment if not provided
        if not self.api_key:
            self.api_key = os.getenv("OPENAI_API_KEY")
            
        if not self.api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY environment variable or pass api_key parameter.")
            
        self.api_url = "https://api.openai.com/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
    def generate(self, system_prompt: str, user_prompt: str, 
                max_tokens: int = 500, temperature: float = 0.7) -> str:
        """Generate response using OpenAI API."""
        
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=self.request_timeout
                )
                response.raise_for_status()
                
                result = response.json()
                return result["choices"][0]["message"]["content"]
                
            except requests.exceptions.RequestException as e:
                logging.info(f"OpenAI API request failed (attempt {attempt + 1}): {e}")
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** attempt)  # Exponential backoff
            except (KeyError, IndexError) as e:
                raise ValueError(f"Unexpected OpenAI API response format: {e}")




class MockLLMClient(LLMClient):
    """Mock LLM client for testing and development."""
    
    def __init__(self, model_name: str = "mock-llm", api_key: Optional[str] = None, **kwargs):
        super().__init__(model_name, api_key, **kwargs)
        self.response_template = kwargs.get('response_template', None)
        
    def generate(self, system_prompt: str, user_prompt: str, 
                max_tokens: int = 500, temperature: float = 0.7) -> str:
        """Generate a mock response for testing."""
        
        if self.response_template:
            return self.response_template
            
        # Extract input dimension from system prompt if possible
        input_dim = 3  # default
        if "Input dimension:" in system_prompt:
            try:
                import re
                match = re.search(r"Input dimension: (\d+)", system_prompt)
                if match:
                    input_dim = int(match.group(1))
            except:
                pass
        
        # Generate a mock response with valid JSON format
        mock_input = [round(float(x), 3) for x in (2.0 * (0.5 - 0.5) for _ in range(input_dim))]
        
        response = {
            "test_input": mock_input,
            "reasoning": "Mock test case generated for development/testing purposes",
            "estimated_objective": 0.5
        }
        
        return json.dumps(response, indent=2)




def get_llm_client(provider: str, model_name: str = None, 
                  api_key: Optional[str] = None, **kwargs) -> LLMClient:
    """Factory function to create LLM clients.
    
    Args:
        provider: LLM provider name ('openai', 'anthropic', 'local', 'mock')
        model_name: Model name (provider-specific)
        api_key: API key for the provider
        **kwargs: Additional parameters for the client
        
    Returns:
        Configured LLM client instance
        
    Raises:
        ValueError: If provider is not supported
    """
    
    provider_lower = provider.lower()
    
    if provider_lower == "openai":
        default_model = model_name or "gpt-4"
        return OpenAIClient(model_name=default_model, api_key=api_key, **kwargs)
    elif provider_lower == "mock":
        default_model = model_name or "mock-llm"
        return MockLLMClient(model_name=default_model, api_key=api_key, **kwargs)
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}. "
                        f"Supported providers: openai, anthropic, local, mock")


# Convenience aliases
GPTClient = OpenAIClient


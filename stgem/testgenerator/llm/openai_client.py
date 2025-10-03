import json
from typing import Dict, Any, Optional

from stgem.testgenerator.llm.base_client import LLMClientBase
import importlib
import os

class OpenAIClient(LLMClientBase):

    def _ensure_client(self):
        if getattr(self, "_client", None) is not None:
            return self._client
        try:
            openai_mod = importlib.import_module("openai")
            OpenAI = getattr(openai_mod, "OpenAI", None)
            if OpenAI is None:
                raise RuntimeError("Detected old openai SDK. Please install openai>=1.0.0")
        except Exception as e:
            raise RuntimeError("OpenAI SDK not available. Install with 'pip install openai>=1.0.0'.") from e

        api_key = self.parameters.get("api_key") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set. Provide via env vars.")

        base_url = self.base_url
        if base_url:
            self._client = OpenAI(api_key=api_key, base_url=base_url)
        else:
            self._client = OpenAI(api_key=api_key)
        return self._client
    def _as_dict(self, resp: Any) -> Dict[str, Any]:
        if isinstance(resp, dict):
            return resp
        if hasattr(resp, "to_dict"):
            return resp.to_dict()
        if hasattr(resp, "model_dump"):
            return resp.model_dump()
        if hasattr(resp, "model_dump_json"):
            return json.loads(resp.model_dump_json())
        raise TypeError(f"Unsupported response type: {type(resp).__name__}")

    def _extract_text(self, resp: Any) -> Optional[str]:
        # Responses SDK convenience
        if hasattr(resp, "output_text"):
            txt = getattr(resp, "output_text")
            if isinstance(txt, str) and txt.strip():
                return txt

        data = self._as_dict(resp)
        try:
            parts = []
            for item in data.get("output", []) or []:
                for c in item.get("content", []) or []:
                    # Some SDKs use 'text', others 'value'
                    t = c.get("text") or c.get("value")
                    if isinstance(t, str):
                        parts.append(t)
            if parts:
                return "".join(parts)
        except Exception:
            pass

        # Legacy chat.completions
        try:
            return data["choices"][0]["message"]["content"]
        except Exception:
            return None
    def _extract_response_data(self, resp) -> Dict[str, Any]:
        text = self._extract_text(resp)  # <-- fixed
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Failed to extract text from OpenAI response.")

        data = self._as_dict(resp)
        metadata = {
            "id": data.get("id", ""),
            "object": data.get("object", ""),
            "created": data.get("created", ""),
            "instruction": data.get("instruction", ""),
            "previous_response_id": data.get("previous_response_id", ""),
            "model": data.get("model", ""),
            "status": data.get("status", ""),
            "usage": data.get("usage", {}),
            "temperature": data.get("temperature"),
            "top_p": data.get("top_p"),
            "tool_choice": data.get("tool_choice"),
        }
        return {"text": text, "metadata": metadata}

    def _add_response_format(self, kwargs: Dict[str, Any], dimension: int):
        schema = {
            "name": "next_candidate",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "input": {"type": "array", "items": {"type": "number"},
                            "minItems": dimension, "maxItems": dimension},
                    "est_r": {"type": "number"},
                    "reason": {"type": "string"}
                },
                "required": ["input","est_r","reason"]
            }
        }
        kwargs["response_format"] = {"type": "json_schema", "json_schema": schema}
        return kwargs

    
    def send_request(self, prompt: str, context: Dict[str, Any] | None = None) -> str:
        client = self._ensure_client()
        if context is None:
            raise ValueError("Context must be provided.")

        prompt_type = "training" if context.get("is_training") is True else "generation"


        max_output_tokens =  self.max_output_tokens

        if getattr(self, "model", None) is not None:
            model_name = self.model
        else:
            raise ValueError("Model name must be specified in parameters.")
        REASONING_PREFIXES = ("gpt-5", "o1", "o3")
        is_reasoning = any(model_name.startswith(p) for p in REASONING_PREFIXES)

        # check OPENAI API https://platform.openai.com/docs/api-reference/responses
        kwargs: Dict[str, Any] = {
            "model": model_name,
            "input": prompt,
            "max_output_tokens": max_output_tokens,
            "prompt_cache_key": self.run_id,
        }

        if is_reasoning:
            kwargs["reasoning"] = self.reasoning
        elif getattr(self, "llm_temperature", None) is not None:
            try:
                kwargs["temperature"] = float(self.llm_temperature)
            except (TypeError, ValueError):
                pass

        # Only enforce schema for generate_next (strict, known fields)
        # This is disabled for now, as it seems to cause issues with some models
        # if not context.get("is_training"):
        #     dimension = context.get("dimension")
        #     if isinstance(dimension, int) and dimension > 0:
        #         kwargs = self._add_response_format(kwargs, dimension)


        try:
            resp = client.responses.create(**kwargs)
            response_data = self._extract_response_data(resp)
            content = response_data["text"]
            context.update(response_data["metadata"])
        except Exception as e:
            context["error"] = f"{type(e).__name__}: {e}"
            self._log_interaction(prompt_type, prompt, context["error"], context)
            raise RuntimeError(f"OpenAI API request failed: {type(e).__name__}: {e}")
        
            # Fallback: current disabled
            # msg = str(e)
            # retry = False
            # for p in ("temperature", "top_p", "presence_penalty", "frequency_penalty", "stop"):
            #     if f"Unsupported parameter: '{p}'" in msg or f"'{p}' is not supported" in msg:
            #         kwargs.pop(p, None)
            #         retry = True

            # if retry:
            #     try:
            #         resp = client.responses.create(**kwargs)
            #         response_data = self._extract_response_data(resp)
            #         content = response_data["text"]
            #         context.update(response_data["metadata"])
            #     except Exception as e2:
            #         content = f"API_ERROR: {type(e2).__name__}: {e2}"
            #         context["error"] = content
            # else:
            #     content = f"API_ERROR: {type(e).__name__}: {e}"
            #     context["error"] = content

        self._log_interaction(prompt_type, prompt, content, context)
        return content

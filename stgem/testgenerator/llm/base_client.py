import json
import os
import time
from typing import Dict, Any
import uuid
import random   

from stgem.util import merge_dictionary
from stgem.testgenerator.llm.promptbuilder import PromptBuilder
from stgem.testsuitegenerator.parameters import get_LLM_parameters as get_parameters
import re

class LLMClientBase:
    """Base interface for LLM clients.

    Provides common setup, logging, and parsing helpers. Subclasses must
    implement send_request().
    """

    default_parameters: Dict[str, Any] = {}

    def __init__(self, parameters: dict | None = None):
        if parameters is None:
            parameters = get_parameters("default")["client_parameters"]
        self.parameters = merge_dictionary(parameters, self.default_parameters)
        self.prompt_builder: PromptBuilder | None = None
        self._interaction_id = 0
        self.inputs = None
        self.outputs = None
        self.test_rng = random.Random(999)

    def __str__(self):
        return f"{self.__class__.__name__}(type={self.parameters.get('model_type')}_{self.parameters.get('model')})"

    def setup(self, prompt_builder: PromptBuilder | None = None, input_features: Dict[str, Any] = None, output_features: Dict[str, Any] = None):
        self.inputs = input_features
        self.outputs = output_features
        self.prompt_builder = prompt_builder
        self._interaction_id = 0
        # Resolve per-run logging path using UUID and optional user-provided base
        run_id = self.parameters.get("run_id") or str(uuid.uuid4())
        self.parameters["run_id"] = run_id
        base_path = self.parameters.get("log_base_dir") or "./"
        # Use new naming: interaction_log_filename
        filename = self.parameters.get("interaction_log_filename") or self.parameters.get("log_filename") or "llm_interactions.jsonl"
        # Compose path: base/run_id/filename when use_uuid_subdir is True; else substitute {run_id}
        use_subdir = bool(self.parameters.get("use_uuid_subdir", True))
        if use_subdir:
            log_dir = os.path.join(base_path, run_id)
            log_path = os.path.join(log_dir, filename)
        else:
            # Allow templating in filename like llm_interactions_{run_id}.jsonl
            log_dir = base_path
            log_path = os.path.join(base_path, filename.format(run_id=run_id))
        self.parameters["log_jsonl_path"] = log_path
        # Resolve companion versioning log paths using same directory
        strat_fn = self.parameters.get("strategy_version_log_filename", self.parameters.get("strategy_version_filename", "llm_strategy_versions.jsonl"))
        pol_fn = self.parameters.get("policy_version_log_filename", self.parameters.get("policy_version_filename", "llm_policy_versions.jsonl"))
        # Standardize to full-path keys for downstream consumers
        self.parameters["strategy_version_log_full_path"] = os.path.join(log_dir, strat_fn)
        self.parameters["policy_version_log_full_path"] = os.path.join(log_dir, pol_fn)
        # Ensure the directory exists so writers in generators won't fail
        try:
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir, exist_ok=True)
        except Exception:
            pass

        # Propagate logging context to prompt builder for runtime history assembly
        try:
            if self.prompt_builder is not None:
                if hasattr(self.prompt_builder, "set_logging_context"):
                    self.prompt_builder.set_logging_context(
                        run_id=run_id,
                        log_jsonl_path=log_path,
                        strategy_log_path=self.parameters.get("strategy_version_log_full_path"),
                        policy_log_path=self.parameters.get("policy_version_log_full_path"),
                    )
                else:
                    # As a fallback, inject into prompt builder parameters
                    self.prompt_builder.parameters["run_id"] = run_id
                    self.prompt_builder.parameters["log_jsonl_path"] = log_path
                    self.prompt_builder.parameters["strategy_version_log_full_path"] = self.parameters.get("strategy_version_log_full_path")
                    self.prompt_builder.parameters["policy_version_log_full_path"] = self.parameters.get("policy_version_log_full_path")
        except Exception:
            pass
    @staticmethod
    def _sanitize_model_json(s: str) -> str:
        s = s.strip()

        # 1) Strip triple backtick fences if present
        if s.startswith("```"):
            # remove leading ```... and trailing ```
            s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
            s = re.sub(r"\s*```$", "", s)

        # 2) Keep only the outermost {...} block if there’s chatter around it
        start, end = s.find("{"), s.rfind("}")
        if start != -1 and end != -1 and end > start:
            s = s[start:end+1]

        # 3) Fix invalid backslash escapes: \X where X not in valid JSON escapes
        # (valid set: " \ / b f n r t u)
        s = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', s)

        return s

    # Subclasses must implement
    def send_request(self, prompt: str, context: Dict[str, Any] | None = None) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    # Common helpers
    def parse_search_strategy_response(self, response: str) -> dict:
        # Prefer a JSON object with keys like strategy1, strategy2
        try:
            obj = json.loads(self._sanitize_model_json(response))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            raise ValueError("Failed to parse search strategy response: invalid JSON.")
        except Exception:
            raise ValueError("Failed to parse search strategy response.")
     

    def parse_generation_next_response(self, response: str) -> dict:

        try:
            obj = json.loads(self._sanitize_model_json(response))
            if isinstance(obj, dict):
                expected_keys = {"input", "est_r", "lineage_step", "reason"}
                if set(obj.keys()) != expected_keys:
                    raise ValueError(
                        "Response JSON must contain exactly the keys: 'input', 'est_r', 'lineage_step', and 'reason'."
                    )
                else:
                    return obj
            else:
                raise ValueError("Response JSON must be a dictionary.")
        except json.JSONDecodeError:
            raise ValueError("Failed to parse generation next response: invalid JSON.")
        except Exception:
            raise ValueError("Failed to parse generation next response.")


    def _log_interaction(self, prompt_type: str, prompt: str, response: str, context: Dict[str, Any] | None = None):
        path = self.parameters.get("log_jsonl_path")
        try:
            # Ensure directory exists
            dname = os.path.dirname(path)
            if dname and not os.path.exists(dname):
                os.makedirs(dname, exist_ok=True)
            self._interaction_id += 1
            record = {
                "ts": time.time(),
                "run_id": self.parameters.get("run_id"),
                "id": self._interaction_id,
                "model_type": self.parameters.get("model_type"),
                "model": self.parameters.get("model"),
                "effort": self.parameters.get("generating_reasoning", {}).get("effort", None),
                "prompt_type": prompt_type,
                "prompt": prompt,
                "response": response,
            }
            if context:
                record["context"] = context
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def __getattr__(self, name):
        if name in self.__dict__:
            return self.__dict__.get(name)
        elif "parameters" in self.__dict__ and name in self.parameters:
            return self.parameters.get(name)
        else:
            raise AttributeError(name)

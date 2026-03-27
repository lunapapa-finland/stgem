"""Common helpers for LLM client implementations."""

from __future__ import annotations

import json
import random
import re
import time
import uuid
from pathlib import Path
from typing import Any

from stgem.testgenerator.llm.promptbuilder import PromptBuilder
from stgem.testsuitegenerator.parameters import get_LLM_parameters as get_parameters
from stgem.util import merge_dictionary

class LLMClientBase:
    """Base interface for LLM clients.

    Provides common setup, logging, and parsing helpers. Subclasses must
    implement send_request().
    """

    default_parameters: dict[str, Any] = {}

    def __init__(self, parameters: dict | None = None) -> None:
        if parameters is None:
            parameters = get_parameters("default")["client_parameters"]
        self.parameters = merge_dictionary(parameters, self.default_parameters)
        self.prompt_builder: PromptBuilder | None = None
        self._interaction_id = 0
        self.inputs: dict[str, Any] | None = None
        self.outputs: dict[str, Any] | None = None
        self.test_rng = random.Random(999)

    def __str__(self) -> str:
        model_type = self.parameters.get("model_type")
        model_name = self.parameters.get("model")
        return f"{self.__class__.__name__}(type={model_type}_{model_name})"

    def setup(
        self,
        prompt_builder: PromptBuilder | None = None,
        input_features: dict[str, Any] | None = None,
        output_features: dict[str, Any] | None = None,
    ) -> None:
        self.prompt_builder = prompt_builder
        self.inputs = input_features or {}
        self.outputs = output_features or {}
        self._interaction_id = 0

        # Allow deterministic sampling by honoring a configured seed; fall back to a stable default.
        seed = int(self.parameters.get("seed", 999))
        self.test_rng = random.Random(seed)

        run_id = self.parameters.get("run_id") or str(uuid.uuid4())
        self.parameters["run_id"] = run_id

        log_path, log_dir = self._compute_log_paths(run_id)
        self.parameters["log_jsonl_path"] = str(log_path)

        try:
            log_dir.mkdir(parents=True, exist_ok=True)
        except Exception:  # pylint: disable=broad-except
            pass

        self._propagate_logging_context(run_id, str(log_path))

    def _compute_log_paths(self, run_id: str) -> tuple[Path, Path]:
        """Derive per-run logging destinations for interaction and metadata dumps."""

        base_dir_value = self.parameters.get("log_base_dir") or "./"
        base_dir = Path(base_dir_value)

        filename_template = (
            self.parameters.get("interaction_log_filename")
            or self.parameters.get("log_filename")
            or "llm_interactions.jsonl"
        )

        use_subdir = bool(self.parameters.get("use_uuid_subdir", True))
        log_dir = base_dir / run_id if use_subdir else base_dir

        formatted_filename = filename_template
        if not use_subdir:
            try:
                formatted_filename = filename_template.format(run_id=run_id)
            except (KeyError, IndexError, ValueError):  # pragma: no cover - lenient fallback
                formatted_filename = filename_template

        filename_path = Path(formatted_filename)
        if filename_path.is_absolute():
            log_path = filename_path
            log_dir = filename_path.parent
        else:
            log_path = log_dir / filename_path

        return log_path, log_dir

    def _propagate_logging_context(self, run_id: str, log_jsonl_path: str) -> None:
        builder = self.prompt_builder
        if builder is None:
            return

        try:
            if hasattr(builder, "set_logging_context"):
                builder.set_logging_context(
                    run_id=run_id,
                    log_jsonl_path=log_jsonl_path,
                )
            elif hasattr(builder, "parameters") and builder.parameters is not None:
                builder.parameters["run_id"] = run_id
                builder.parameters["log_jsonl_path"] = log_jsonl_path
        except Exception:  # pylint: disable=broad-except
            pass

    @staticmethod
    def _sanitize_model_json(payload: str) -> str:
        """Return *payload* with markdown fences removed and escapes normalised."""

        stripped = payload.strip()

        if stripped.startswith("```"):
            stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
            stripped = re.sub(r"\s*```$", "", stripped)

        start, end = stripped.find("{"), stripped.rfind("}")
        if start != -1 and end != -1 and end > start:
            stripped = stripped[start : end + 1]

        return re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', stripped)

    # Subclasses must implement
    def send_request(self, prompt: str, context: dict[str, Any] | None = None) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    # Common helpers
    def parse_generation_next_response(self, response: str) -> dict:
        """Parse the generation-mode JSON payload produced by the LLM."""

        try:
            obj = json.loads(self._sanitize_model_json(response))
        except json.JSONDecodeError as exc:
            raise ValueError("Failed to parse generation next response: invalid JSON.") from exc
        except Exception as exc:
            raise ValueError("Failed to parse generation next response.") from exc

        if not isinstance(obj, dict):
            raise ValueError("Response JSON must be a dictionary.")

        expected_keys = {"input", "est_r", "lineage_step", "reason"}
        if set(obj.keys()) != expected_keys:
            raise ValueError(
                "Response JSON must contain exactly the keys: 'input', 'est_r', 'lineage_step', and 'reason'."
            )

        return obj


    def _log_interaction(
        self,
        prompt_type: str,
        prompt: str,
        response: Any,
        context: dict[str, Any] | None = None,
    ) -> None:
        log_path_value = self.parameters.get("log_jsonl_path")
        if not log_path_value:
            return

        log_path = Path(log_path_value)
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._interaction_id += 1
            response_model = (context or {}).get("response_model") if context else None
            response_effort = (context or {}).get("response_effort") if context else None

            record = {
                "ts": time.time(),
                "run_id": self.parameters.get("run_id"),
                "id": self._interaction_id,
                "model_type": self.parameters.get("model_type"),
                "model": response_model or self.parameters.get("model"),
                "effort": response_effort
                or self.parameters.get("effort")
                or self.parameters.get("generating_reasoning", {}).get("effort"),
                "prompt_type": prompt_type,
                "prompt": prompt,
                "response": response,
            }
            if context:
                record["context"] = context
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False))
                handle.write("\n")
        except Exception:  # pylint: disable=broad-except
            pass

    def __getattr__(self, name):
        if name in self.__dict__:
            return self.__dict__.get(name)
        elif "parameters" in self.__dict__ and name in self.parameters:
            return self.parameters.get(name)
        else:
            raise AttributeError(name)

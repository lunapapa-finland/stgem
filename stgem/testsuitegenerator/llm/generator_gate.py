"""Shared validation gate for generator outputs before SUT execution."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Sequence, Set, Tuple, TYPE_CHECKING

from stgem.features import FeatureVector

from .react_types import ReActCandidate, ReActSearchTree

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .tsg_react import LLM_TestSuiteGenerator_React

ROOT_PARENT_ID = "0"
GENERATOR_NAMES = {"UNIFORM", "LLM"}


class GeneratorValidationError(RuntimeError):
    """Raised when generator outputs cannot be sanitized within retry budget."""


@dataclass
class GeneratorGate:
    """Validates and retries generator outputs before SUT execution."""

    max_retries: int = 3
    validation_callback: Callable[[Dict[str, Any]], None] | None = None

    def obtain_candidates(
        self,
        *,
        generator_name: str,
        invoke: Callable[[Mapping[str, Any] | None], Any],
        driver: "LLM_TestSuiteGenerator_React",
        tree: ReActSearchTree,
        step_index: int,
    ) -> Sequence[ReActCandidate]:
        name = generator_name.upper()
        if name not in GENERATOR_NAMES:
            raise ValueError(f"Unsupported generator '{generator_name}' for generator gate")
        errors: List[str] = []
        attempts = max(1, int(self.max_retries))
        for attempt in range(1, attempts + 1):
            feedback = self._format_feedback(errors, attempt)
            raw_payload = invoke(feedback)
            candidates, error = self._sanitize_candidates(
                raw_payload,
                driver=driver,
                tree=tree,
                generator_name=name,
            )
            if error is None:
                return candidates
            errors.append(error)
            self._emit_event(
                stage=name.lower(),
                error=error,
                step_index=step_index,
                attempt=attempt,
            )
        detail = errors[-1] if errors else "unknown generator failure"
        raise GeneratorValidationError(
            f"{generator_name} generator failed validation after {attempts} attempt(s): {detail}"
        )

    def _sanitize_candidates(
        self,
        raw_payload: Any,
        *,
        driver: "LLM_TestSuiteGenerator_React",
        tree: ReActSearchTree,
        generator_name: str,
    ) -> Tuple[Sequence[ReActCandidate] | None, str | None]:
        normalized, error = self._normalize_payload(raw_payload)
        if error is not None:
            return None, error
        if not normalized:
            return None, "Generator did not return any candidates"
        history_signatures = self._history_signatures(tree)
        batch_signatures: Set[str] = set()
        sanitized: List[ReActCandidate] = []
        for idx, entry in enumerate(normalized):
            candidate, signature, error_message = self._build_candidate(
                entry,
                idx=idx,
                driver=driver,
                tree=tree,
            )
            if error_message is not None:
                return None, error_message
            if signature in history_signatures:
                return None, f"Candidate {idx} duplicates a previously executed input"
            if signature in batch_signatures:
                return None, f"Candidate {idx} duplicates another candidate in this batch"
            batch_signatures.add(signature)
            sanitized.append(candidate)
        return sanitized, None

    def _normalize_payload(
        self,
        payload: Any,
    ) -> Tuple[List[Mapping[str, Any]], str | None]:
        if isinstance(payload, Mapping):
            candidates = payload.get("candidates")
            if isinstance(candidates, Sequence) and not isinstance(candidates, (str, bytes)):
                normalized = [entry for entry in candidates if isinstance(entry, Mapping)]
                if normalized:
                    return normalized, None
                return [], "Acting payload did not contain valid candidates"
            return [], "Acting payload must contain a 'candidates' list"
        if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
            normalized = [entry for entry in payload if isinstance(entry, Mapping)]
            if not normalized:
                return [], "Acting response must be a list of candidate objects"
            return normalized, None
        return [], "Acting response must be a list or mapping containing candidates"

    def _build_candidate(
        self,
        entry: Mapping[str, Any],
        *,
        idx: int,
        driver: "LLM_TestSuiteGenerator_React",
        tree: ReActSearchTree,
    ) -> Tuple[ReActCandidate | None, str | None, str | None]:
        parent_token_result = self._resolve_parent(entry.get("parent_id"), tree, idx)
        if isinstance(parent_token_result, tuple):
            return None, None, parent_token_result[1]
        parent_token = parent_token_result
        input_payload = entry.get("input_parameters")
        if input_payload is None:
            return None, None, f"Candidate {idx} is missing input_parameters"
        if not isinstance(input_payload, (Mapping, FeatureVector)):
            return None, None, f"Candidate {idx} input_parameters must be a mapping or FeatureVector"
        comment_raw = entry.get("comment")
        if not isinstance(comment_raw, str) or not comment_raw.strip():
            return None, None, f"Candidate {idx} must include a non-empty comment explaining the change"
        candidate = ReActCandidate(
            parent_id=parent_token,
            input_parameters=input_payload if isinstance(input_payload, FeatureVector) else dict(input_payload),
            comment=comment_raw.strip(),
        )
        try:
            fv = driver.prepare_candidate_vector(candidate)
        except Exception as exc:  # pylint: disable=broad-except
            return None, None, f"Candidate {idx} inputs invalid: {exc}"
        signature = self._feature_vector_signature(fv)
        return candidate, signature, None

    def _resolve_parent(
        self,
        raw_parent: Any,
        tree: ReActSearchTree,
        idx: int,
    ) -> str | Tuple[None, str]:
        if raw_parent in (None, "", 0, "0"):
            return ROOT_PARENT_ID
        parent_id = str(raw_parent)
        try:
            tree.get(parent_id)
        except KeyError:
            return None, f"Candidate {idx} parent_id '{parent_id}' does not exist in the search tree"
        return parent_id

    def _history_signatures(self, tree: ReActSearchTree) -> Set[str]:
        signatures: Set[str] = set()
        for node in tree.values():
            payload = getattr(node, "payload", None)
            if not isinstance(payload, Mapping):
                continue
            inputs = payload.get("input")
            if inputs is None:
                continue
            normalized = self._normalize_value(inputs)
            try:
                signature = json.dumps(normalized, sort_keys=True, default=str)
            except TypeError:
                signature = repr(normalized)
            signatures.add(signature)
        return signatures

    def _feature_vector_signature(self, fv: FeatureVector | Any) -> str:
        if isinstance(fv, FeatureVector):
            content = fv.to_dict()
        elif hasattr(fv, "to_dict") and callable(getattr(fv, "to_dict")):
            content = fv.to_dict()
        else:
            content = fv
        normalized = self._normalize_value(content)
        try:
            return json.dumps(normalized, sort_keys=True, default=str)
        except TypeError:
            return repr(normalized)

    def _normalize_value(self, value: Any) -> Any:
        if isinstance(value, FeatureVector):
            return self._normalize_value(value.to_dict())
        if isinstance(value, Mapping):
            return {str(key): self._normalize_value(val) for key, val in value.items()}
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return [self._normalize_value(item) for item in value]
        return value

    def _format_feedback(self, errors: Sequence[str], attempt: int) -> Mapping[str, Any] | None:
        if not errors:
            return None
        return {
            "validation_errors": list(errors),
            "last_error": errors[-1],
            "retry_count": attempt - 1,
        }

    def _emit_event(
        self,
        *,
        stage: str,
        error: str,
        step_index: int,
        attempt: int,
    ) -> None:
        if self.validation_callback is None:
            return
        payload = {
            "stage": f"generator::{stage}",
            "errors": [error],
            "step_index": step_index,
            "retry_attempt": attempt,
        }
        try:
            self.validation_callback(payload)
        except Exception:  # pylint: disable=broad-except
            # Validation logging is best effort; failures should not kill the loop.
            return

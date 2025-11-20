"""Configuration helpers for LLM-based test-suite generators.

This module centralizes the handling of the different parameter groups used by the
LLM test-suite generator stack (EXP3 controller, prompt builder, generator and
client configuration). Wrapping the raw dictionaries in lightweight dataclasses
keeps the original JSON-style configuration compatible while making it easier to
reason about the values required by each subsystem and to extend the arm set in
future iterations.
"""
from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any


def _as_dict(source: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a shallow copy of *source* as a plain dict."""
    if source is None:
        return {}
    if isinstance(source, dict):
        return dict(source)
    return {str(key): value for key, value in source.items()}


@dataclass
class PromptParameters:
    """Typed view over prompt-related configuration values."""

    yaml_path: str | None = None
    reason_words_limit: int = 20
    escape_policy: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "PromptParameters":
        raw = _as_dict(data)
        known_fields = {"yaml_path", "reason_words_limit", "escape_policy"}
        kwargs: dict[str, Any] = {}

        for name in known_fields:
            if name in raw:
                kwargs[name] = raw.pop(name)

        # Backward compatibility: funnel historical flat escape_* keys into the
        # nested escape_policy block so downstream consumers see the new shape.
        escape_policy = _as_dict(kwargs.get("escape_policy"))
        fallback_escape_keys = [key for key in list(raw.keys()) if key.startswith("escape_")]
        for key in fallback_escape_keys:
            escape_policy.setdefault(key, raw.pop(key))
        kwargs["escape_policy"] = escape_policy

        kwargs["extras"] = raw
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "yaml_path": self.yaml_path,
            "reason_words_limit": self.reason_words_limit,
        }
        if self.escape_policy:
            payload["escape_policy"] = dict(self.escape_policy)
        payload.update(self.extras)
        return payload


@dataclass
class LLMRunConfig:
    """Container bundling all configuration slices relevant to an LLM run."""

    tsg_parameters: dict[str, Any] = field(default_factory=dict)
    generator_parameters: dict[str, Any] = field(default_factory=dict)
    client_parameters: dict[str, Any] = field(default_factory=dict)
    prompt: PromptParameters = field(default_factory=PromptParameters)
    exp3_parameters: dict[str, Any] = field(default_factory=dict)
    selector_parameters: dict[str, Any] = field(default_factory=dict)
    extra_parameters: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_parameters(cls, parameters: Mapping[str, Any] | None) -> "LLMRunConfig":
        params = _as_dict(parameters)

        generator_parameters = _as_dict(params.pop("generator_parameters", None))
        client_parameters = _as_dict(params.pop("client_parameters", None))
        prompt = PromptParameters.from_dict(params.pop("prompt_parameters", None))

        exp3_parameters: dict[str, Any] = {}
        selector_parameters: dict[str, Any] = {}
        leftover: dict[str, Any] = {}

        for key, value in params.items():
            if key.startswith("exp3_"):
                exp3_parameters[key] = value
            elif key.startswith("selector_"):
                selector_parameters[key] = value
            else:
                leftover[key] = value

        # Keep a shallow copy of the TSG-level parameters so that the caller can
        # re-apply them to the generator object if required.
        tsg_parameters = dict(leftover)

        return cls(
            tsg_parameters=tsg_parameters,
            generator_parameters=generator_parameters,
            client_parameters=client_parameters,
            prompt=prompt,
            exp3_parameters=exp3_parameters,
            selector_parameters=selector_parameters,
            extra_parameters={},
        )

    def prompt_parameters_dict(self) -> dict[str, Any]:
        return self.prompt.to_dict()

    def apply_to(self, target: MutableMapping[str, Any] | Any) -> None:
        """Apply the stored parameter slices to *target* as attributes."""
        for name, value in self.tsg_parameters.items():
            try:
                setattr(target, name, value)
            except Exception:  # pylint: disable=broad-except
                if isinstance(target, MutableMapping):
                    target[name] = value

        for group in (self.selector_parameters, self.exp3_parameters):
            for name, value in group.items():
                try:
                    setattr(target, name, value)
                except Exception:  # pylint: disable=broad-except
                    if isinstance(target, MutableMapping):
                        target[name] = value

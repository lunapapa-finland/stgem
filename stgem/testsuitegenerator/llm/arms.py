"""Utilities for managing generator arms used by the LLM test-suite generator."""
from __future__ import annotations

from collections.abc import ItemsView
from typing import Any


class ArmRegistry:
    """Maintain a label-to-generator mapping with flexible lookup semantics."""

    def __init__(self) -> None:
        self._registry: dict[str, Any] = {}

    def reset(self) -> None:
        self._registry.clear()

    def register(self, label: str | None, generator: Any) -> None:
        if generator is None:
            return

        keys = []
        if label:
            keys.append(label)
        class_name = getattr(generator, "__class__", type(generator)).__name__
        if class_name:
            keys.append(class_name)

        for key in keys:
            normalized = key.strip()
            if not normalized:
                continue
            self._registry[normalized.lower()] = generator

    def resolve(self, label: str | None) -> Any | None:
        if not label:
            return None
        normalized = label.strip()
        if not normalized:
            return None
        lowered = normalized.lower()
        generator = self._registry.get(lowered)
        if generator is not None:
            return generator
        return self._registry.get(label)

    def items(self) -> ItemsView[str, Any]:
        return self._registry.items()

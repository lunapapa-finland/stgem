"""Shared constants and helpers for LLM-based test suite generators."""
from __future__ import annotations

LINEAGE_ARM_LABEL = "LLM_as_Generator_Lineage"
SEMANTICS_ARM_LABEL = "LLM_as_Generator_Semantics"
DEFAULT_ARM_LABEL = "LLM_as_Generator"

LINEAGE_PRIMARY_LABELS = {
    LINEAGE_ARM_LABEL.lower(),
    DEFAULT_ARM_LABEL.lower(),
}

SEMANTICS_PRIMARY_LABELS = {
    SEMANTICS_ARM_LABEL.lower(),
}

LLM_ARM_LABELS = set(LINEAGE_PRIMARY_LABELS | SEMANTICS_PRIMARY_LABELS)

RANDOM_ARM_LABELS = {
    "randomgenerator",
    "random",
}

LINEAGE_PROMPT_TRACK = "lineage"
SEMANTICS_PROMPT_TRACK = "semantics"


def is_llm_arm_label(label: str | None) -> bool:
    if label is None:
        return False
    return str(label).strip().lower() in LLM_ARM_LABELS


def is_random_arm_label(label: str | None) -> bool:
    if label is None:
        return False
    return str(label).strip().lower() in RANDOM_ARM_LABELS


def is_lineage_arm_label(label: str | None) -> bool:
    if label is None:
        return False
    return str(label).strip().lower() in LINEAGE_PRIMARY_LABELS


def is_semantics_arm_label(label: str | None) -> bool:
    if label is None:
        return False
    return str(label).strip().lower() in SEMANTICS_PRIMARY_LABELS

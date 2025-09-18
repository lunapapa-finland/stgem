"""
JSON schema/version helpers.

We keep JSON schemas OUTSIDE code for maintainability, and load them
from package data at runtime. If schema files are missing, we only
perform minimal structural checks.
"""

from __future__ import annotations
import json
from typing import Any, Dict, Optional
from importlib import resources

from stgem import logging


# Default locations for external schemas (you can change the folder name)
SCHEMA_PACKAGE = "stgem.llm.schemas"
SCHEMA_FILES = {
    ("stgem.candidate", "1.0.0"): "candidate.schema.json",
    ("stgem.policy", "1.0.0"): "policy.schema.json",
    ("stgem.policy_update", "1.0.0"): "policy_update.schema.json",
}


def load_schema(name: str, version: str) -> Optional[Dict[str, Any]]:
    """
    Load a JSON schema from package resources. Returns None if not found.
    """
    fn = SCHEMA_FILES.get((name, version))
    if not fn:
        logging.debug("No schema file registered for %s %s", name, version)
        return None
    try:
        with resources.files(SCHEMA_PACKAGE).joinpath(fn).open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001
        logging.debug("Schema %s/%s could not be loaded: %s", name, version, e)
        return None


def validate_against_schema(payload: Dict[str, Any], schema_hint: Dict[str, str]) -> bool:
    """
    Minimal validation:
      - check $schema and version (if present)
      - check presence of key fields by schema type
    If external schema JSON is present (load_schema), we *could* add thorough checks,
    but to avoid extra deps we keep it light here.
    """
    if not isinstance(payload, dict):
        return False
    name = schema_hint.get("name", "")
    version = schema_hint.get("version", "")
    ok = True

    # Check headers if present
    if "$schema" in payload and payload["$schema"] != name:
        logging.debug("Schema name mismatch: got %s expected %s", payload["$schema"], name)
        ok = False
    if "version" in payload and payload["version"] != version:
        logging.debug("Schema version mismatch: got %s expected %s", payload["version"], version)
        # allow minor variations? The model decides; we keep informational

    # Shallow presence checks
    if name == "stgem.candidate":
        ok = ok and ("candidate_inputs" in payload)
    elif name == "stgem.policy_update":
        ok = ok and ("updated_policy" in payload)
    elif name == "stgem.policy":
        ok = ok and ("policy_id" in payload and "revision" in payload and "discipline" in payload)

    # If external schema exists, we could add more here later.
    return ok


def canonical_dumps(obj: Dict[str, Any]) -> str:
    """
    Canonical JSON serialization for logs/snapshots (sorted keys, stable floats).
    """
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)

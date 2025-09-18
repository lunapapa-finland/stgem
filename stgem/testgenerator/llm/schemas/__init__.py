# Ensures JSON schema files under this folder are packaged as resources.
# Nothing else is required; importlib.resources will locate them via the package.

__all__ = [
    "candidate.schema.json",
    "policy.schema.json",
    "policy_update.schema.json",
]

# LLM integration guide

This guide summarizes the current LLM-based functionality in this repository and outlines optional extensions.

## Overview

Two LLM-driven strategies are available and can be used by the `LLM_TestSuiteGenerator`:

- LLM as Generator
  - The LLM is asked to propose the next candidate(s) directly.
  - Free-form "strategy" text is periodically updated with `policy_update_frequency` based on the run history.
  - Candidate outputs are parsed, schema-checked, and repaired against `PolicyRules` before use.

- LLM as Policy Updater (default)
  - The LLM updates numeric policy knobs (e.g., `exploration_weight`, `perturbation_scale`, `boundary_focus`).
  - A local sampler generates the next candidate each step, which is then repaired against `PolicyRules`.
  - Policy updates happen every `policy_update_frequency` LLM steps.

The test suite generator orchestrates when to run initial random search, when to use the LLM pipeline, and when to trigger policy updates.

## Key modules

- `stgem/testsuitegenerator/llm/llm.py`
  - Cadence/orchestration (initial random search → LLM phase).
  - Triggers `generator.train_on_search_space()` every `policy_update_frequency` LLM steps.
  - Logs run_id and resolved log paths at initialization.

- `stgem/testgenerator/llm/llmgenerator.py`
  - Implements LLM-as-Generator.
  - Builds header/body prompts (via `PromptBuilder`), calls `LLM_Client`, parses outputs.
  - Validates candidates and applies `PolicyRules.repair_candidate()`.
  - Logs strategy updates to JSONL (per-run UUID paths).

- `stgem/testgenerator/llm/llmpolicyupdater.py`
  - Implements LLM-as-Policy-Updater.
  - Summarizes history (best-k), asks LLM for numeric policy updates, applies validated changes.
  - Local sampler generates candidates; applies `PolicyRules.repair_candidate()`.
  - Logs policy before/after JSONL (per-run UUID paths).

- `stgem/testgenerator/llm/promptbuilder.py`
  - Loads YAML prompt templates (header, training, generation, policy_update).
  - Builds prompts with inputs, goal, limit info, and strategy text.
  - Supports JSON vs text output toggles and schema hints.

- `stgem/testgenerator/llm/client.py`
  - Mock LLM client (ready to swap to a real API if desired).
  - Logs every interaction (prompt/response) to JSONL.
  - Resolves per-run UUID logging paths for interactions, strategy versions, and policy versions.

- `stgem/testgenerator/llm/policyrules.py`
  - Single place to define and enforce cross-input/time-series constraints.
  - Prefix+index grouping (e.g., y1..y5) for time order.
  - Monotonic constraints (hard/soft), `max_step_change`, cross-feature correlations.
  - `repair_candidate(x)` projects any candidate to feasible space and returns the repaired vector.

- `stgem/testsuitegenerator/parameters.py`
  - `get_LLM_parameters` exposes:
    - TSG-level cadence and mode (`policy_update_frequency`, `generator_type`).
    - `generator_parameters` (numeric policy defaults, log filenames for versions).
    - `client_parameters` (UUID logging options, base dir, filenames, use_uuid_subdir, run_id).
    - `prompt_parameters` (YAML path, JSON schema toggles, `policy_rules`).

## PolicyRules

Time-series and cross-feature constraints are configured in `prompt_parameters.policy_rules`:

- `group_by_prefix` (bool): infer time groups using prefix+index names (default True).
- `monotonic` (bool): enable monotonic constraints.
- `monotonic_trend` ("increasing" | "decreasing" | None): trend direction if `monotonic` is True.
- `monotonic_hard` (bool): hard projection (True) vs soft nudging (False).
- `max_step_change` (float | None): cap per-step delta in normalized space.
- `positive_correlation_prefixes` / `negative_correlation_prefixes`: soft couplings by prefix.

All candidates (from LLM or local sampler) pass through `repair_candidate()` as a backstop.

## Logging and run IDs

- On `LLM_Client.setup()`, a `run_id` (UUID) is generated unless provided, and paths are resolved:
  - Interactions: `<log_base_dir>/<run_id>/<log_filename>` (default: `./<uuid>/llm_interactions.jsonl`)
  - Strategy versions: `<log_base_dir>/<run_id>/<strategy_version_filename>`
  - Policy versions: `<log_base_dir>/<run_id>/<policy_version_filename>`
- Every JSONL record includes the `run_id` field.
- The test generator logs a single info line at initialization with the run_id and resolved paths.

## Usage example

```python
execution_budget = 400
llm_params = get_LLM_parameters(identifier="default", execution_budget=execution_budget)

# Strong time-series constraints
llm_params["prompt_parameters"]["policy_rules"].update({
    "monotonic": True,
    "monotonic_trend": "decreasing",
    "monotonic_hard": True,
    "max_step_change": 0.3,
})

# Per-run UUID logging under ./runs
llm_params["client_parameters"].update({
    "log_base_dir": "./runs",
    "log_filename": "interactions.jsonl",
    "strategy_version_filename": "strategy.jsonl",
    "policy_version_filename": "policy.jsonl",
    # Optional: fixed run_id
    # "run_id": "00000000-0000-0000-0000-000000000000",
})

# Choose mode: LLM_as_Policy_Updater (default) or LLM_as_Generator
llm_params["generator_type"] = "LLM_as_Policy_Updater"

from stgem.testsuitegenerator.llm import LLM_TestSuiteGenerator

tsg = LLM_TestSuiteGenerator(parameters=llm_params, robustness_threshold=5e-5)
critical_results, results, tsg = falsify(
    sut=sut,
    formula=formula,
    limit=ExecutionCount(execution_budget),
    test_suite_generator=tsg,
    seed=999,
)
```

## Prompts

- Header includes: role, formula, robustness objective, budget/limit, input spec. If `policy_rules` are enabled, a short constraints summary is appended.
- Training (strategy refinement): free-form strategy text. Versioned to a JSONL.
- Generation: requires a JSON output `{ "input": [...], "est_r": <float> }` by default; parsed and validated.
- Policy update: requires a JSON with numeric policy fields. Changes logged before/after.

## Quality gates

- Schema/format checks on LLM responses (length, finiteness). Always clamped to [-1,1].
- Optional enforcement of JSON schema (toggle in prompt parameters).
- Candidate repair via `PolicyRules`.
- Versioned JSONL logs for interactions, strategy, and policy.

## Extensions (optional)

1) Rule-update governance (non-hybrid)
- Add a dedicated rule_update prompt (off by default) that:
  - Accepts only an allowlisted set of keys (monotonic, trend, max_step_change, correlations).
  - Validates types/ranges and logs accepted vs rejected changes with `run_id`.
  - Runs at a slower cadence than policy updates (e.g., on plateau).

2) Hybrid cadence (candidate-level)
- Use Policy Updater normally, but every N updates or on plateau:
  - Ask LLM-as-Generator for one or a few candidates using a prompt that includes constraints (from `PolicyRules`), best-k history, and intent (e.g., diversify/boundary focus).
  - Always pass candidates through `repair_candidate()` as a backstop.
- Alternative: ask LLM for a region spec (center + radii/slope) and let the local sampler explore inside it.

3) Real API integration
- Add a `use_real_api=True` path in the client (with env var API key), keeping JSONL logging and schema validation.

4) Richer schema validation
- Per-feature metadata (time-series structure, min/max per index) and compliance metrics; reject/repair with informative logs.

## Notes
- Defaults are conservative to keep behavior stable and tests fast. You can enable stricter constraints or more aggressive LLM usage as your scenario requires.
- All logging paths and toggles are configurable through `get_LLM_parameters`.

# LLM Testing Guide

This guide documents the unified LLM test for f1..f5 benchmarks in both modes (LLM as Generator and LLM as Policy Updater), the prompt history logic used per request, logging/UUID behavior, and how to run locally or in production-like settings.

## Benchmarks and Modes

- Benchmarks under test:
  - f1: scalar real inputs (3 dims)
  - f2: piecewise-constant signal (5 segments)
  - f3: piecewise-constant signal (8 segments)
  - f4: two piecewise-constant signals (throttle 4 seg, brake 6 seg) producing a speed time-series
  - f5: piecewise-constant signal producing a feature vector [y, z]
- Modes:
  - LLM as Generator (LLM proposes the next input vector directly)
  - LLM as Policy Updater (LLM updates local sampler policy; local sampler proposes next input)

## Unified Test Structure

- File: `tests/test_LLMGenerator.py`
- What it does:
  - Iterates over benchmarks f1..f5
  - For each benchmark, iterates both modes (Generator, Policy Updater)
  - Auto-selects OpenAI when OPENAI_API_KEY is set in the environment; otherwise uses the mock client
  - Applies PolicyRules in prompts and post-repair (monotonic decreasing + `max_step_change`)
  - Configures per-run logging under `./runs/<run_id>/` with `interactions.jsonl`, `strategy.jsonl`, `policy.jsonl`
  - Passes if the run completes without exceptions (prints summary for visibility)

## Why we briefly saw “zero results” in f2 / Policy Updater

- Root cause: The runner (`stgem.testsuitegenerator.run`) expects each step to append a result row containing robustness. In a rare edge path, the policy updater mode can initially schedule training before any executions have accumulated for that iteration cadence, or return early without producing a candidate (e.g., due to timing of the cadence and local sampler holding off). That left `results` empty for that particular run.
- Effect: `generate_critical_tests` previously indexed `results["robustness"]` unconditionally, which raised a KeyError when the frame was empty (no columns). We patched it to gracefully handle zero-result frames by returning an empty `critical_results` DataFrame instead and printing a sensible summary.
- Frequency: This is not the normal path and tends to surface under certain cadences or when constraints/policy parameters push the local sampler into skipping proposals in a single iteration window.
- Recommendation: If you encounter this in real deployments, inspect the interactions and policy logs under the run UUID to see whether the policy updated without a proposal, and adjust cadence (`policy_update_frequency`), exploration weights, or `perturbation_scale` to reduce the chance of “no-op” steps.

## Prompt history logic per request

The system centralizes prompt-building in `stgem/testgenerator/llm/promptbuilder.py`. The relevant parts:

- Training (both modes):
  - `PromptBuilder.build_training_prompt(I, O)`
  - Appends the full history (all executed inputs I and their robustness O), in time order, under a “History(Time Sequenced)” section.
  - This is used by:
    - LLM as Generator: `LLM_as_Generator.train` to refine the searching strategy text.
    - LLM as Policy Updater: `LLM_as_Policy_Updater.train` to propose numeric policy updates.
- Generation (LLM as Generator mode):
  - `PromptBuilder.build_generation_prompt_body(best_k_candidates, k)`
  - Appends only the best k historical candidates (lowest robustness), not the entire history, to focus the LLM.
  - k comes from `generator_parameters["k"]`.
- Policy update (LLM as Policy Updater mode):
  - `PromptBuilder.build_policy_update_prompt(I, O, current_policy, best_k_candidates, k)`
  - Includes current policy and the best k historical inputs with their robustness.

Clarifications:
- Search space vs history: the “history” fed to prompts derives from executed results (known inputs/outputs). The “search_space” object manages bounds and normalization; prompts list features and ranges (normalized [-1,1] for inputs) and then inject specific historical records as listed above.
- Outputs for time series: robustness values are scalars (0..1), computed by the STL monitor; time-series signals themselves are handled inside the SUT and are not directly pasted into prompts—only their normalized input vectors and scalar robustness are included.

## Logging and UUIDs

- The client resolves per-run paths on setup:
  - Interactions: `<log_base_dir>/<run_id>/interactions.jsonl`
  - Strategy versions (Generator mode): `<run_id>/strategy.jsonl`
  - Policy versions (Policy Updater mode): `<run_id>/policy.jsonl`
- `run_id` is auto-generated unless provided. Every interaction record includes this run_id.
- The TSG logs an info line at initialization with the resolved paths.

## How to run

- Mock client (default):
```bash
pytest -q tests/test_LLMGenerator.py::test_llm_generator_all_benchmarks
```
- With OpenAI:
```bash
export OPENAI_API_KEY=your_key
pytest -q tests/test_LLMGenerator.py::test_llm_generator_all_benchmarks
```

## Production considerations

- Use OpenAI mode for production-like validation. Monitor rate limiting and retry behavior (client parameters include timeout/retries).
- Consider smaller execution budgets for smoke runs (e.g., 100–200) and ramp up for full validation.
- Tune policy parameters if zero-result steps occur under certain cadences:
  - `policy_update_frequency`: larger values mean less frequent LLM updates
  - `exploration_weight`: higher encourages exploration
  - `perturbation_scale`: increases local proposal diversity
  - `boundary_focus`: pushes candidates near bounds when exploration triggers
- Keep the PolicyRules aligned with your domain constraints; the defaults enforce monotonic decreasing across time-indexed features and a `max_step_change` cap, then repair any LLM/local proposals to make them feasible.

## Quick reference

- History in training prompts: full executed history
- History in generation/policy-update prompts: top-k best (lowest robustness)
- Normalized inputs: prompts list inputs in [-1,1]
- Logs are stored per-run under `./runs/<uuid>/`
- Two modes: Generator proposes inputs directly; Policy Updater proposes numeric policy updates and samples locally

---

If you need CI-friendly markers, we can add:
- `@pytest.mark.smoke` for reduced budgets
- `@pytest.mark.full` for full-length runs

And we can extend this guide into `docs/source` to include it in the built Sphinx docs.

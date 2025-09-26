# LLM Local Backend and Analysis Guide

This document outlines how to extend the LLM-based generator with a local LLM backend, and how to analyze LLM request/response logs. It complements `docs/LLM_TESTING.md`.

## Why a local LLM?

A local LLM can provide reproducibility, offline use, and domain specialization via fine-tuning. With light adaptation (SFT/LoRA) on your own logs, a local LLM can match or outperform a general API for your specific task.

## Integration strategy (minimal changes)

Your architecture already separates prompting and client I/O. You only need to add a real backend path alongside the current mock.

- Parameters: Add an identifier (e.g., `"local"`) in `get_LLM_parameters` to set:
  - `client_parameters.model_type`: `"ollama" | "vllm" | "hf"` (choose your stack)
  - `client_parameters.base_url`: local inference endpoint (if REST)
  - `client_parameters.model`: model name (e.g., `qwen2.5-7b-instruct`)
  - `client_parameters.use_real_api = True`
- Client: In `stgem/testgenerator/llm/client.py`, implement real calls in `send_request` for these `model_type` values.
  - Keep retries, timeouts, and JSONL logging (already present).
  - Preserve the existing response parsing; it enforces JSON schema and falls back safely.

No changes are required to:
- `LLM_TestSuiteGenerator` cadence logic
- `LLM_as_Generator` / `LLM_as_Policy_Updater`
- `PromptBuilder` / `PolicyRules`

## Optional: RAG and fine-tuning

- RAG: Create a small retrieval store of strategy/policy exemplars keyed by SUT/formula metadata, and splice retrieved snippets into the prompt header. This improves cross-task generalization without retraining.
- Fine-tuning: Convert your JSONL logs into instruction pairs and fine-tune a 7B–13B model with QLoRA. This aligns the model to your schema and task (history → next input/policy).

Suggested order:
1) Local backend without FT/RAG → validate plumbing.
2) Add RAG snippets for strategy/policy → small gains.
3) Fine-tune on your logs → largest gains, still use RAG for cross-task hints.

## Paper-friendly experiment plan

Baselines (both LLM modes):
- OGAN
- LLM (OpenAI)
- LLM (Local, no FT)
- LLM (Local + RAG)
- LLM (Local, FT)

Metrics:
- Success rate, steps/time to first counterexample
- Min robustness achieved
- PolicyRules violation rate before/after repair
- Cost/latency (if OpenAI used)
- Reproducibility across seeds

Ablations:
- Best-k vs full-history summarization
- With/without PolicyRules repair
- Different `policy_update_frequency`

## Log analysis (JSONL)

The client writes per-run JSONL under `./runs/<run_id>/` by default:
- Interactions: `interactions.jsonl` (or `llm_interactions.jsonl`)
  - Keys: `ts, run_id, id, model_type, model, prompt_type, prompt, response`
- Version logs:
  - `strategy.jsonl` (or `llm_strategy_versions.jsonl`): `event=strategy_update, strategy, history_size`
  - `policy.jsonl` (or `llm_policy_versions.jsonl`): `event=policy_update, before, after, history_size`

Use the notebook `notebooks/LLM_JSONL_Analysis.ipynb` to:
- Parse one or many runs and summarize interaction counts and JSON parse success
- Extract generation outputs (`input`, `est_r`) where available
- Inspect policy deltas and strategy changes
- Plot simple timelines (optional)

## Tips

- Keep prompt size bounded: summarize best-k and consider statistical summaries for long histories.
- Enforce strict output schema in prompts and keep current JSON checks in parsers.
- When adding a real backend, implement timeouts/backoff and a circuit breaker to fall back on local sampling if calls fail.

## Next steps

- Implement the `model_type == "local"` path in `client.py`.
- Try a small local model (7B) via Ollama or vLLM.
- Use the notebook to analyze how the local model behaves vs. the mock/OpenAI flows.

# LLM Heuristic Architecture Overview

This document summarises the control heuristics used by `LLM_TestSuiteGenerator` in the STGEM framework. It distils behaviour straight from the implementation (`stgem/testsuitegenerator/llm/llm.py`, `stgem/testsuitegenerator/llm/exp3.py`) and the surrounding discussions on tuning and analysis.

## 1. End-to-End Flow

1. **Initialisation**
   - The generator wires up a random arm (`RandomGenerator`) and an LLM-driven arm (`LLM_as_Generator` or `LLM_as_Policy_Updater`).
   - EXP3 controller parameters (arms, weights, step history, stagnation thresholds, suggestion cadence) are read from `parameters`/defaults (`stgem/testsuitegenerator/parameters.py`).
2. **Per-step loop** (`LLM_TestSuiteGenerator.step`)
   - EXP3 selects the arm and tracks why (`choosing_reason`).
   - Optional LLM training happens in "strict" mode when patience is exceeded.
   - The chosen generator produces an input feature vector and metadata (reason, lineage, pruning info).
   - The SUT executes the test case, robustness is computed, and bookkeeping/logging is appended to `internal_results` as a generation record.
3. **Per-step finalisation** (`LLM_TestSuiteGenerator.finalize_step`)
   - Distance-based epsilon for MINROBUSTNESS mode is recomputed.
   - EXP3 reward is computed; weights and stagnation metadata are updated and persisted to `temp_internal.csv`.
4. **Run finalisation** (`LLM_TestSuiteGenerator.finalize_run`)
   - A "lifetime" suggestion snapshot is emitted so parameter advice covers the entire run, complementing the periodic interval snapshots.

## 2. EXP3 Arm Selection

| Aspect | Implementation highlights |
| --- | --- |
| **Arm list** | Populated from `exp3_arms` (defaults to `RandomGenerator`, `LLM_as_Generator`). Each arm keeps its own reward history and running statistics. |
| **Weight update** | Standard EXP3 weight update with importance weighting and optional decay (`exp3_weight_decay`) plus per-arm dynamic averaging windows. |
| **Probability computation** | Base probabilities derived from normalised weights, then mixed with exploration parameter `gamma`. Optional priors (`exp3_prior_enabled`, `exp3_prior_llm_bias`, `exp3_prior_alpha`) reinforce the LLM arm when the robustness distance is already small. |
| **Effective epsilon** | `effective_epsilon` adds adaptive exploration when the search is close to the robustness threshold (via `exp3_epsilon_min_close`) or when stagnation is active (boosted by `exp3_stagnation_epsilon_boost`). |

## 3. Reward and Distance Model

- **Distance definition**: `distance = max(robustness - robustness_threshold, 0)`. All heuristics operate on this non-negative "violation" measure.
- **Tolerance**: `tolerance = max(stagnation_min_tol, stagnation_tol_factor * reference)` with `reference = max(global_scale, reward_distance_ref)`. The tolerance guards against noise when comparing improvements.
- **Global scale**: Estimated from distance history (IQR or stdev). Falls back to `reward_distance_ref` when history is short or degenerate.
- **Improvement component**: Depends on the delta against the last distance for the selected arm and the rank of the new distance within the recent window. Ignored if the change is below the tolerance.
- **Quality component**: Measures how close the new distance is to the global best distance observed so far, weighted by a stability score (variance-sensitive).
- **Reward blending**: `base = quality_weight * quality + (1 - quality_weight) * improvement`, then rescaled in stagnation phases via `stagnation_reward_scale`. Dynamic smoothing can be applied per arm if EXP3 windowing is enabled (`exp3_window_min/max/shrink_target`).

## 4. Progress, Stagnation, and Escape Cycles

### Stagnation tracking

- `stagnation_steps` increments when the LLM arm fails to improve beyond the tolerance.
- `stagnation_patience` (default 12) determines when a stagnation episode becomes active.
- When active, EXP3 can force random exploration (`stagnation_force_random`, gated by `exp3_stagnation_force_random`) and raises the effective epsilon.
- Metadata (`no_improve_streak`, `stagnation_patience`, `stagnation_tolerance`, etc.) is written back to the latest `internal_results` row for traceability and checkpoint replay.

### Escape cycle management

- Triggered when stagnation stays active after the base patience: `_restart_escape_cycle` flags that an LLM prompt is required (`escape_cycle_needs_prompt`).
- While the escape cycle is ongoing, each LLM generation increments `escape_local_steps`; if it fails to improve after `escape_local_patience` (default `max(1, patience // 3)`), the cycle requests a new escape prompt.
- A successful improvement (global or LLM-specific) collapses the escape cycle via `_complete_escape_cycle`, resetting local counters and clearing forced-random states.
- The escape state is carefully snapshotted/restored so that failed LLM calls (exceptions or timeouts) do not lose the prompt requirement.

## 5. Pruning and Lineage Logic

- Each generation row records lineage (`lineage_step`, `lineage_chain`, `node_level`) derived from parent pointers reconstructed via `_build_lineage_parent_lookup`.
- `reason` text is parsed for `#<id>` references; mismatches are logged to help diagnose prompt/response inconsistencies.
- When the LLM reports pruned nodes (`pruned_steps`), `_apply_pruned_annotations` marks affected records so downstream analysis can filter them.
- Random replay verification ensures that checkpointed runs maintain deterministic correspondence with recorded random inputs.

## 6. Suggestion System

### Interval-based suggestions

- Controlled by `exp3_suggestion_interval` (default 100 steps). When the controller step count is a multiple of this interval, `_maybe_emit_suggestions` captures:
  - Distance stats: sample count, full/recent medians and IQRs.
  - Weight distribution, entropy, per-arm snapshots (`best`, `mean`, `last`, `count`).
  - Stagnation flags and global best distance.
  - Current hyperparameters (epsilon, gamma, eta, reward/tolerance baselines).
- `_build_suggestions` translates metrics into actionable parameter tweaks, e.g. adjusting `exp3_reward_distance_ref` when the observed median drifts, or shrinking stagnation tolerance when dispersion is low.
- Payloads are stored in memory (`exp3_parameter_suggestions`) and persisted as JSONL entries (`exp3_suggestions.jsonl`) adjacent to the run logs.

### Lifetime summary

- `LLM_TestSuiteGenerator.finalize_run` now calls `_emit_lifetime_suggestion`, reusing the same metric builder to emit a terminal snapshot tagged with `"kind": "lifetime"`.
- The lifetime entry ensures the final configuration state is captured even if the run finishes before hitting the next interval boundary.

## 7. Key Parameters and Their Effects

| Parameter | Effect |
| --- | --- |
| `exp3_distance_history` | Max length of distance buffer. Larger values smooth statistics but delay stagnation resets and shrink-target adaptation. |
| `exp3_reward_distance_ref` | Baseline scale for tolerance and quality computations. Keeping it close to the observed median stabilises scoring. |
| `exp3_suggestion_interval` | Cadence for interval suggestions; shorter intervals increase responsiveness but create larger logs. |
| `exp3_stagnation_patience`, `exp3_stagnation_tol_factor`, `exp3_stagnation_min_tol` | Control how quickly stagnation activates and how sensitive improvements must be. |
| `exp3_escape_local_patience` | Number of LLM attempts allowed before re-issuing an escape prompt in an active cycle. |
| `exp3_prior_*` | Bias EXP3 probability mass toward the LLM arm when the robustness distance is already small, preventing premature fallback to random sampling. |
| `selector_distance_*` | Tune the epsilon scheduler used in MINROBUSTNESS mode; these parameters also seed EXP3 reward scaling defaults if not explicitly overridden. |

## 8. Practical Guidance from Analysis

- Increasing `exp3_distance_history` toward the full budget broadens statistical coverage and improves suggestion accuracy, but it slows stagnation detection and escape-cycle resets. Balance responsiveness (short history) against stability (long history).
- Manual review of `exp3_suggestions.jsonl` is recommended before applying parameter changes. Auto-applying suggestions mid-run can mask the effect of the original configuration.
- Watch the lineage annotations in `temp_internal.csv` when diagnosing escape cycles; anchors often climb to higher-step ancestors as the controller chases truly novel trajectories.
- When replicating runs, keep the suggestion log alongside `temp_internal.csv` so lifetime and interval metrics remain aligned with the run history.

---
This overview should serve as a starting point for tuning, debugging, and explaining the LLM-driven heuristic loop in STGEM. For deeper dives, consult:
- `stgem/testsuitegenerator/llm/exp3.py` – EXP3 controller internals.
- `stgem/testsuitegenerator/llm/llm.py` – Integration layer, state persistence, lineage handling.
- `stgem/testsuitegenerator/parameters.py` – Default parameter profiles.

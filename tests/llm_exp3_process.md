# LLM Test Suite Generator and EXP3 Workflow

This walkthrough explains how the EXP3 multi-armed bandit is wired into the LLM test suite generator (`LLM_TestSuiteGenerator` in `stgem/testsuitegenerator/llm/llm.py`). It describes the sequence of operations, what state is tracked, and how the algorithm reacts to the system's robustness feedback.

## High-level flow

1. **Initialization**
   - Instantiate the random generator (`RandomGenerator`) and the LLM-driven generator (`LLM_as_Generator` or `LLM_as_Policy_Updater`).
   - Call `_initialize_exp3()` to configure the bandit arms, initial weights, exploration parameters, and (when configured) adaptive reward smoothing buffers.
   - Store bookkeeping fields such as `min_robustness`, `step_count`, and the LLM training mode (`strict` or `relaxed`).

2. **Per-step loop** (`step()`)
   - Cache the best (minimum) robustness observed so far in `_exp3_previous_min`.
   - Ask EXP3 which generator to use (`select_generator()` ➔ `_exp3_select_generator()`).
   - Depending on the generator:
     - Random generator skips training and immediately produces a candidate test.
     - LLM generator may train first (based on patience rules) and then request a new test.
   - Execute the candidate on the system under test and compute the resulting robustness.
   - Update global stats (`min_robustness`, resource counters, and `internal_results`).
   - Return a dictionary combining metadata, robustness scores, and raw feature vectors.

3. **Finalizing the step** (`finalize_step()`)
   - Increase `step_count` and derive the EXP3 reward from the latest robustness value.
   - Update the selected arm's weight with `_exp3_update_weights()`.
   - Maintain LLM training patience counters in strict mode.

## EXP3 state and configuration

During initialization, `_initialize_exp3()` performs the following:

- Read the list of arm labels from `self.exp3_arms`. Each label must map to either the random generator or the LLM generator.
- Pull optional initial weights from `self.exp3_weight`. Missing or invalid weights default to a uniform distribution.
- Clamp every weight to a small positive value to avoid degeneracy and normalize later.
- Compute `gamma`, the adversarial exploration parameter:
   $$\gamma = \min\left(1, \sqrt{\frac{K \ln K}{(e - 1)} \cdot \frac{1}{B}}\right)$$
   where $K$ is the number of arms and $B$ is the execution budget from the parameters.
- Read `exp3_epsilon`, a complementary ε-greedy exploration term (defaults to 0.05) that occasionally triggers a uniform random choice of arm.
- Optionally read the adaptive smoothing knobs (`exp3_window_min`, `exp3_window_max`, `exp3_window_shrink_target`). Specifying any of them enables per-arm reward histories and the dynamic averaging window described below.
- Reset internal tracking variables: `_exp3_probabilities`, `_exp3_last_selected_index`, `_exp3_last_probability`, `_exp3_previous_min`, `_exp3_last_reward`, and (when smoothing is enabled) the reward history buffers.

## Selecting a generator

`_exp3_select_generator()` converts arm weights into actionable probabilities:

1. Normalize weights to obtain `base_probs`.
2. Adjust with EXP3's exploration term:
   $$p_i = (1 - \gamma) \cdot base_i + \frac{\gamma}{K}$$
3. Renormalize to protect against numerical drift.
4. Sample an arm using the shared deterministic RNG (`self.rng.get_rng("python")`).
   - With probability `epsilon`, choose an arm uniformly at random (classic ε-greedy mixing).
   - Otherwise, sample according to the EXP3-adjusted probabilities.
5. Store the selected index, label, and probability for reward estimation later on.

## Computing rewards

After executing a test, `finalize_step()` calls `_exp3_compute_reward(step_result)`:

- If the robustness meets or exceeds the configured critical threshold (`robustness <= robustness_threshold`), award a full reward of 1.0 to immediately favor the corresponding arm.
- Otherwise, compute an incremental improvement score:
  - Use `_exp3_previous_min`, the best robustness prior to this step, to measure improvement.
  - Calculate the positive delta `improvement = max(0, previous_min - robustness)`; lower robustness is better.
  - Scale the delta by `abs(previous_min) + abs(robustness) + 1e-9` to keep the reward within $[0, 1]$ across different magnitudes.

This shaping encourages any arm that reduces robustness, especially if it discovers a new minimum.

### Adaptive reward smoothing

If the EXP3 parameters include `exp3_window_min` (optionally paired with `exp3_window_max` and `exp3_window_shrink_target`), rewards are averaged over a dynamic window before the weight update. The behaviour is:

- While the robustness gap `min_robustness - robustness_threshold` is greater than or equal to `exp3_window_shrink_target`, EXP3 averages across the full reward history (or the capped size from `exp3_window_max`).
- When the gap falls below the threshold, the window snaps to `exp3_window_min` (or the number of collected rewards if fewer are available), emphasizing the most recent outcomes once the system is close to a requirement violation.
- Leaving the knobs unset preserves the legacy behaviour of using the instantaneous reward with no history.

## Updating weights

`_exp3_update_weights(reward)` applies the EXP3 multiplicative weight update:

1. Estimate the reward for the chosen arm: `estimated_reward = reward / probability`.
2. Compute the weight multiplier:
   $$\text{weight\_factor} = \exp\left(\frac{\gamma}{K} \cdot estimated\_reward\right)$$
3. Multiply the arm's weight by this factor.
4. Renormalize if weights become excessively large (cap at $10^9$ and scale down uniformly).
5. Log debug information for traceability.

## Training patience and modes

- **Relaxed mode**: the LLM generator never retrains mid-run. Training calls are skipped.
- **Strict mode**: the generator performs an initial training pass. Then, in `finalize_step()`:
  - Track how many consecutive LLM steps fail to improve `min_robustness`.
  - Once the patience threshold is hit, set `_should_train_next`, forcing another training round in the next LLM step.

## Putting it together

Each iteration of the test generation loop feeds its robustness outcome back into the EXP3 bandit. Arms that consistently lower robustness (i.e., find more critical tests) gain weight and are chosen more often. The random arm guarantees continued exploration, while ε and γ ensure probabilistic diversity even when one arm dominates. When adaptive smoothing is enabled, the algorithm leans more heavily on the latest results as the robustness gap narrows, accelerating exploitation without disrupting the broader EXP3 mechanics. This design balances directed search from the LLM with stochastic probing from the random generator, aiming to discover critical behaviors efficiently.

# GLLMPro configuration

GLLMPro uses an LLM to propose candidate test inputs for falsification. This guide
covers the presets and client configuration provided by [build_tsg](llm_build_tsg.py).

`build_tsg` provides three fixed presets:

- `MOCK-LLM`: mock LLM proposals, with no external service.
- `STOCHASTIC-UNIFORM`: uniform random proposals, with no external service.
- `OPENAI-GPT-5-2025-08-07`: OpenAI's `gpt-5-2025-08-07`, using `OPENAI_API_KEY`.

Call `build_tsg` with an identifier, results directory, execution budget, random
seed and alpha-renaming flag. It returns `(parameters, tsg)`, where `tsg` is an
`LLMTestSuiteGenerator`:

```python
from stgem.testsuitegenerator.gllmpro.llm_build_tsg import build_tsg

parameters, tsg = build_tsg(
    "OPENAI-GPT-5-2025-08-07", "results/gllmpro", 1500, 1, False
)
```

For other models or endpoints, use `GENERIC-LLM` and supply `client_parameters`.
Both `model_type` and `model` must be explicit, non-mock values. Named presets
reject overrides; use the generic selection to configure a different service.
For an OpenAI-compatible service, set its credential in an environment variable
such as `MY_LLM_API_KEY`, then configure:

```python
parameters, tsg = build_tsg(
    "GENERIC-LLM", "results/custom-llm", 1500, 1, False,
    client_parameters={
        "model_type": "openai_env",
        "model": "your-model-name",
        "base_url": "https://your-llm-server.example/v1",
        "env_api_key_var": "MY_LLM_API_KEY",
        "max_tokens": 4096,
        "request_timeout": 300,
    },
)
```

`api_key` can also be supplied directly. For `openai_env`, an explicit `base_url`
takes precedence over the environment variable named by `env_base_url_var`
(default `OPENAI_BASE_URL`). If neither is supplied, endpoint selection is left
to the OpenAI SDK, whose default is `https://api.openai.com/v1`. An explicit
key takes precedence over `env_api_key_var`
(default `OPENAI_API_KEY`).

Compatibility depends on the selected API: the OpenAI adapter uses Responses
for model names beginning with `gpt-5`, `o1`, or `o3`, and Chat Completions for
other model names. A custom endpoint must implement the selected API. Native
Anthropic requests are not implemented by these clients.

For a local or remote Ollama server, use its dedicated client:

```python
parameters, tsg = build_tsg(
    "GENERIC-LLM", "results/ollama", 1500, 1, False,
    client_parameters={
        "model_type": "ollama_env",
        "model": "your-installed-ollama-model",
        "base_url": "http://localhost:11434/v1",
        "max_tokens": 4096,
        "request_timeout": 300,
    },
)
```

Ollama endpoint precedence is explicit `base_url`, then the variable named by
`env_base_url_var` (default `OLLAMA_BASE_URL`), then
`http://localhost:11434/v1`. Omit `base_url` to use the environment setting.
The Ollama adapter calls the native `/api/chat` endpoint; server-root and `/v1`
base URLs are accepted, including trailing slashes. This native request path
does not forward `api_key` or `default_headers`, so authenticated proxies need
an appropriate OpenAI-compatible configuration instead.

## Output metadata and alpha renaming

Prompts include the names, types and bounds of `Real`, `Signal` and
`PiecewiseConstantSignal` outputs. `Real` outputs are scalar values; signal
outputs retain their time-varying interpretation. Missing bounds and bounds
that cannot be represented as finite floats appear as `None`, meaning unspecified.

With `alpha_renaming=True`, input and output names in the prompt use aliases
such as `IN_1` and `OUT_1`, including references in the goal. The SUT interface
and the monitor's original formula keep their original names.

## Batch limits and stopping

An LLM request can propose several candidates, but each generated test is counted
individually. Batches are capped by the remaining internal execution budget and
the caller's `ExecutionCount` or `TestCount`. Caller limits are checked before
each SUT execution, including after a proposal request returns. A wall-time limit
stops further executions; it does not interrupt an already running request or SUT.

Critical tests satisfy `robustness <= robustness_threshold`, using the same
robustness values as the returned results. `falsify` stops at the first critical
test. `generate_critical_tests` follows the caller's limit, including
`CriticalTestCount(n)` for multiple critical tests. By default,
`stop_on_falsification=False`; setting it to `True` explicitly stops at the first
robustness value at or below zero, even when the caller's critical-test goal has
not been reached.

The run reports `Falsified` when it stops on a counterexample, `GoalReached` when
it reaches a critical-test goal at positive robustness, or `BudgetExhausted` when
a resource or internal execution budget stops it. Counters retain their actual
values. Failed proposal rounds retry up to `retry_limit` times; if no candidate
passes parsing and validation, the run returns completed results with status
`InteractionFailure`. Empty rounds do not add generated-test counts or result rows.

Responses may contain a JSON object or array, optionally inside a complete JSON
Markdown fence. Candidate schema, bounds and novelty checks still apply.

## Request failures and retries

The generator controls transport retries. Each client call makes one request;
SDK retries and automatic requests with stripped parameters are disabled. Timeout,
reasoning effort and other configured settings are preserved across attempts.

`client_parameters["request_retry_delays"]` specifies the backoff delays in
seconds. The default `[1.0, 2.0, 4.0]` permits one initial request and up to three
retries. Set it to `[]` for one attempt. Retryable failures include connection
errors, timeouts and HTTP 408, 409, 429, 500, 502, 503 and 504. Other HTTP failures,
including 400, 401 and 403, end the proposal round without another request.

Transport retries are separate from `retry_limit`, which controls attempts to
obtain usable candidates. Once a request exhausts its transport retries, the
generator does not restart that allowance through the proposal-attempt loop.
It returns completed tests with status `InteractionFailure` and records a
structured `request_failure` in the iteration ledger and the terminal internal
step result. Failed physical attempts remain visible in the interaction records.
Missing credentials, unavailable dependencies and unexpected programming errors
raise immediately rather than being treated as empty model output.

Caller limits are checked before requests and during retry waits. Expiry stops
further requests and returns completed results with the appropriate limit status.
An already running request remains subject to its configured request timeout.

## Resuming a run

The JSONL ledger records completed iterations. To continue one, create a new
generator with the same `run_uuid` and logging directory, or select its ledger
directly:

```python
from stgem.testsuitegenerator.gllmpro import LLMTestSuiteGenerator

resumed = LLMTestSuiteGenerator(parameters={
    "ledger_path": "results/gllmpro/<run_uuid>/llm_ledger.jsonl",
})
```

Pass `resumed` to the same `falsify` or `generate_critical_tests` call, with the
same goal, interface, monitor settings, robustness threshold and limits. New
ledgers record these settings and reject a mismatch before client setup. The SUT
implementation itself is not fingerprinted; use the original system.

Resume is enabled by default. Persisted configuration takes precedence, while
credentials come from the current caller or environment. Recorded credentials
are never reused. Set `resume=False` only with a new run UUID or ledger path;
selecting an existing ledger then raises an error.

Each new iteration saves the scheduler, random state, prompt and interaction
counters, and caller limit usage. Resume restores completed history, search
state and counters, and includes earlier tests once in the returned results.
Saved wall time counts active time through the last committed iteration;
time between processes is excluded. Mock and stochastic proposals continue
their saved random sequences. Responses from a live service can still vary.

Completed `Falsified`, `GoalReached` and `BudgetExhausted` runs return their
existing results without executing again. Reopening an `InteractionFailure`
run through the public task API allows another proposal round if resources
remain; the earlier failure stays in the ledger. An interrupted, uncommitted
iteration can execute again, so resume does not guarantee exactly-once SUT
execution across a process crash.

Older ledgers remain readable and restore recorded history, scheduler state and
counts where available. They lack the saved random state and full run identity
checks. A legacy run with completed iterations cannot resume a time limit
without recorded elapsed usage; it raises an error instead of granting fresh
time.

The ledger is read once at startup. Generation updates state in memory and
appends records; it does not reread the growing ledger before and after each
round. Full prompt history and existing prompt limits are preserved. Use one
writer per ledger; edits from another process are not loaded during a run.

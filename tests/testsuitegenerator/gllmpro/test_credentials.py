"""Credentials must never end up in LLM result folders or reach the wrong host."""
import json
import sys
from types import SimpleNamespace

from stgem.features import Real
from stgem.limit import ExecutionCount
from stgem.task import falsify
from stgem.testsuitegenerator.gllmpro import LLMTestSuiteGenerator
from stgem.testsuitegenerator.gllmpro.llm_build_tsg import build_tsg
from stgem.testsuitegenerator.gllmpro.llm_loop import LLMLoop
from stgem.testsuitegenerator.gllmpro.utils import REDACTED, Ledger, redact_secrets, restore_redacted
from stgem.testsuitegenerator.parameters import get_LLM_parameters

SECRET = "sk-TEST-not-a-real-key-0123456789"


def sut(x: Real(min_value=0, max_value=1)) -> Real("y", min_value=0, max_value=1):  # noqa: F821
    return x


def mock_parameters(log_dir, **client):
    parameters = get_LLM_parameters()
    parameters["scheduler"]["q_min"] = 1.0
    parameters["initial_weights"] = {"LLM": 1.0, "Stochastic": 0.0}
    parameters["execution_budget"] = 10
    parameters["seed"] = 1
    parameters["client_parameters"].update({"model_type": "mock", "log_base_dir": str(log_dir), **client})
    return parameters


def test_redact_secrets_hides_credentials_only():
    params = {
        "client_parameters": {
            "api_key": SECRET,
            "env_api_key_var": "OPENAI_API_KEY",  # a variable name, not a secret
            "default_headers": {"Authorization": f"Bearer {SECRET}", "User-Agent": "STGEM/2.0"},
            "unset_token": None,
        },
        "prompt_parameters": {"max_tokens": 1000},
        "seeds": [{"access_token": SECRET}],
    }
    redacted = redact_secrets(params)

    assert SECRET not in json.dumps(redacted)
    assert redacted["client_parameters"]["api_key"] == REDACTED
    assert redacted["client_parameters"]["default_headers"]["Authorization"] == REDACTED
    assert redacted["seeds"][0]["access_token"] == REDACTED
    assert redacted["client_parameters"]["env_api_key_var"] == "OPENAI_API_KEY"
    assert redacted["client_parameters"]["default_headers"]["User-Agent"] == "STGEM/2.0"
    assert redacted["client_parameters"]["unset_token"] is None
    assert redacted["prompt_parameters"]["max_tokens"] == 1000
    # The caller's parameters are not modified.
    assert params["client_parameters"]["api_key"] == SECRET


def test_restore_redacted_takes_secrets_from_the_caller():
    stored = {"client_parameters": {"api_key": REDACTED, "model": "m"}, "seed": 1}

    restored = restore_redacted(stored, {"client_parameters": {"api_key": "sk-new"}})
    assert restored == {"client_parameters": {"api_key": "sk-new", "model": "m"}, "seed": 1}

    # Without a key from the caller the entry is dropped, so the client falls
    # back to its environment variable instead of sending "<redacted>".
    restored = restore_redacted(stored, {})
    assert restored == {"client_parameters": {"model": "m"}, "seed": 1}


def test_llm_run_writes_no_credentials(tmp_path):
    tsg = LLMTestSuiteGenerator(parameters=mock_parameters(tmp_path, api_key=SECRET))
    falsify(sut=sut, formula="y > -0.5", limit=ExecutionCount(10), test_suite_generator=tsg, seed=1)

    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    ledgers = [p for p in files if p.name == "llm_ledger.jsonl"]
    assert ledgers, "the run should have written a ledger"
    for path in files:
        assert SECRET.encode() not in path.read_bytes(), f"API key written to {path.relative_to(tmp_path)}"

    header = json.loads(ledgers[0].read_text().splitlines()[0])
    assert header["type"] == "header"
    assert header["parameters"]["client_parameters"]["api_key"] == REDACTED


def test_resume_uses_the_callers_key_not_the_redacted_one(tmp_path):
    # A ledger with only its header: resuming a ledger that already has
    # iterations currently fails for an unrelated reason (the scheduler is
    # restored before it is created in LLMLoop.__init__).
    run_uuid = "run-1"
    Ledger(tmp_path / run_uuid / "llm_ledger.jsonl").log_header(
        run_uuid, None, mock_parameters(tmp_path, api_key=SECRET), {})

    resumed = LLMLoop(parameters={**mock_parameters(tmp_path, api_key="sk-second"), "run_uuid": run_uuid})
    assert resumed._restored_from_ledger
    assert resumed.parameters["client_parameters"]["api_key"] == "sk-second"
    assert resumed.generator.client.parameters["api_key"] == "sk-second"

    resumed = LLMLoop(parameters={**mock_parameters(tmp_path), "run_uuid": run_uuid})
    assert "api_key" not in resumed.parameters["client_parameters"]
    assert resumed.generator.client.parameters.get("api_key") != REDACTED


def test_official_openai_preset_reads_the_openai_key(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    calls = []

    def fake_openai(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace()

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=fake_openai))
    parameters, tsg = build_tsg("OPENAI-GPT-5-2025-08-07", str(tmp_path), 10, 1, False)

    client = tsg.llm_loop.generator.client
    assert client.parameters["env_api_key_var"] == "OPENAI_API_KEY"
    assert SECRET not in json.dumps(parameters, default=str)
    client._get_client()

    assert len(calls) == 1
    assert calls[0]["api_key"] == SECRET
    assert calls[0].get("base_url", "https://api.openai.com/v1") == "https://api.openai.com/v1"


def test_generic_endpoint_and_credential_override_environment_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-unrelated-openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://environment.example/v1")
    monkeypatch.setenv("CUSTOM_LLM_API_KEY", SECRET)
    calls = []

    def fake_openai(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace()

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=fake_openai))
    parameters, tsg = build_tsg(
        "GENERIC-LLM", str(tmp_path), 10, 1, False,
        client_parameters={
            "model_type": "openai_env",
            "model": "custom-model",
            "base_url": "https://configured.example/v1",
            "env_api_key_var": "CUSTOM_LLM_API_KEY",
        },
    )

    assert SECRET not in json.dumps(parameters, default=str)
    tsg.llm_loop.generator.client._get_client()

    assert len(calls) == 1
    assert calls[0]["api_key"] == SECRET
    assert calls[0]["base_url"] == "https://configured.example/v1"

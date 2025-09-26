import types
import json
from pathlib import Path

import pytest

from stgem.testgenerator.llm.openai_client import OpenAIClient


class _FakeMessage:
    def __init__(self, content: str):
        self.content = content


class _FakeChoice:
    def __init__(self, content: str):
        self.message = _FakeMessage(content)


class _FakeResp:
    def __init__(self, content: str):
        self.choices = [_FakeChoice(content)]


class _FakeChatCompletions:
    def create(self, **kwargs):
        # Return JSON-looking content if response_format asks for json_object
        if kwargs.get("response_format", {}).get("type") == "json_object":
            return _FakeResp(json.dumps({"ok": True}))
        # Otherwise return a simple text answer
        return _FakeResp("1) Explore boundaries. 2) Local perturbation. 3) Balance.")


class _FakeChat:
    def __init__(self):
        self.completions = _FakeChatCompletions()


class _FakeOpenAI:
    def __init__(self, api_key: str = None, base_url: str = None):
        self.chat = _FakeChat()


@pytest.fixture
def fake_openai_module(monkeypatch):
    fake_mod = types.SimpleNamespace(OpenAI=_FakeOpenAI)

    def fake_import(name):
        if name == "openai":
            return fake_mod
        raise ImportError(name)

    monkeypatch.setattr("importlib.import_module", fake_import)
    return fake_mod


def test_openai_client_basic_calls(tmp_path: Path, fake_openai_module):
    params = {
        "model_type": "openai",
        "api_key": "sk-test",  # will be ignored by our fake
        "log_base_dir": str(tmp_path),
        "context_only_classification": True,
        "use_response_format_json": True,
    }
    client = OpenAIClient(parameters=params)
    client.setup(prompt_builder=types.SimpleNamespace(input_dimension=3))

    # Strategy update (text)
    out1 = client.send_request("Please refine the strategy.", context={"prompt_type": "strategy_update"})
    assert isinstance(out1, str) and len(out1) > 0

    # Policy update (JSON)
    out2 = client.send_request("Give me numeric policy updates.", context={"prompt_type": "policy_update"})
    parsed2 = json.loads(out2)
    assert isinstance(parsed2, dict) and parsed2.get("ok") is True

    # Generation (JSON)
    out3 = client.send_request("Return only a valid JSON for candidate.", context={"prompt_type": "generation"})
    parsed3 = json.loads(out3)
    assert isinstance(parsed3, dict) and parsed3.get("ok") is True

    # Interactions log created with at least 3 lines
    # The base class places logs under tmp_path/<run_id>/llm_interactions.jsonl
    # so just assert there is at least one jsonl file with >= 3 lines.
    jsonl_files = list(tmp_path.rglob("*.jsonl"))
    assert jsonl_files, "No interaction logs found"
    lines = sum(f.read_text(encoding="utf-8").count("\n") for f in jsonl_files)
    assert lines >= 3

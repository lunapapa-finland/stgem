import types
import unittest

from stgem.testsuitegenerator.llm.clients.openai_client import OpenAIReActClient, ReasonResponse, ReasoningPayload


class _FakeResponses:
    def __init__(self, parsed):
        self.parsed = parsed
        self.kwargs = None

    def parse(self, **kwargs):  # noqa: D401 - simple stub
        self.kwargs = kwargs
        usage = types.SimpleNamespace(input_tokens=1, output_tokens=1, prompt_cache_read=0, prompt_cache_write=0)
        return types.SimpleNamespace(parsed=self.parsed, usage=usage)


def _fake_reason_result():
    payload = ReasoningPayload(explore=True, rationale="test", step_id=None, step_id_reason=None)
    return ReasonResponse(Reasoning=payload)


def _client_with_stub(parameters):
    client = OpenAIReActClient(parameters)
    client._client = types.SimpleNamespace(responses=_FakeResponses(_fake_reason_result()))
    client._last_usage = None
    return client


class OpenAIClientReasoningTests(unittest.TestCase):
    def test_reasoning_payload_included_for_gpt5_models(self):
        client = _client_with_stub({"model": "gpt-5.1", "generating_reasoning": {"effort": "low"}})
        context = {"prompt_text": "Hello", "prompt_instructions": "World"}
        client.reason(context)
        sent_kwargs = client._client.responses.kwargs
        self.assertEqual({"effort": "low"}, sent_kwargs["reasoning"])

    def test_reasoning_payload_omitted_for_models_without_support(self):
        client = _client_with_stub({"model": "gpt-4.1"})
        context = {"prompt_text": "Hello", "prompt_instructions": "World"}
        client.reason(context)
        sent_kwargs = client._client.responses.kwargs
        self.assertNotIn("reasoning", sent_kwargs)

    def test_sampling_parameters_skipped_for_gpt5_models(self):
        client = _client_with_stub({"model": "gpt-5-preview", "temperature": 0.3, "top_p": 0.8})
        context = {"prompt_text": "Hello", "prompt_instructions": "World"}
        client.reason(context)
        sent_kwargs = client._client.responses.kwargs
        self.assertNotIn("temperature", sent_kwargs)
        self.assertNotIn("top_p", sent_kwargs)

    def test_sampling_parameters_present_for_gpt4_models(self):
        client = _client_with_stub({"model": "gpt-4.1", "temperature": 0.2, "top_p": 0.7})
        context = {"prompt_text": "Hello", "prompt_instructions": "World"}
        client.reason(context)
        sent_kwargs = client._client.responses.kwargs
        self.assertEqual(0.2, sent_kwargs["temperature"])
        self.assertEqual(0.7, sent_kwargs["top_p"])


if __name__ == "__main__":  # pragma: no cover - convenience
    unittest.main()

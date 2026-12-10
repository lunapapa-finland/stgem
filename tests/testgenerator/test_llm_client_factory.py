"""An LLM client is created only for a known model_type, never a silent mock."""
import pytest

from stgem.testgenerator.gllmpro.clients.client_mock import LLMClientMock
from stgem.testgenerator.gllmpro.clients.factory import make_client
from stgem.testsuitegenerator.gllmpro.llm_build_tsg import build_tsg


def test_mock_is_used_only_when_asked_for():
    assert isinstance(make_client({"model_type": "mock"}), LLMClientMock)
    assert isinstance(make_client({}), LLMClientMock)


def test_unknown_model_type_raises():
    with pytest.raises(ValueError, match="Unknown LLM model_type 'anthropic_env'"):
        make_client({"model_type": "anthropic_env", "model": "sonnet-4.6"})


def test_preset_without_a_client_fails_instead_of_running_the_mock(tmp_path):
    # There is no Anthropic client yet: this preset used to run the mock and
    # report its random results as Sonnet's.
    with pytest.raises(ValueError, match="anthropic_env"):
        build_tsg("ANTHROPIC-SONNET-4.6", str(tmp_path), 10, 1, False)

"""The LLM prompt template must be found wherever stgem is run or installed."""
import pytest

from stgem.testgenerator.gllmpro.core.prompt_builder import PromptBuilder


def test_default_template_loads_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    builder = PromptBuilder({})

    assert builder._template_header and builder._template_body


def test_missing_template_raises_instead_of_using_a_bare_prompt(tmp_path):
    with pytest.raises(FileNotFoundError, match="no-such-template.yaml"):
        PromptBuilder({"prompt_template_path": str(tmp_path / "no-such-template.yaml")})

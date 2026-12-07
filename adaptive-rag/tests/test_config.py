import pytest
from pydantic import ValidationError

from adaptive_rag.config import ConfigError, get_settings
from adaptive_rag.llm import get_llm


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("VECTOR_STORE", "EMBEDDING_PROVIDER", "LLM_MODEL", "ROUTER_EXAMPLES", "MAX_STEPS"):
        monkeypatch.delenv(var, raising=False)


def test_defaults_need_only_openai_key():
    s = get_settings(_env_file=None)
    assert s.llm_model == "gpt-4o-mini"
    assert (s.router_examples, s.example_min_similarity, s.max_steps) == (4, 0.7, 3)
    assert str(s.feedback_file).replace("\\", "/") == ".feedback/feedback.json"


@pytest.mark.parametrize("n", [1, 6])
def test_max_steps_bounded(n):
    with pytest.raises(ValidationError):
        get_settings(_env_file=None, max_steps=n)


def test_llm_needs_key():
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        get_llm(get_settings(_env_file=None, openai_api_key=None))

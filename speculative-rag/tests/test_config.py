import pytest
from pydantic import ValidationError

from speculative_rag.config import get_settings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("VECTOR_STORE", "EMBEDDING_PROVIDER", "TOP_K", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)


def test_defaults_need_only_groq_key():
    s = get_settings(_env_file=None)
    assert s.vector_store == "chroma"
    assert s.embedding_provider == "huggingface"
    assert s.top_k == 4
    assert s.llm_model == "llama-3.3-70b-versatile"
    assert (s.speculate, s.num_followups, s.prefetch_mode) == (True, 3, "retrieve")
    assert (s.cache_threshold, s.cache_size) == (0.85, 32)


def test_prefetch_mode_validated():
    with pytest.raises(ValidationError):
        get_settings(_env_file=None, prefetch_mode="everything")


def test_invalid_store_rejected(monkeypatch):
    monkeypatch.setenv("VECTOR_STORE", "mongo")
    with pytest.raises(ValidationError):
        get_settings(_env_file=None)


def test_env_override(monkeypatch):
    monkeypatch.setenv("VECTOR_STORE", "faiss")
    assert get_settings(_env_file=None).vector_store == "faiss"

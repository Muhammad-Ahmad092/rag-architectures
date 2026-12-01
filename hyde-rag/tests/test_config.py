import pytest
from pydantic import ValidationError

from hyde_rag.config import get_settings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in (
        "VECTOR_STORE",
        "EMBEDDING_PROVIDER",
        "TOP_K",
        "LLM_MODEL",
        "HYDE_NUM_DOCS",
        "HYDE_INCLUDE_QUERY",
        "CHUNK_SIZE",
    ):
        monkeypatch.delenv(var, raising=False)


def test_defaults_need_only_openai_key():
    s = get_settings(_env_file=None)
    assert s.llm_model == "gpt-4o-mini"
    assert (s.hyde_num_docs, s.hyde_include_query, s.hyde_temperature) == (1, True, 0.7)
    assert s.vector_store == "chroma"
    assert s.embedding_provider == "huggingface"
    assert (s.chunk_size, s.chunk_overlap, s.top_k) == (1000, 150, 4)


def test_invalid_store_rejected(monkeypatch):
    monkeypatch.setenv("VECTOR_STORE", "mongo")
    with pytest.raises(ValidationError):
        get_settings(_env_file=None)


def test_env_override(monkeypatch):
    monkeypatch.setenv("HYDE_NUM_DOCS", "3")
    monkeypatch.setenv("HYDE_INCLUDE_QUERY", "false")
    s = get_settings(_env_file=None)
    assert s.hyde_num_docs == 3 and s.hyde_include_query is False


@pytest.mark.parametrize("n", [0, 6])
def test_hyde_num_docs_bounded(n):
    with pytest.raises(ValidationError):
        get_settings(_env_file=None, hyde_num_docs=n)

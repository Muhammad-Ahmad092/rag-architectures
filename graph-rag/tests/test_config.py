import pytest
from pydantic import ValidationError

from graph_rag.config import ConfigError, get_settings
from graph_rag.llm import get_llm


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("GRAPH_STORE", "GRAPH_HOPS", "RETRIEVAL_MODE", "LLM_MODEL", "NEO4J_PASSWORD"):
        monkeypatch.delenv(var, raising=False)


def test_defaults():
    s = get_settings(_env_file=None)
    assert (s.graph_store, s.neo4j_uri, s.neo4j_username) == (
        "neo4j",
        "bolt://localhost:7687",
        "neo4j",
    )
    assert (s.graph_hops, s.max_facts, s.graph_chunks, s.retrieval_mode) == (2, 25, 2, "hybrid")
    assert s.llm_model == "gpt-4o-mini"


@pytest.mark.parametrize("hops", [0, 4])
def test_hops_bounded(hops):
    with pytest.raises(ValidationError):
        get_settings(_env_file=None, graph_hops=hops)


def test_llm_needs_key():
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        get_llm(get_settings(_env_file=None, openai_api_key=None))

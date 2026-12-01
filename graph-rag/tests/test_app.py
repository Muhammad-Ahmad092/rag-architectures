from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from graph_rag import pipeline
from graph_rag.config import ConfigError
from graph_rag.models import Chunk, RAGResult, ScoredChunk, Step

APP = str(Path(__file__).parent.parent / "app.py")
ASKED: list[tuple[str, str]] = []


class FakeStore:
    def count(self):
        return 7


class FakeGraph:
    def stats(self):
        return {"entities": 5, "relations": 4, "chunks": 3}


class FakeRAG:
    def __init__(self, settings, **kw):
        self.settings = settings
        self.embed_spec = type("E", (), {"name": "fake:emb", "dim": 3})()
        self.store = FakeStore()
        self.graph = FakeGraph()

    def answer(self, question, mode=None):
        ASKED.append((question, mode))
        chunk = Chunk(id="a::0", text="ctx", source="a.txt", metadata={"via": "graph"})
        return RAGResult(
            answer=f"echo: {question}",
            sources=[ScoredChunk(chunk=chunk, score=0.0)],
            steps=[Step("entities", {"matched_in_graph": ["inc-2041"]})],
            question=question,
            mode=mode,
            entities=["inc-2041"],
            facts=[("Firmware 3.4.2", "FIXES", "INC-2041")],
        )


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    ASKED.clear()
    monkeypatch.setenv("VECTOR_STORE", "chroma")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "huggingface")
    monkeypatch.setenv("GRAPH_STORE", "memory")
    monkeypatch.delenv("RETRIEVAL_MODE", raising=False)
    monkeypatch.setattr(pipeline, "GraphRAG", FakeRAG)


def test_graph_facts_chart_and_mode():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("5 entities" in m.value for m in at.sidebar.markdown)
    at.sidebar.radio[0].set_value("graph").run()
    at.chat_input[0].set_value("who fixed INC-2041?").run()
    assert not at.exception
    assert ASKED == [("who fixed INC-2041?", "graph")]
    assert any(e.label.startswith("Knowledge graph (1 facts)") for e in at.expander)
    assert len(at.get("graphviz_chart")) == 1
    assert any("via **graph**" in m.value for m in at.markdown)


def test_config_error_shown_not_raised(monkeypatch):
    def boom(settings, **kw):
        raise ConfigError("Set NEO4J_PASSWORD in .env")

    monkeypatch.setattr(pipeline, "GraphRAG", boom)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("NEO4J_PASSWORD" in e.value for e in at.error)

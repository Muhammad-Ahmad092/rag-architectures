from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from branched_rag import pipeline
from branched_rag.config import ConfigError
from branched_rag.models import Chunk, RAGResult, ScoredChunk, Step

APP = str(Path(__file__).parent.parent / "app.py")


class FakeStore:
    def count(self):
        return 7


class FakeRAG:
    def __init__(self, settings, **kw):
        self.settings = settings
        self.embed_spec = type("E", (), {"name": "fake:emb", "dim": 3})()
        self.store = FakeStore()

    def answer(self, question):
        chunk = Chunk(id="a::0", text="ctx", source="a.txt", metadata={})
        cards = [
            {
                "label": "price",
                "query": "X1 price",
                "score": 0.9,
                "reason": "r",
                "draft": "d1",
                "hits": [],
                "chosen": True,
            },
            {
                "label": "specs",
                "query": "X1 specs",
                "score": 0.4,
                "reason": "r",
                "draft": "d2",
                "hits": [],
                "chosen": False,
            },
        ]
        return RAGResult(
            answer=f"echo: {question}",
            sources=[ScoredChunk(chunk=chunk, score=0.9)],
            steps=[Step("decide", {"decision": "select"})],
            verdict="select",
            branches=cards,
        )


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("VECTOR_STORE", "chroma")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "huggingface")
    monkeypatch.setattr(pipeline, "BranchedRAG", FakeRAG)


def test_app_renders_branch_cards_and_decision():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    text = " ".join(m.value for m in at.sidebar.markdown)
    assert "gemini" in text and "up to 3" in text and "chroma" in text
    at.chat_input[0].set_value("Tell me about the X1").run()
    assert not at.exception
    assert any("Selected one interpretation" in s.value for s in at.success)
    assert any("✅ **price**" in m.value for m in at.markdown)
    assert any("▫️ **specs**" in m.value for m in at.markdown)
    assert any("X1 specs" in c.value for c in at.caption)
    assert "Branch drafts" in [e.label for e in at.expander]


def test_config_error_shown_not_raised(monkeypatch):
    def boom(settings, **kw):
        raise ConfigError("Set GEMINI_API_KEY in .env")

    monkeypatch.setattr(pipeline, "BranchedRAG", boom)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("GEMINI_API_KEY" in e.value for e in at.error)

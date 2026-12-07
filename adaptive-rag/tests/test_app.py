from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from adaptive_rag import pipeline
from adaptive_rag.config import ConfigError
from adaptive_rag.models import Chunk, RAGResult, ScoredChunk, Step

APP = str(Path(__file__).parent.parent / "app.py")
FEEDBACK: list[tuple] = []


class FakeFeedbackStore:
    def stats(self):
        return {"total": len(FEEDBACK), "examples": 0, "up": 0, "down": 0, "wrong_route": 0}


class FakeStore:
    def count(self):
        return 7


class FakeRAG:
    def __init__(self, settings, **kw):
        self.settings = settings
        self.embed_spec = type("E", (), {"name": "fake:emb", "dim": 3})()
        self.store = FakeStore()
        self.feedback_store = FakeFeedbackStore()

    def answer(self, question):
        chunk = Chunk(id="a::0", text="ctx", source="a.txt", metadata={})
        return RAGResult(
            answer=f"echo: {question}",
            sources=[ScoredChunk(chunk=chunk, score=0.9)],
            steps=[Step("route", {"route": "single_step"})],
            verdict="single_step",
            question=question,
            route_examples=[{"question": "past q", "label": "single_step", "similarity": 0.93}],
        )

    def feedback(self, question, route_taken, rating, correct_route=None):
        FEEDBACK.append((question, route_taken, rating, correct_route))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    FEEDBACK.clear()
    monkeypatch.setenv("VECTOR_STORE", "chroma")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "huggingface")
    monkeypatch.setattr(pipeline, "AdaptiveRAG", FakeRAG)


def test_route_badge_examples_and_wrong_route_feedback():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("Feedback:" in m.value for m in at.sidebar.markdown)
    at.chat_input[0].set_value("who wrote it?").run()
    assert not at.exception
    assert any("single_step" in m.value and "one retrieval" in m.value for m in at.markdown)
    assert any(e.label.startswith("Past feedback that steered") for e in at.expander)
    at.selectbox[0].set_value("multi_step").run()
    next(b for b in at.button if b.label == "Wrong route").click().run()
    assert not at.exception
    assert FEEDBACK == [("who wrote it?", "single_step", "wrong_route", "multi_step")]
    assert any("Feedback saved" in c.value for c in at.caption)


def test_thumbs_up():
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("hi").run()
    next(b for b in at.button if b.label == "👍").click().run()
    assert FEEDBACK == [("hi", "single_step", "up", None)]


def test_config_error_shown_not_raised(monkeypatch):
    def boom(settings, **kw):
        raise ConfigError("Set OPENAI_API_KEY in .env")

    monkeypatch.setattr(pipeline, "AdaptiveRAG", boom)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("OPENAI_API_KEY" in e.value for e in at.error)

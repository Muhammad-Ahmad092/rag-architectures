import pytest
from conftest import FakeLLM

from speculative_rag.config import ConfigError
from speculative_rag.ingest import ingest
from speculative_rag.pipeline import EMPTY_INDEX_MSG, SpeculativeRAG, parse_followups


@pytest.fixture
def rag_factory(settings, fake_embedder, faiss_store):
    ingest(settings, embedder=fake_embedder, store=faiss_store)
    made = []

    def make(llm=None, **over):
        s = settings.model_copy(update=over) if over else settings
        rag = SpeculativeRAG(s, embedder=fake_embedder, store=faiss_store, llm=llm or FakeLLM())
        made.append(rag)
        return rag

    yield make
    for r in made:
        r.close()


class SearchSpy:
    def __init__(self, store):
        self.store, self.calls = store, 0
        self._search = store.search

    def __call__(self, vector, k):
        self.calls += 1
        return self._search(vector, k)


def test_first_question_is_a_miss_and_schedules_prefetch(rag_factory):
    llm = FakeLLM()
    rag = rag_factory(llm)
    result = rag.answer("Orion rover top speed")
    assert result.cache == {"hit": False}
    assert result.answer == "answer to: Orion rover top speed [1]"
    assert rag.wait_prefetch(timeout=10)
    assert [e.question for e in rag.cache.entries()] == llm.followups
    assert rag.suggestions() == llm.followups
    assert any(k == "predict" and json_mode for k, _, json_mode in llm.calls)


def test_predicted_follow_up_skips_retrieval(rag_factory, faiss_store, monkeypatch):
    rag = rag_factory()
    rag.answer("Orion rover top speed")
    rag.wait_prefetch(timeout=10)
    spy = SearchSpy(faiss_store)
    monkeypatch.setattr(faiss_store, "search", spy)
    result = rag.answer("When is Orion support open?")
    assert result.cache["hit"] is True
    assert result.cache["matched"] == "When is Orion support open?"
    assert spy.calls == 0  # served from the prefetch cache
    assert result.sources and result.sources[0].chunk.source == "g.html"


def test_unrelated_question_misses_and_retrieves(rag_factory, faiss_store, monkeypatch):
    rag = rag_factory()
    rag.answer("Orion rover top speed")
    rag.wait_prefetch(timeout=10)
    spy = SearchSpy(faiss_store)
    monkeypatch.setattr(faiss_store, "search", spy)
    result = rag.answer("camera part price list")
    assert result.cache == {"hit": False} and spy.calls >= 1


def test_answer_mode_pregenerates_and_skips_the_llm(rag_factory):
    llm = FakeLLM()
    rag = rag_factory(llm, prefetch_mode="answer")
    rag.answer("Orion rover top speed")
    rag.wait_prefetch(timeout=10)
    before = llm.kinds().count("answer")
    result = rag.answer("What does the Orion weigh?")
    assert result.cache["saved"] == ["retrieval", "generation"]
    assert result.answer == "answer to: What does the Orion weigh? [1]"
    assert llm.kinds().count("answer") == before  # no new answer call on the hit


def test_near_but_not_identical_hit_reuses_retrieval_but_regenerates(rag_factory):
    # cosine above CACHE_THRESHOLD but below ANSWER_REUSE_THRESHOLD: passages are reused,
    # the pre-generated answer (written for the predicted wording) is not
    llm = FakeLLM()
    rag = rag_factory(llm, prefetch_mode="answer", cache_threshold=0.5, answer_reuse_threshold=0.99)
    rag.answer("Orion rover top speed")
    rag.wait_prefetch(timeout=10)
    before = llm.kinds().count("answer")
    result = rag.answer("When is the Orion support desk open?")
    assert result.cache["hit"] is True and result.cache["similarity"] < 0.99
    assert result.cache["saved"] == ["retrieval"]
    assert llm.kinds().count("answer") == before + 1
    assert result.answer == "answer to: When is the Orion support desk open? [1]"


def test_prefetch_runs_follow_ups_concurrently(rag_factory):
    llm = FakeLLM(delay=0.2)
    rag = rag_factory(llm, prefetch_mode="answer")
    rag.answer("Orion rover top speed")
    assert rag.wait_prefetch(timeout=10)
    assert llm.peak == 3  # the three pre-generated answers overlapped


def test_answer_returns_before_prefetch_finishes(rag_factory):
    llm = FakeLLM(delay=0.5)
    rag = rag_factory(llm, prefetch_mode="answer")
    rag.answer("Orion rover top speed")
    assert rag.prefetching()  # still speculating in the background
    assert rag.wait_prefetch(timeout=10) and not rag.prefetching()


def test_prefetch_failure_never_breaks_answers(rag_factory):
    rag = rag_factory(FakeLLM(fail_predict=True))
    result = rag.answer("Orion rover top speed")
    assert result.answer.startswith("answer to:")
    assert rag.wait_prefetch(timeout=10)
    assert "predictor down" in rag.last_prefetch["error"]
    assert rag.cache.entries() == []


def test_speculation_off(rag_factory):
    llm = FakeLLM()
    rag = rag_factory(llm, speculate=False)
    rag.answer("Orion rover top speed")
    assert not rag.prefetching() and "predict" not in llm.kinds()


def test_followups_capped_and_question_itself_excluded(rag_factory):
    llm = FakeLLM(followups=["Orion rover top speed", "a?", "b?", "c?", "d?", "a?"])
    rag = rag_factory(llm, num_followups=3)
    rag.answer("Orion rover top speed")
    rag.wait_prefetch(timeout=10)
    assert rag.suggestions() == ["a?", "b?", "c?"]


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"questions": ["a?", "b?"]}', ["a?", "b?"]),
        ('```json\n{"questions": ["a?"]}\n```', ["a?"]),
        ("1. first?\n2) second?\n- third?", ["first?", "second?", "third?"]),
        ('["x?", "y?"]', ["x?", "y?"]),
        ("", []),
    ],
)
def test_parse_followups(raw, expected):
    assert parse_followups(raw) == expected


def test_steps_show_cache_and_timing(rag_factory):
    rag = rag_factory()
    names = [s.name for s in rag.answer("Orion rover top speed").steps]
    assert names == ["embed_query", "cache", "retrieve", "prompt", "generate", "speculate"]
    rag.wait_prefetch(timeout=10)
    hit = [s.name for s in rag.answer("When is Orion support open?").steps]
    assert hit == ["embed_query", "cache", "prompt", "generate", "speculate"]


def test_empty_index_message_no_llm_call(settings, fake_embedder, faiss_store):
    llm = FakeLLM()
    rag = SpeculativeRAG(settings, embedder=fake_embedder, store=faiss_store, llm=llm)
    result = rag.answer("hi")
    assert result.answer == EMPTY_INDEX_MSG and llm.calls == []
    rag.close()


def test_missing_groq_key_raises_config_error(settings, fake_embedder, faiss_store):
    from speculative_rag.llm import get_llm

    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        get_llm(settings.model_copy(update={"groq_api_key": None}))

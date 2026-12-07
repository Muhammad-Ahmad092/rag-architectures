import pytest
from conftest import BowEmbeddings, FakeLLM

from adaptive_rag.config import ConfigError
from adaptive_rag.ingest import build_documents, ingest
from adaptive_rag.pipeline import EMPTY_INDEX_MSG, AdaptiveRAG
from adaptive_rag.vectorstore import get_vector_store


@pytest.fixture
def store(settings, embed_spec):
    s = get_vector_store(settings, embed_spec)
    ingest(settings, embed_spec=embed_spec, store=s)
    return s


def _rag(settings, embed_spec, store, llm, **over):
    s = settings.model_copy(update=over) if over else settings
    return AdaptiveRAG(s, embed_spec=embed_spec, store=store, llm=llm)


def _names(result):
    return [s.name for s in result.steps]


def test_no_retrieval_route_answers_directly(settings, embed_spec, store):
    llm = FakeLLM(default_route="no_retrieval")
    result = _rag(settings, embed_spec, store, llm).answer("hello!")
    assert result.verdict == "no_retrieval"
    assert _names(result) == ["route", "direct"]
    assert result.sources == [] and llm.kinds() == ["Route", "direct"]


def test_single_step_route_retrieves_once(settings, embed_spec, store):
    llm = FakeLLM(default_route="single_step")
    result = _rag(settings, embed_spec, store, llm).answer("Orion rover top speed")
    assert result.verdict == "single_step"
    assert _names(result) == ["route", "retrieve", "generate"]
    assert result.sources and llm.kinds() == ["Route", "generate"]


def test_multi_step_plans_retrieves_per_step_and_synthesizes(settings, embed_spec, store):
    llm = FakeLLM(
        default_route="multi_step", plan=["Orion top speed", "Orion weight", "Orion support"]
    )
    result = _rag(settings, embed_spec, store, llm).answer("Compare Orion speed, weight, support")
    assert result.verdict == "multi_step"
    assert _names(result) == ["route", "plan", "step", "step", "step", "synthesize"]
    assert llm.kinds() == [
        "Route",
        "Plan",
        "step",
        "resolve",
        "step",
        "resolve",
        "step",
        "synthesize",
    ]
    steps = [s.detail for s in result.steps if s.name == "step"]
    assert steps[1]["query"] == "Orion weight (resolved)"  # later steps use earlier findings
    synth = next(u for k, _, u in llm.calls if k == "synthesize")
    assert "Orion top speed" in synth and "step answer" in synth
    ids = [s.chunk.id for s in result.sources]
    assert len(ids) == len(set(ids))


def test_plan_is_capped_and_never_empty(settings, embed_spec, store):
    llm = FakeLLM(default_route="multi_step", plan=["a", "b", "c", "d", "e"])
    result = _rag(settings, embed_spec, store, llm, max_steps=2).answer("x")
    assert _names(result).count("step") == 2
    llm2 = FakeLLM(default_route="multi_step", plan=[])
    result2 = _rag(settings, embed_spec, store, llm2).answer("Orion rover top speed")
    assert [s.detail["query"] for s in result2.steps if s.name == "step"] == [
        "Orion rover top speed"
    ]


def test_feedback_changes_future_routing(settings, embed_spec, store):
    llm = FakeLLM(default_route="single_step")
    rag = _rag(settings, embed_spec, store, llm)
    first = rag.answer("Who wrote the postmortem for the incident fixed in 3.4.2?")
    assert first.verdict == "single_step"
    rag.feedback(first.question, first.verdict, "wrong_route", correct_route="multi_step")
    again = rag.answer("Who wrote the postmortem for the incident fixed in 3.4.2?")
    assert again.verdict == "multi_step"  # the correction is now a few-shot example
    ex = next(s.detail for s in again.steps if s.name == "route")["examples"]
    assert ex[0]["label"] == "multi_step" and ex[0]["similarity"] > 0.99
    assert again.route_examples == ex


def test_router_prompt_carries_examples_only_when_similar(settings, embed_spec, store):
    llm = FakeLLM()
    rag = _rag(settings, embed_spec, store, llm, example_min_similarity=0.9)
    rag.feedback("hello there friend", "single_step", "wrong_route", correct_route="no_retrieval")
    result = rag.answer("Orion rover top speed")  # unrelated: example filtered out
    assert result.verdict == "single_step" and result.route_examples == []
    system = next(s for k, s, _ in llm.calls if k == "Route")
    assert "- Question:" not in system


def test_thumbs_up_reinforces_route(settings, embed_spec, store):
    llm = FakeLLM(default_route="no_retrieval")
    rag = _rag(settings, embed_spec, store, llm)
    rag.feedback("thanks a lot", "no_retrieval", "up")
    llm.default_route = "single_step"  # model drifts...
    assert rag.answer("thanks a lot!").verdict == "no_retrieval"  # ...the example holds it


def test_router_examples_zero_disables_learning(settings, embed_spec, store):
    llm = FakeLLM()
    rag = _rag(settings, embed_spec, store, llm, router_examples=0)
    rag.feedback("Orion rover top speed", "single_step", "wrong_route", correct_route="multi_step")
    assert rag.answer("Orion rover top speed").verdict == "single_step"


def test_feedback_persists_for_a_new_pipeline(settings, embed_spec, store):
    llm = FakeLLM()
    _rag(settings, embed_spec, store, llm).feedback("q one", "single_step", "up")
    assert _rag(settings, embed_spec, store, FakeLLM()).feedback_store.stats()["total"] == 1


def test_graph_has_adaptive_nodes(settings, embed_spec, store):
    nodes = set(_rag(settings, embed_spec, store, FakeLLM()).graph.get_graph().nodes)
    assert {"route", "direct", "retrieve", "generate", "plan", "step", "synthesize"} <= nodes


def test_empty_index_message_no_llm_call(settings, embed_spec, tmp_path):
    s = settings.model_copy(update={"index_dir": tmp_path / "empty"})
    llm = FakeLLM()
    rag = AdaptiveRAG(s, embed_spec=embed_spec, store=get_vector_store(s, embed_spec), llm=llm)
    assert rag.answer("hi").answer == EMPTY_INDEX_MSG and llm.calls == []


def test_chunks_have_source_and_ids():
    docs = build_documents([("long.txt", "word " * 600)], chunk_size=200, chunk_overlap=20)
    assert [d.metadata["chunk_id"] for d in docs[:2]] == ["long.txt::0", "long.txt::1"]


def test_ingest_failure_keeps_existing_index(settings, embed_spec, store):
    n = store.count()

    class Failing(BowEmbeddings):
        def embed_documents(self, texts):
            raise RuntimeError("API down")

    embed_spec.model = Failing()
    with pytest.raises(RuntimeError):
        ingest(settings, embed_spec=embed_spec, store=store, reset=True)
    assert store.count() == n


def test_ingest_missing_data_dir_raises_config_error(settings, embed_spec, store, tmp_path):
    bad = settings.model_copy(update={"data_dir": tmp_path / "nope"})
    with pytest.raises(ConfigError, match="DATA_DIR"):
        ingest(bad, embed_spec=embed_spec, store=store)

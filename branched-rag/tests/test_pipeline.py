import threading

import pytest
from conftest import BowEmbeddings, FakeLLM

from branched_rag.config import ConfigError
from branched_rag.ingest import build_documents, ingest
from branched_rag.pipeline import EMPTY_INDEX_MSG, NO_ANSWER, BranchedRAG, decide
from branched_rag.vectorstore import get_vector_store

THREE = [
    ("speed", "Orion rover top speed"),
    ("weight", "Orion rover weighs kg"),
    ("support", "Orion support is open 24/7"),
]


@pytest.fixture
def store(settings, embed_spec):
    s = get_vector_store(settings, embed_spec)
    ingest(settings, embed_spec=embed_spec, store=s)
    return s


def _rag(settings, embed_spec, store, llm, **over):
    s = settings.model_copy(update=over) if over else settings
    return BranchedRAG(s, embed_spec=embed_spec, store=store, llm=llm)


@pytest.mark.parametrize(
    "scores,expected",
    [
        ([0.9, 0.4, 0.2], ("select", [0])),
        ([0.8, 0.7, 0.1], ("merge", [0, 1])),
        ([0.1, 0.2, 0.0], ("none", [])),
        ([0.5], ("select", [0])),
        ([0.6, 0.65], ("merge", [1, 0])),
    ],
)
def test_decide(scores, expected):
    assert decide(scores, margin=0.2, minimum=0.3) == expected


def test_each_interpretation_is_its_own_branch(settings, embed_spec, store):
    llm = FakeLLM(interpretations=THREE, scores={"speed": 0.9, "weight": 0.3, "support": 0.2})
    result = _rag(settings, embed_spec, store, llm).answer("Tell me about Orion")
    assert [b["label"] for b in result.branches] == ["speed", "weight", "support"]
    assert llm.kinds().count("draft") == 3 and llm.kinds().count("BranchScore") == 3
    support = next(b for b in result.branches if b["label"] == "support")
    assert support["hits"][0][0] == "g.html"  # each branch retrieved with its own query


def test_clear_winner_is_selected_without_merge(settings, embed_spec, store):
    llm = FakeLLM(interpretations=THREE, scores={"speed": 0.9, "weight": 0.4, "support": 0.1})
    result = _rag(settings, embed_spec, store, llm).answer("Tell me about Orion")
    assert result.verdict == "select"
    assert result.answer == "draft[speed] [1]"
    assert "merge" not in llm.kinds()
    chosen = [b["label"] for b in result.branches if b["chosen"]]
    assert chosen == ["speed"]


def test_close_branches_are_merged_with_union_of_passages(settings, embed_spec, store):
    llm = FakeLLM(interpretations=THREE, scores={"speed": 0.8, "weight": 0.75, "support": 0.1})
    result = _rag(settings, embed_spec, store, llm).answer("Tell me about Orion")
    assert result.verdict == "merge"
    assert result.answer == "merged answer [1] [2]"
    merge_prompt = next(u for k, _, u in llm.calls if k == "merge")
    assert "- speed (score" in merge_prompt and "- weight (score" in merge_prompt
    assert "- support (score" not in merge_prompt
    assert "[1]" not in merge_prompt.split("Branch drafts:")[1]  # branch-local citations stripped
    ids = [s.chunk.id for s in result.sources]
    assert len(ids) == len(set(ids))  # passages shared by branches appear once
    assert [b["label"] for b in result.branches if b["chosen"]] == ["speed", "weight"]


def test_no_viable_branch_says_i_dont_know(settings, embed_spec, store):
    llm = FakeLLM(interpretations=THREE, scores={"speed": 0.1, "weight": 0.1, "support": 0.0})
    result = _rag(settings, embed_spec, store, llm).answer("stock ticker?")
    assert result.verdict == "none" and result.answer == NO_ANSWER
    assert result.sources == [] and "merge" not in llm.kinds()


def test_branches_run_in_parallel(settings, embed_spec, store):
    # each draft waits until all three are in flight; sequential execution would time out
    barrier = threading.Barrier(3, timeout=10)
    llm = FakeLLM(interpretations=THREE, barrier=barrier)
    result = _rag(settings, embed_spec, store, llm).answer("Tell me about Orion")
    assert len(result.branches) == 3


def test_interpretations_are_capped_and_deduplicated(settings, embed_spec, store):
    many = [
        ("a", "Orion speed"),
        ("b", "orion speed "),
        ("c", "Orion weight"),
        ("d", "x"),
        ("e", "y"),
    ]
    llm = FakeLLM(interpretations=many)
    result = _rag(settings, embed_spec, store, llm, branches=2).answer("Orion")
    assert [b["query"] for b in result.branches] == ["Orion speed", "Orion weight"]


def test_no_interpretations_falls_back_to_the_question(settings, embed_spec, store):
    llm = FakeLLM(interpretations=[("", "")])
    llm.interpretations = []
    result = _rag(settings, embed_spec, store, llm).answer("Orion rover top speed")
    assert [b["query"] for b in result.branches] == ["Orion rover top speed"]


def test_steps_trace(settings, embed_spec, store):
    llm = FakeLLM(interpretations=THREE, scores={"speed": 0.8, "weight": 0.75})
    names = [s.name for s in _rag(settings, embed_spec, store, llm).answer("Orion").steps]
    assert names == ["interpret", "branch", "branch", "branch", "decide", "merge"]


def test_graph_fans_out(settings, embed_spec, store):
    nodes = set(_rag(settings, embed_spec, store, FakeLLM()).graph.get_graph().nodes)
    assert {"interpret", "branch", "decide"} <= nodes


def test_empty_index_message_no_llm_call(settings, embed_spec, tmp_path):
    s = settings.model_copy(update={"index_dir": tmp_path / "empty"})
    llm = FakeLLM()
    rag = BranchedRAG(s, embed_spec=embed_spec, store=get_vector_store(s, embed_spec), llm=llm)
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

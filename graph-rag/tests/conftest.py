"""Offline fakes shared by the tests (no API keys, no model downloads)."""

import hashlib
import math
import os
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

FIXTURES = Path(__file__).parent / "fixtures"
DIM = 32


def bow(text: str, dim: int = DIM) -> list[float]:
    """Bag-of-words hashing vector: texts sharing words get similar vectors."""
    v = [0.0] * dim
    for word in text.lower().split():
        h = int(hashlib.md5(word.strip(".,:;!?()[]\"'").encode()).hexdigest(), 16)
        v[h % dim] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class BowEmbeddings(Embeddings):
    def __init__(self):
        self.calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [bow(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return bow(text)


CHAIN = {
    "release.txt": "Firmware 3.4.2 fixes incident INC-2041 in the navigation stack.",
    "postmortem.txt": "Priya Raman wrote the postmortem for INC-2041. "
    "INC-2041 affected Halvorsen Logistics in Rotterdam.",
    "org.txt": "Priya Raman reports to Lukas Brandt, the CTO.",
}
EXTRACTIONS = {
    "Firmware 3.4.2 fixes": (
        [("Firmware 3.4.2", "Release"), ("INC-2041", "Incident")],
        [("Firmware 3.4.2", "FIXES", "INC-2041")],
    ),
    "Priya Raman wrote": (
        [("Priya Raman", "Person"), ("INC-2041", "Incident"), ("Halvorsen Logistics", "Customer")],
        [
            ("Priya Raman", "wrote postmortem for", "INC-2041"),
            ("INC-2041", "AFFECTED", "Halvorsen Logistics"),
        ],
    ),
    "reports to Lukas": (
        [("Priya Raman", "Person"), ("Lukas Brandt", "Person")],
        [("Priya Raman", "REPORTS_TO", "Lukas Brandt")],
    ),
}


class FakeLLM:
    """Scripted stand-in for the OpenAI LLM.

    * ``Extraction`` judge -> the ``EXTRACTIONS`` entry whose key occurs in the passage;
    * ``QuestionEntities`` judge -> ``question_entities``;
    * ``complete`` -> an answer citing a graph fact and a passage.
    """

    def __init__(self, model="fake-llm", question_entities=None, fail_extraction=False):
        self.model = model
        self.question_entities = (
            question_entities if question_entities is not None else ["Firmware 3.4.2"]
        )
        self.fail_extraction = fail_extraction
        self.calls: list[tuple[str, str, str]] = []

    def judge(self, system, user, schema):
        name = schema.__name__
        self.calls.append((name, system, user))
        if name == "Extraction":
            if self.fail_extraction:
                raise RuntimeError("LLM down")
            for key, (ents, rels) in EXTRACTIONS.items():
                if key in user:
                    return schema(
                        entities=[{"name": n, "type": t} for n, t in ents],
                        relations=[{"source": a, "relation": r, "target": b} for a, r, b in rels],
                    )
            return schema(entities=[], relations=[])
        return schema(entities=list(self.question_entities))

    def complete(self, system, user):
        self.calls.append(("answer", system, user))
        return "graph answer [G1] [1]"

    def kinds(self):
        return [k for k, _, _ in self.calls]


class EmbedSpecLike:
    def __init__(self):
        self.model = BowEmbeddings()
        self.name = "fake:bow-32"
        self.dim = DIM


@pytest.fixture
def embed_spec():
    return EmbedSpecLike()


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def chain_dir(tmp_path):
    d = tmp_path / "chain"
    d.mkdir()
    for name, text in CHAIN.items():
        (d / name).write_text(text, encoding="utf-8")
    return d


@pytest.fixture
def graph(tmp_path):
    from graph_rag.graphstore import MemoryGraph

    return MemoryGraph(tmp_path / "graph.json")


@pytest.fixture
def settings(tmp_path):
    from graph_rag.config import get_settings

    return get_settings(
        _env_file=None,
        vector_store="faiss",
        index_dir=tmp_path / ".index",
        data_dir=FIXTURES,
        top_k=2,
        graph_store="memory",
    )

"""Graph RAG: answer from a knowledge graph of entities and relations, plus vector search.

At ingest an LLM turns every passage into (entity)-[RELATION]->(entity) triples stored in
Neo4j (or an in-memory graph). At query time:

    question --LLM--> entities --match--> graph nodes
                                   |--> neighbourhood up to GRAPH_HOPS  -> facts [G1] [G2] ...
                                   '--> passages that mention them      -> passages [n]
    question --embed--> vector search ---------------------------------> passages [n]
    facts + passages --LLM--> answer citing [n] and [Gn]

The graph answers what vector search can't: questions whose facts sit in different
documents and connect only through a shared entity ("who wrote the postmortem for the
incident fixed in 3.4.2?" links release notes -> INC-2041 -> postmortem author).

``RETRIEVAL_MODE`` (or the ``mode`` argument) picks ``hybrid`` (default), ``graph`` only or
``vector`` only, so you can compare them on the same question.
"""

from __future__ import annotations

from .config import Settings
from .embeddings import EmbedSpec, get_embeddings
from .extraction import question_entities
from .graphstore import get_graph_store
from .llm import get_llm
from .models import Chunk, RAGResult, ScoredChunk, Step
from .vectorstore import StoreHandle, get_vector_store

EMPTY_INDEX_MSG = (
    "Index is empty — click “Index DATA_DIR” or run: uv run python -m graph_rag.ingest"
)
NO_ANSWER = "I don't know based on the provided documents."
MODES = ("hybrid", "graph", "vector")
ANSWER_SYSTEM = (
    "Answer the question using ONLY the knowledge-graph facts and the numbered passages. "
    "Follow chains of facts across entities when the question needs several hops. Cite "
    "passages as [1], [2], ... and graph facts as [G1], [G2], ... "
    f'If they do not contain the answer, say: "{NO_ANSWER}"'
)


def fact_text(fact: tuple[str, str, str]) -> str:
    a, rel, b = fact
    return f"{a} -[{rel}]-> {b}"


class GraphRAG:
    def __init__(
        self,
        settings: Settings,
        embed_spec: EmbedSpec | None = None,
        store: StoreHandle | None = None,
        graph=None,
        llm=None,
    ):
        self.settings = settings
        self.embed_spec = embed_spec or get_embeddings(settings)
        self.store = store or get_vector_store(settings, self.embed_spec)
        self.graph = graph or get_graph_store(settings)
        self._llm = llm

    @property
    def llm(self):
        if self._llm is None:  # lazy: an empty index never needs the API key
            self._llm = get_llm(self.settings)
        return self._llm

    # ------------------------------------------------------------------ retrieval

    def graph_retrieve(self, question: str, steps: list[Step]):
        """(matched keys, facts, linked passages as (id, source, text))."""
        s = self.settings
        names = question_entities(self.llm, question)
        keys = self.graph.match(names) if names else []
        steps.append(Step("entities", {"in_question": names, "matched_in_graph": keys}))
        facts = self.graph.neighborhood(keys, s.graph_hops, s.max_facts) if keys else []
        linked = self.graph.chunks_for(keys, s.graph_chunks) if keys and s.graph_chunks else []
        steps.append(
            Step(
                "graph",
                {
                    "hops": s.graph_hops,
                    "facts": [f"[G{i}] {fact_text(f)}" for i, f in enumerate(facts, 1)],
                    "linked_passages": [cid for cid, _, _ in linked],
                },
            )
        )
        return keys, facts, linked

    def vector_retrieve(self, question: str, steps: list[Step]) -> list[ScoredChunk]:
        hits = self.store.search(question, k=self.settings.top_k)
        steps.append(
            Step("retrieve", [(d.metadata.get("source", "?"), round(float(x), 4)) for d, x in hits])
        )
        return [
            ScoredChunk(
                chunk=Chunk(
                    id=d.metadata.get("chunk_id", "?"),
                    text=d.page_content,
                    source=d.metadata.get("source", "?"),
                    metadata={**d.metadata, "via": "vector"},
                ),
                score=float(x),
            )
            for d, x in hits
        ]

    # ------------------------------------------------------------------ entry

    def answer(self, question: str, mode: str | None = None) -> RAGResult:
        mode = mode or self.settings.retrieval_mode
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.store.count() == 0 and self.graph.stats()["chunks"] == 0:
            return RAGResult(answer=EMPTY_INDEX_MSG, sources=[], steps=[], question=question)

        steps: list[Step] = []
        keys, facts, linked = [], [], []
        if mode in ("hybrid", "graph"):
            keys, facts, linked = self.graph_retrieve(question, steps)
        sources = self.vector_retrieve(question, steps) if mode in ("hybrid", "vector") else []
        by_id = {s.chunk.id: s for s in sources}
        for cid, source, text in linked:
            if cid in by_id:
                by_id[cid].chunk.metadata["via"] = "vector+graph"
            else:
                chunk = Chunk(id=cid, text=text, source=source, metadata={"via": "graph"})
                sources.append(ScoredChunk(chunk=chunk, score=0.0))
                by_id[cid] = sources[-1]

        result = RAGResult(
            answer=NO_ANSWER,
            sources=sources,
            steps=steps,
            question=question,
            mode=mode,
            entities=keys,
            facts=facts,
        )
        if not facts and not sources:  # nothing to ground on: don't pay for a guess
            steps.append(Step("generate", "skipped: no graph facts and no passages"))
            return result

        user = ""
        if facts:
            user += "Knowledge-graph facts:\n" + "\n".join(
                f"[G{i}] {fact_text(f)}" for i, f in enumerate(facts, 1)
            )
            user += "\n\n"
        if sources:
            user += "Passages:\n" + "\n\n".join(
                f"[{i}] (source: {s.chunk.source})\n{s.chunk.text}"
                for i, s in enumerate(sources, 1)
            )
            user += "\n\n"
        user += f"Question: {question}"
        result.answer = self.llm.complete(ANSWER_SYSTEM, user).strip()
        steps.append(Step("generate", {"model": self.llm.model, "prompt": user}))
        return result

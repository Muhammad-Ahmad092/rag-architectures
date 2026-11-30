"""HyDE RAG: retrieve with the embedding of a *hypothetical answer*, not of the question.

Questions and documents look different: "When can customers get help?" shares few words
(and less embedding space) with "Support is open 24/7 at …". HyDE (Gao et al., 2022,
"Precise Zero-Shot Dense Retrieval without Relevance Labels") asks the LLM to write a
plausible answer passage first, embeds that, and searches with it. The draft may be wrong
in its facts; it only has to *look like* the documents that hold the real answer.

Per question:

1. the LLM writes ``HYDE_NUM_DOCS`` hypothetical passages (sampled at ``HYDE_TEMPERATURE``);
2. their document embeddings (plus the question's own query embedding when
   ``HYDE_INCLUDE_QUERY``) are averaged and L2-normalised into one search vector;
3. top-k chunks are retrieved with that vector;
4. the answer is generated from the retrieved chunks **only**: the drafts are never shown
   to the answer step as evidence.

For comparison, the plain question-embedding retrieval is also run (no LLM call) and the
difference is shown under the hood.
"""

from __future__ import annotations

import math

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .config import Settings
from .embeddings import EmbedSpec, get_embeddings
from .llm import get_llm, model_name
from .models import Chunk, RAGResult, ScoredChunk, Step
from .vectorstore import StoreHandle, get_vector_store

EMPTY_INDEX_MSG = "Index is empty — click “Index DATA_DIR” or run: uv run python -m hyde_rag.ingest"

HYDE_SYSTEM = (
    "Write a short hypothetical passage (3-5 sentences) from an internal company document "
    "that would answer the user's question. Write it as the document would: specific, "
    "factual in tone, with plausible names, numbers and terms. If you do not know the "
    "facts, invent plausible ones: the passage is only used to search for the real "
    "documents and is never shown as an answer. Output only the passage."
)

ANSWER_SYSTEM = (
    "You answer questions about a company's documents. Use ONLY the numbered context "
    "below and cite the passages you used as [1], [2], ... If the context does not contain "
    'the answer, say: "I don\'t know based on the provided documents."\n\n'
    "Context:\n{context}"
)

HYDE_PROMPT = ChatPromptTemplate.from_messages([("system", HYDE_SYSTEM), ("human", "{question}")])
ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [("system", ANSWER_SYSTEM), ("human", "{question}")]
)


def hyde_vector(vectors: list[list[float]]) -> list[float]:
    """Mean of the vectors, L2-normalised (cosine search expects unit vectors)."""
    dim = len(vectors[0])
    mean = [sum(v[i] for v in vectors) / len(vectors) for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in mean)) or 1.0
    return [x / norm for x in mean]


def _hits(hits) -> list[tuple[str, float]]:
    return [(d.metadata.get("source", "?"), round(float(s), 4)) for d, s in hits]


class HydeRAG:
    def __init__(
        self,
        settings: Settings,
        embed_spec: EmbedSpec | None = None,
        store: StoreHandle | None = None,
        llm=None,
        hyde_llm=None,
    ):
        self.settings = settings
        self.embed_spec = embed_spec or get_embeddings(settings)
        self.store = store or get_vector_store(settings, self.embed_spec)
        self._llm = llm
        self._hyde_llm = hyde_llm

    @property
    def llm(self):
        if self._llm is None:  # lazy: an empty index never needs the API key
            self._llm = get_llm(self.settings)
        return self._llm

    @property
    def hyde_llm(self):
        """Same model, sampled warmer so several drafts differ. Injected ``llm`` is reused."""
        if self._hyde_llm is None:
            if self._llm is None:
                self._hyde_llm = get_llm(self.settings, temperature=self.settings.hyde_temperature)
            else:
                self._hyde_llm = self._llm
        return self._hyde_llm

    def draft(self, question: str) -> list[str]:
        chain = HYDE_PROMPT | self.hyde_llm | StrOutputParser()
        n = self.settings.hyde_num_docs
        drafts = chain.batch([{"question": question}] * n)
        return [d.strip() for d in drafts if d.strip()]

    def answer(
        self, question: str, use_hyde: bool = True, compare_baseline: bool = True
    ) -> RAGResult:
        if self.store.count() == 0:
            return RAGResult(answer=EMPTY_INDEX_MSG, sources=[], steps=[])
        k = self.settings.top_k
        steps: list[Step] = []
        drafts: list[str] = []

        if use_hyde:
            drafts = self.draft(question)
            steps.append(
                Step("hypothetical", {"model": model_name(self.hyde_llm), "drafts": drafts})
            )
            vectors = self.embed_spec.model.embed_documents(drafts) if drafts else []
            include_query = self.settings.hyde_include_query or not drafts
            if include_query:  # an empty draft falls back to the plain question
                vectors.append(self.embed_spec.model.embed_query(question))
            steps.append(
                Step(
                    "embed",
                    {"vectors_averaged": len(vectors), "include_query": include_query},
                )
            )
            hits = self.store.search_by_vector(hyde_vector(vectors), k=k)
            steps.append(Step("retrieve", _hits(hits)))
            if compare_baseline:
                base = self.store.search(question, k=k)
                hyde_ids = {d.metadata.get("chunk_id") for d, _ in hits}
                base_ids = {d.metadata.get("chunk_id") for d, _ in base}
                steps.append(
                    Step(
                        "baseline",
                        {
                            "query_only": _hits(base),
                            "overlap": len(hyde_ids & base_ids),
                            "new_from_hyde": [
                                d.metadata.get("source", "?")
                                for d, _ in hits
                                if d.metadata.get("chunk_id") not in base_ids
                            ],
                        },
                    )
                )
        else:
            steps.append(Step("hypothetical", {"skipped": "HyDE off"}))
            hits = self.store.search(question, k=k)
            steps.append(Step("retrieve", _hits(hits)))

        context = "\n\n".join(
            f"[{i}] (source: {d.metadata.get('source', '?')})\n{d.page_content}"
            for i, (d, _) in enumerate(hits, start=1)
        )
        messages = ANSWER_PROMPT.format_messages(context=context, question=question)
        steps.append(Step("prompt", "\n\n".join(f"[{m.type}] {m.content}" for m in messages)))
        answer = StrOutputParser().invoke(self.llm.invoke(messages)).strip()
        steps.append(Step("generate", {"model": model_name(self.llm)}))

        sources = [
            ScoredChunk(
                chunk=Chunk(
                    id=d.metadata.get("chunk_id", "?"),
                    text=d.page_content,
                    source=d.metadata.get("source", "?"),
                    metadata=dict(d.metadata),
                ),
                score=float(s),
            )
            for d, s in hits
        ]
        return RAGResult(answer=answer, sources=sources, steps=steps, hypothetical=drafts)

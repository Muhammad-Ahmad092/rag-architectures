"""Speculative RAG: guess the next question and do its retrieval before it is asked.

Conversations are predictable: after "Which firmware fixed INC-2041?" people tend to ask
who wrote the postmortem, which customer was affected, and so on. After each answer this
pipeline:

1. returns the answer immediately;
2. in the background (an asyncio task on its own event-loop thread) asks the LLM for the
   ``NUM_FOLLOWUPS`` most likely next questions, embeds them, and retrieves for all of
   them **concurrently**. In ``PREFETCH_MODE=answer`` it also pre-generates their answers,
   concurrently;
3. stores the results in an LRU ``PrefetchCache``.

When the next question matches a prediction (exactly, or by cosine >= ``CACHE_THRESHOLD``),
it is a **cache hit**: retrieval is skipped, and so is generation in ``answer`` mode.
The speculative work runs while the user reads and types, so a hit removes that latency
from their critical path. A miss costs nothing extra on the critical path; the
speculation's own cost is paid in the background either way.

This uses the prefetching definition (predict and prefetch follow-ups). The separate
drafter/verifier "Speculative RAG" paper (Wang et al., 2024) is a different technique;
see the README.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from concurrent.futures import Future

from .cache import Entry, PrefetchCache, normalise
from .config import Settings
from .embeddings import Embedder, get_embedder
from .llm import get_llm
from .models import RAGResult, ScoredChunk, Step
from .vectorstore import VectorStore, get_vector_store

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages provided.\n"
    "Cite the passages you used with their numbers in square brackets, like [n].\n"
    'If the answer is not in the context, say "I don\'t know based on the provided documents."\n'
    "Be concise."
)
PREDICT_SYSTEM = (
    "You predict what a user will ask next in a conversation about a company's internal "
    "documents. Given their last question and the answer they got, list the {n} most likely "
    "follow-up questions, each self-contained (no pronouns that need the history). "
    'Reply as JSON: {{"questions": ["...", "..."]}}'
)
EMPTY_INDEX_MSG = (
    "Index is empty — click “Index DATA_DIR” or run: uv run python -m speculative_rag.ingest"
)
_BULLET = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*")


def build_prompt(question: str, hits: list[ScoredChunk]) -> str:
    context = "\n\n".join(
        f"[{i}] ({h.chunk.source}) {h.chunk.text}" for i, h in enumerate(hits, start=1)
    )
    return f"Context:\n{context}\n\nQuestion: {question}"


def parse_followups(raw: str) -> list[str]:
    """JSON ``{"questions": [...]}`` or a bare list; falls back to one question per line."""
    text = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    if not text:
        return []
    try:
        data = json.loads(text)
        items = data.get("questions", []) if isinstance(data, dict) else data
        return [str(q).strip() for q in items if str(q).strip()]
    except (json.JSONDecodeError, AttributeError):
        lines = (_BULLET.sub("", line).strip() for line in text.splitlines())
        return [line for line in lines if line]


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


class SpeculativeRAG:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        llm=None,
        predictor=None,
    ):
        self.settings = settings
        self.embedder = embedder or get_embedder(settings)
        self.store = store or get_vector_store(settings, self.embedder.name, self.embedder.dim)
        self._llm, self._predictor = llm, predictor
        self.cache = PrefetchCache(settings.cache_size, settings.cache_threshold)
        self.last_prefetch: dict = {}
        self._suggestions: list[str] = []
        self._pending: Future | None = None
        # Embedding models and store clients are not all thread-safe; serialise them.
        self._io_lock = threading.Lock()
        # A private event loop on a daemon thread: answer() stays a plain sync call (Streamlit,
        # CLI) while speculative work keeps running after it returns.
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ models

    @property
    def llm(self):
        if self._llm is None:  # lazy: an empty index never needs the API key
            self._llm = get_llm(self.settings)
        return self._llm

    @property
    def predictor(self):
        if self._predictor is None:
            if self.settings.predict_model and self._llm is None:
                self._predictor = get_llm(self.settings, self.settings.predict_model)
            else:
                self._predictor = self.llm
        return self._predictor

    # ------------------------------------------------------------------ sync API

    def answer(self, question: str) -> RAGResult:
        return asyncio.run_coroutine_threadsafe(self._answer(question), self._loop).result()

    def prefetching(self) -> bool:
        return self._pending is not None and not self._pending.done()

    def wait_prefetch(self, timeout: float | None = None) -> bool:
        """Block until background speculation finishes; True if it finished in time."""
        if self._pending is None:
            return True
        try:
            self._pending.result(timeout=timeout)
        except TimeoutError:
            return False
        return True

    def suggestions(self) -> list[str]:
        return list(self._suggestions)

    def close(self, timeout: float = 5.0) -> None:
        """Let in-flight speculation finish (or cancel it), then stop the loop thread."""
        if not self.wait_prefetch(timeout=timeout) and self._pending is not None:
            self._pending.cancel()
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=timeout)

    # ------------------------------------------------------------------ blocking I/O

    async def _io(self, fn, *args):
        def run():
            with self._io_lock:
                return fn(*args)

        return await asyncio.to_thread(run)

    # ------------------------------------------------------------------ main path

    async def _answer(self, question: str) -> RAGResult:
        if await self._io(self.store.count) == 0:
            return RAGResult(answer=EMPTY_INDEX_MSG, sources=[], steps=[])
        steps: list[Step] = []
        t = time.perf_counter()
        vector = await self._io(self.embedder.embed_query, question)
        steps.append(Step("embed_query", {"embedder": self.embedder.name, "ms": _ms(t)}))

        found = self.cache.lookup(question, vector)
        answer = None
        if found:
            entry, sim = found
            hits = entry.hits
            reuse_answer = entry.answer is not None and sim >= self.settings.answer_reuse_threshold
            saved = ["retrieval"] + (["generation"] if reuse_answer else [])
            cache = {
                "hit": True,
                "matched": entry.question,
                "similarity": sim,
                "predicted_after": entry.source_question,
                "saved": saved,
            }
            answer = entry.answer if reuse_answer else None
            steps.append(Step("cache", cache))
        else:
            cache = {"hit": False}
            steps.append(
                Step("cache", {"hit": False, "cached_predictions": len(self.cache.entries())})
            )
            t = time.perf_counter()
            hits = await self._io(self.store.search, vector, self.settings.top_k)
            steps.append(
                Step(
                    "retrieve",
                    {"ms": _ms(t), "hits": [(h.chunk.id, round(h.score, 4)) for h in hits]},
                )
            )

        prompt = build_prompt(question, hits)
        steps.append(Step("prompt", prompt))
        if answer is None:
            t = time.perf_counter()
            answer = await self.llm.acomplete(SYSTEM_PROMPT, prompt)
            steps.append(Step("generate", {"model": self.llm.model, "ms": _ms(t)}))
        else:
            steps.append(Step("generate", {"model": self.llm.model, "ms": 0, "prefetched": True}))

        if self.settings.speculate:
            self._pending = asyncio.run_coroutine_threadsafe(
                self._prefetch(question, answer), self._loop
            )
            steps.append(
                Step(
                    "speculate",
                    {"scheduled": self.settings.num_followups, "mode": self.settings.prefetch_mode},
                )
            )
        return RAGResult(answer=answer.strip(), sources=hits, steps=steps, cache=cache)

    # ------------------------------------------------------------------ speculation

    async def _prefetch(self, question: str, answer: str) -> None:
        t = time.perf_counter()
        s = self.settings
        try:
            raw = await self.predictor.acomplete(
                PREDICT_SYSTEM.format(n=s.num_followups),
                f"Last question: {question}\nAnswer given: {answer}",
                json_mode=True,
            )
            seen, followups = {normalise(question)}, []
            for q in parse_followups(raw):
                if normalise(q) not in seen:
                    seen.add(normalise(q))
                    followups.append(q)
                if len(followups) == s.num_followups:
                    break
            self._suggestions = followups
            if not followups:
                self.last_prefetch = {"followups": [], "ms": _ms(t)}
                return
            vectors = await self._io(self.embedder.embed, followups)
            hit_lists = await asyncio.gather(
                *(self._io(self.store.search, v, s.top_k) for v in vectors)
            )
            answers: list[str | None] = [None] * len(followups)
            if s.prefetch_mode == "answer":
                answers = list(
                    await asyncio.gather(
                        *(
                            self.llm.acomplete(SYSTEM_PROMPT, build_prompt(q, h))
                            for q, h in zip(followups, hit_lists, strict=True)
                        )
                    )
                )
            for q, v, h, a in zip(followups, vectors, hit_lists, answers, strict=True):
                self.cache.put(
                    Entry(question=q, vector=v, hits=h, answer=a, source_question=question)
                )
            self.last_prefetch = {"followups": followups, "mode": s.prefetch_mode, "ms": _ms(t)}
        except Exception as exc:  # noqa: BLE001 - speculation must never break the main path
            self.last_prefetch = {"error": f"{type(exc).__name__}: {exc}"[:300], "ms": _ms(t)}

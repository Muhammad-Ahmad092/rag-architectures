"""Branched RAG: explore several readings of the question in parallel, then pick or merge.

An ambiguous or broad question ("Tell me about the Orion", "What changed in 3.4?") has
several reasonable interpretations, and one embedding-search query serves at most one of
them. Branched RAG:

1. **interpret**: the LLM proposes up to ``BRANCHES`` distinct interpretations, each with
   its own search query;
2. **branch** (fan-out, run *in parallel* with LangGraph ``Send``): each branch retrieves
   ``BRANCH_TOP_K`` passages with its query, drafts an answer for its interpretation,
   and scores how well its evidence answers the original question (0..1);
3. **decide**: drop branches below ``MIN_BRANCH_SCORE``. If the best beats the runner-up
   by ``SELECT_MARGIN``, **select** it and reuse its draft. Otherwise **merge** the viable
   branches into one answer over the union of their passages. No viable branch means
   "I don't know".

    interpret --Send--> branch(A) --\
              --Send--> branch(B) ----> decide --> (select) END
              --Send--> branch(C) --/          --> merge --> END
"""

from __future__ import annotations

import operator
import re
import threading
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from .config import Settings
from .embeddings import EmbedSpec, get_embeddings
from .llm import get_llm
from .models import Chunk, RAGResult, ScoredChunk, Step
from .vectorstore import StoreHandle, get_vector_store

EMPTY_INDEX_MSG = (
    "Index is empty — click “Index DATA_DIR” or run: uv run python -m branched_rag.ingest"
)
NO_ANSWER = "I don't know based on the provided documents."


class Interpretation(BaseModel):
    label: str = Field(description="2-4 word name for this reading of the question")
    query: str = Field(description="Search query for this reading")


class Interpretations(BaseModel):
    interpretations: list[Interpretation]


class BranchScore(BaseModel):
    score: float = Field(description="0 = evidence does not answer the question, 1 = fully")
    reason: str


INTERPRET_SYSTEM = (
    "A user asked a question about a company's internal documents (products, incidents, "
    "pricing, people, policies). List the distinct reasonable interpretations of the "
    "question, at most {n}, most likely first. Give each a short label and a search query "
    "worded the way the documents would phrase it. If the question is unambiguous, return "
    "one interpretation."
)
BRANCH_SYSTEM = (
    "Answer the question under the given interpretation, using ONLY the numbered passages "
    f'and citing them as [1], [2], ... If they do not answer it, say: "{NO_ANSWER}"'
)
SCORE_SYSTEM = (
    "Rate how well this branch's passages and draft answer the user's ORIGINAL question, "
    "from 0.0 (irrelevant or unsupported) to 1.0 (fully answered and grounded). Penalise "
    "interpretations the user very likely did not mean."
)
MERGE_SYSTEM = (
    "Several branches explored different interpretations of the question. Merge them into "
    "one answer: cover each interpretation the passages support, say which reading each "
    "part answers, and cite the numbered passages as [1], [2], ... Use ONLY the passages."
)
_CITE = re.compile(r"\s*\[\d+\]")


def decide(scores: list[float], margin: float, minimum: float) -> tuple[str, list[int]]:
    """Return ("select"|"merge"|"none", branch indices ordered best first)."""
    viable = sorted((i for i, s in enumerate(scores) if s >= minimum), key=lambda i: -scores[i])
    if not viable:
        return "none", []
    if len(viable) == 1 or scores[viable[0]] - scores[viable[1]] >= margin:
        return "select", viable[:1]
    return "merge", viable


def _passages(hits) -> str:
    return "\n\n".join(
        f"[{i}] (source: {d.metadata.get('source', '?')})\n{d.page_content}"
        for i, (d, _) in enumerate(hits, start=1)
    )


class State(TypedDict, total=False):
    question: str
    interpretations: list
    branches: Annotated[list, operator.add]  # parallel branches append here
    ranked: list  # branches sorted by index, for merge
    decision: str
    chosen: list
    answer: str
    knowledge: list
    trace: list


class BranchState(TypedDict):
    question: str
    index: int
    label: str
    query: str


class BranchedRAG:
    def __init__(
        self,
        settings: Settings,
        embed_spec: EmbedSpec | None = None,
        store: StoreHandle | None = None,
        llm=None,
    ):
        self.settings = settings
        self.embed_spec = embed_spec or get_embeddings(settings)
        self.store = store or get_vector_store(settings, self.embed_spec)
        self._llm = llm
        # Branches run on worker threads. LLM calls are the slow part and run concurrently;
        # store reads are serialised because not every local store client is thread-safe.
        self._store_lock = threading.Lock()
        self.graph = self._build()

    @property
    def llm(self):
        if self._llm is None:  # lazy: an empty index never needs the API key
            self._llm = get_llm(self.settings)
        return self._llm

    # ------------------------------------------------------------------ nodes

    def _interpret(self, state: State) -> State:
        n = self.settings.branches
        out = self.llm.judge(
            INTERPRET_SYSTEM.format(n=n), f"Question: {state['question']}", Interpretations
        )
        seen, items = set(), []
        for it in out.interpretations:
            key = it.query.strip().lower()
            if key and key not in seen:
                seen.add(key)
                items.append(
                    {
                        "label": it.label.strip() or f"reading {len(items) + 1}",
                        "query": it.query.strip(),
                    }
                )
            if len(items) == n:
                break
        if not items:
            items = [{"label": "as asked", "query": state["question"]}]
        return {"interpretations": items, "trace": [*state["trace"], Step("interpret", items)]}

    def _fan_out(self, state: State):
        return [
            Send("branch", {"question": state["question"], "index": i, **it})
            for i, it in enumerate(state["interpretations"])
        ]

    def _branch(self, b: BranchState) -> State:
        with self._store_lock:
            hits = self.store.search(b["query"], k=self.settings.branch_top_k)
        head = f"Interpretation: {b['label']} | search: {b['query']}"
        draft = self.llm.complete(
            BRANCH_SYSTEM,
            f"{head}\nQuestion: {b['question']}\n\nPassages:\n{_passages(hits)}",
        )
        g = self.llm.judge(
            SCORE_SYSTEM,
            f"{head}\nOriginal question: {b['question']}\n\nPassages:\n{_passages(hits)}"
            f"\n\nDraft answer:\n{draft}",
            BranchScore,
        )
        branch = {
            "index": b["index"],
            "label": b["label"],
            "query": b["query"],
            "hits": hits,
            "draft": draft.strip(),
            "score": min(1.0, max(0.0, float(g.score))),
            "reason": g.reason,
        }
        return {"branches": [branch]}

    def _decide(self, state: State) -> State:
        branches = sorted(state["branches"], key=lambda b: b["index"])  # completion order varies
        s = self.settings
        decision, chosen = decide(
            [b["score"] for b in branches], s.select_margin, s.min_branch_score
        )
        trace = list(state["trace"])
        for b in branches:
            detail = {k: b[k] for k in ("label", "query", "score", "reason", "draft")}
            detail["hits"] = [
                (d.metadata.get("source", "?"), round(float(x), 4)) for d, x in b["hits"]
            ]
            trace.append(Step("branch", detail))
        trace.append(
            Step(
                "decide",
                {
                    "decision": decision,
                    "chosen": [branches[i]["label"] for i in chosen],
                    "scores": {b["label"]: b["score"] for b in branches},
                    "margin": s.select_margin,
                    "min_branch_score": s.min_branch_score,
                },
            )
        )
        out: State = {"decision": decision, "chosen": chosen, "trace": trace}
        if decision == "none":
            out |= {"answer": NO_ANSWER, "knowledge": []}
        elif decision == "select":
            best = branches[chosen[0]]
            out |= {"answer": best["draft"], "knowledge": best["hits"]}
        out["ranked"] = branches
        return out

    def _merge(self, state: State) -> State:
        branches = state["ranked"]
        chosen = [branches[i] for i in state["chosen"]]
        knowledge, seen = [], set()
        for b in chosen:
            for doc, score in b["hits"]:
                cid = doc.metadata.get("chunk_id") or doc.page_content
                if cid not in seen:
                    seen.add(cid)
                    knowledge.append((doc, score))
        drafts = "\n\n".join(
            f"- {b['label']} (score {b['score']:.2f}): {_CITE.sub('', b['draft'])}" for b in chosen
        )
        user = (
            f"Question: {state['question']}\n\nPassages:\n{_passages(knowledge)}"
            f"\n\nBranch drafts:\n{drafts}"
        )
        answer = self.llm.complete(MERGE_SYSTEM, user)
        step = Step("merge", {"branches": [b["label"] for b in chosen], "prompt": user})
        return {"answer": answer, "knowledge": knowledge, "trace": [*state["trace"], step]}

    def _after_decide(self, state: State) -> str:
        return "merge" if state["decision"] == "merge" else END

    def _build(self):
        g = StateGraph(State)
        g.add_node("interpret", self._interpret)
        g.add_node("branch", self._branch)
        g.add_node("decide", self._decide)
        g.add_node("merge", self._merge)
        g.add_edge(START, "interpret")
        g.add_conditional_edges("interpret", self._fan_out, ["branch"])
        g.add_edge("branch", "decide")
        g.add_conditional_edges("decide", self._after_decide)
        g.add_edge("merge", END)
        return g.compile()

    # ------------------------------------------------------------------ entry

    def answer(self, question: str) -> RAGResult:
        if self.store.count() == 0:
            return RAGResult(answer=EMPTY_INDEX_MSG, sources=[], steps=[])
        state = self.graph.invoke({"question": question, "branches": [], "trace": []})
        chosen = set(state.get("chosen", []))
        cards = [
            {
                "label": d["label"],
                "query": d["query"],
                "score": d["score"],
                "reason": d["reason"],
                "draft": d["draft"],
                "hits": d["hits"],
                "chosen": i in chosen,
            }
            for i, d in enumerate([s.detail for s in state["trace"] if s.name == "branch"])
        ]
        sources = [
            ScoredChunk(
                chunk=Chunk(
                    id=d.metadata.get("chunk_id", "?"),
                    text=d.page_content,
                    source=d.metadata.get("source", "?"),
                    metadata=dict(d.metadata),
                ),
                score=float(x),
            )
            for d, x in state.get("knowledge", [])
        ]
        return RAGResult(
            answer=state["answer"].strip(),
            sources=sources,
            steps=state["trace"],
            verdict=state["decision"],
            branches=cards,
        )

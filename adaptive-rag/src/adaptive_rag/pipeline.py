"""Adaptive RAG: classify each question, then run the strategy it needs, and learn.

Adaptive-RAG (Jeong et al., 2024) routes by query complexity instead of running one
pipeline for everything:

* ``no_retrieval``: greetings, general knowledge. Answer directly, no search cost.
* ``single_step``: one fact in one place. Retrieve once, answer.
* ``multi_step``: facts that chain across documents ("who wrote the postmortem for the
  incident fixed in 3.4.2?"). Plan sub-questions, then for each: rewrite it with what
  is known so far, retrieve, answer. Synthesize at the end.

The paper trains a small classifier. Here an LLM router routes, and it **learns from
feedback**: 👍 / 👎 / "wrong route" is stored with the question's embedding, and the most
similar labelled past questions are injected as few-shot examples into the router prompt.
The UI shows which examples influenced each decision.

    route --no_retrieval--> direct ----------------------------> END
          --single_step---> retrieve -> generate -------------> END
          --multi_step----> plan -> step -> step ... -> synthesize -> END
"""

from __future__ import annotations

from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from .config import Settings
from .embeddings import EmbedSpec, get_embeddings
from .feedback import FeedbackStore
from .llm import get_llm
from .models import Chunk, RAGResult, ScoredChunk, Step
from .vectorstore import StoreHandle, get_vector_store

EMPTY_INDEX_MSG = (
    "Index is empty — click “Index DATA_DIR” or run: uv run python -m adaptive_rag.ingest"
)
NO_ANSWER = "I don't know based on the provided documents."
RouteName = Literal["no_retrieval", "single_step", "multi_step"]


class Route(BaseModel):
    route: RouteName
    reason: str


class Plan(BaseModel):
    sub_questions: list[str] = Field(description="Ordered sub-questions, each answerable by search")


ROUTER_SYSTEM = (
    "Route the user's question about a company's internal documents to a strategy:\n"
    "- no_retrieval: greetings, thanks, or general knowledge that needs no company documents\n"
    "- single_step: one fact likely stated in one document\n"
    "- multi_step: needs facts from several documents chained together, comparisons, "
    "or a fact that depends on another fact\n"
)
EXAMPLES_HEADER = (
    "\nExamples of past routing decisions confirmed or corrected by users "
    "(most similar first). Follow them for similar questions:\n"
)
DIRECT_SYSTEM = (
    "Answer the user's message briefly, without documents. If it needs the company's "
    "internal documents to answer, say you would need to search them."
)
ANSWER_SYSTEM = (
    "Answer the question using ONLY the numbered passages and cite them as [1], [2], ... "
    f'If they do not contain the answer, say: "{NO_ANSWER}"'
)
PLAN_SYSTEM = (
    "Break the question into {n} or fewer ordered sub-questions that can each be answered by "
    "searching the company's documents. Later sub-questions may depend on earlier answers."
)
RESOLVE_SYSTEM = (
    "Rewrite the next sub-question as a standalone search query, filling in names and "
    "values from the findings so far. Return only the query."
)
STEP_SYSTEM = (
    "You answer one step of a multi-step question. Use ONLY the numbered passages; be "
    f'brief. If they do not answer the sub-question, say: "{NO_ANSWER}"'
)
SYNTH_SYSTEM = (
    "Synthesize a final answer to the original question from the step findings, citing the "
    "numbered passages as [1], [2], ... Use ONLY the passages and findings."
)


def _numbered(hits) -> str:
    return "\n\n".join(
        f"[{i}] (source: {d.metadata.get('source', '?')})\n{d.page_content}"
        for i, (d, _) in enumerate(hits, start=1)
    )


class State(TypedDict, total=False):
    question: str
    route: str
    examples: list
    plan: list
    findings: list
    knowledge: list
    answer: str
    trace: list


class AdaptiveRAG:
    def __init__(
        self,
        settings: Settings,
        embed_spec: EmbedSpec | None = None,
        store: StoreHandle | None = None,
        llm=None,
        feedback_store: FeedbackStore | None = None,
    ):
        self.settings = settings
        self.embed_spec = embed_spec or get_embeddings(settings)
        self.store = store or get_vector_store(settings, self.embed_spec)
        self.feedback_store = feedback_store or FeedbackStore(settings.feedback_file)
        self._llm = llm
        self.graph = self._build()

    @property
    def llm(self):
        if self._llm is None:  # lazy: an empty index never needs the API key
            self._llm = get_llm(self.settings)
        return self._llm

    # ------------------------------------------------------------------ feedback

    def feedback(
        self, question: str, route_taken: str, rating: str, correct_route: str | None = None
    ):
        vector = self.embed_spec.model.embed_query(question)
        return self.feedback_store.add(question, vector, route_taken, rating, correct_route)

    # ------------------------------------------------------------------ nodes

    def _route(self, state: State) -> State:
        s = self.settings
        examples = []
        if s.router_examples:
            vector = self.embed_spec.model.embed_query(state["question"])
            examples = [
                {"question": r.question, "label": r.label, "similarity": sim}
                for r, sim in self.feedback_store.examples(
                    vector, s.router_examples, s.example_min_similarity
                )
            ]
        system = ROUTER_SYSTEM
        if examples:
            system += EXAMPLES_HEADER + "\n".join(
                f"- Question: {e['question']} -> route: {e['label']}" for e in examples
            )
        r = self.llm.judge(system, f"Question: {state['question']}", Route)
        step = Step("route", {"route": r.route, "reason": r.reason, "examples": examples})
        return {"route": r.route, "examples": examples, "trace": [*state["trace"], step]}

    def _direct(self, state: State) -> State:
        answer = self.llm.complete(DIRECT_SYSTEM, state["question"])
        return {"answer": answer, "knowledge": [], "trace": [*state["trace"], Step("direct", {})]}

    def _retrieve(self, state: State) -> State:
        hits = self.store.search(state["question"], k=self.settings.top_k)
        detail = [(d.metadata.get("source", "?"), round(float(x), 4)) for d, x in hits]
        return {"knowledge": hits, "trace": [*state["trace"], Step("retrieve", detail)]}

    def _generate(self, state: State) -> State:
        user = f"Passages:\n{_numbered(state['knowledge'])}\n\nQuestion: {state['question']}"
        answer = self.llm.complete(ANSWER_SYSTEM, user)
        step = Step("generate", {"model": self.llm.model, "prompt": user})
        return {"answer": answer, "trace": [*state["trace"], step]}

    def _plan(self, state: State) -> State:
        n = self.settings.max_steps
        plan = self.llm.judge(PLAN_SYSTEM.format(n=n), f"Question: {state['question']}", Plan)
        subs = [q.strip() for q in plan.sub_questions if q.strip()][:n] or [state["question"]]
        return {
            "plan": subs,
            "findings": [],
            "knowledge": [],
            "trace": [*state["trace"], Step("plan", subs)],
        }

    def _step(self, state: State) -> State:
        i = len(state["findings"])
        query = state["plan"][i]
        if i > 0:
            found = "\n".join(f"- {f['query']}: {f['answer']}" for f in state["findings"])
            query = (
                self.llm.complete(
                    RESOLVE_SYSTEM,
                    f"Original question: {state['question']}\nFindings so far:\n{found}\n"
                    f"Sub-question: {query}",
                ).strip()
                or query
            )
        hits = self.store.search(query, k=self.settings.top_k)
        answer = self.llm.complete(
            STEP_SYSTEM, f"Passages:\n{_numbered(hits)}\n\nSub-question: {query}"
        )
        finding = {
            "query": query,
            "answer": answer.strip(),
            "hits": [(d.metadata.get("source", "?"), round(float(x), 4)) for d, x in hits],
        }
        knowledge, seen = (
            list(state["knowledge"]),
            {d.metadata.get("chunk_id") for d, _ in state["knowledge"]},
        )
        for d, x in hits:
            if d.metadata.get("chunk_id") not in seen:
                seen.add(d.metadata.get("chunk_id"))
                knowledge.append((d, x))
        return {
            "findings": [*state["findings"], finding],
            "knowledge": knowledge,
            "trace": [*state["trace"], Step("step", finding)],
        }

    def _synthesize(self, state: State) -> State:
        found = "\n".join(
            f"{i}. {f['query']} -> {f['answer']}" for i, f in enumerate(state["findings"], 1)
        )
        user = (
            f"Original question: {state['question']}\n\nStep findings:\n{found}\n\n"
            f"Passages:\n{_numbered(state['knowledge'])}"
        )
        answer = self.llm.complete(SYNTH_SYSTEM, user)
        step = Step("synthesize", {"model": self.llm.model, "prompt": user})
        return {"answer": answer, "trace": [*state["trace"], step]}

    # ------------------------------------------------------------------ routing

    def _by_route(self, state: State) -> str:
        return {"no_retrieval": "direct", "single_step": "retrieve", "multi_step": "plan"}[
            state["route"]
        ]

    def _after_step(self, state: State) -> str:
        return "step" if len(state["findings"]) < len(state["plan"]) else "synthesize"

    def _build(self):
        g = StateGraph(State)
        for name, fn in [
            ("route", self._route),
            ("direct", self._direct),
            ("retrieve", self._retrieve),
            ("generate", self._generate),
            ("plan", self._plan),
            ("step", self._step),
            ("synthesize", self._synthesize),
        ]:
            g.add_node(name, fn)
        g.add_edge(START, "route")
        g.add_conditional_edges("route", self._by_route, ["direct", "retrieve", "plan"])
        g.add_edge("direct", END)
        g.add_edge("retrieve", "generate")
        g.add_edge("generate", END)
        g.add_edge("plan", "step")
        g.add_conditional_edges("step", self._after_step, ["step", "synthesize"])
        g.add_edge("synthesize", END)
        return g.compile()

    # ------------------------------------------------------------------ entry

    def answer(self, question: str) -> RAGResult:
        if self.store.count() == 0:
            return RAGResult(answer=EMPTY_INDEX_MSG, sources=[], steps=[], question=question)
        state = self.graph.invoke({"question": question, "trace": []}, {"recursion_limit": 50})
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
            verdict=state["route"],
            question=question,
            route_examples=state.get("examples", []),
        )

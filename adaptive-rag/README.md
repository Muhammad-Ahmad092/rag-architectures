# Adaptive RAG

**Classify each question, run the strategy it needs, and learn from feedback.** One pipeline for everything either wastes searches on "thanks!" or under-serves "who wrote the postmortem for the incident fixed in 3.4.2?". [Adaptive-RAG (Jeong et al., 2024)](https://arxiv.org/abs/2403.14403) routes by query complexity:

| Route | For | Strategy |
|---|---|---|
| 💬 `no_retrieval` | Greetings, thanks, general knowledge | Answer directly, with no search cost |
| 🔎 `single_step` | One fact in one place | Retrieve once, answer |
| 🪜 `multi_step` | Facts that chain across documents, comparisons | Plan sub-questions. For each: rewrite it with the findings so far, retrieve, answer. Then synthesize |

The paper trains a small classifier. Here an LLM router routes, and it **really learns**. Every 👍, 👎 and **"wrong route → better route"** in the UI is stored with the question's embedding, and the most similar *labelled* past questions are injected as **few-shot examples** into the router prompt. A correction changes how similar future questions are routed, with no retraining. The UI shows which past examples steered each decision. Built with **LangGraph** and **OpenAI** (`gpt-4o-mini`).

```mermaid
flowchart LR
    Q([question]) --> E[embed question]
    E --> FB[(feedback store)]
    FB -->|k most similar labelled examples| RT{route<br/>LLM + few-shot}
    RT -->|no_retrieval| D[direct answer] --> A([answer])
    RT -->|single_step| R[retrieve] --> G[generate] --> A
    RT -->|multi_step| P[plan sub-questions] --> S[step: resolve → retrieve → answer]
    S -->|more steps| S
    S --> SY[synthesize] --> A
    A -.->|👍 👎 wrong route| FB
```

## How the learning works

| Feedback | Stored as | Used as a router example? |
|---|---|---|
| 👍 | the route taken was right | ✅ labelled with the route taken |
| Wrong route → *better route* | the chosen route is right | ✅ labelled with the correction |
| 👎 | the answer was bad, right route unknown | ❌ stored for review only |

- **Retrieval of examples:** cosine similarity between the new question and stored ones. The top `ROUTER_EXAMPLES` (4) at or above `EXAMPLE_MIN_SIMILARITY` are used. If the same question was rated several times, the latest rating wins.
- **Threshold, measured:** with local `bge-small`, against the stored question "Who wrote the postmortem for the incident fixed in firmware 3.4.2?":

  | New question | Cosine |
  |---|---|
  | Who authored the postmortem of the bug fixed in 3.4.2? | 0.875 |
  | Which customer was hit by the incident fixed in 3.4.2? | 0.786 (also multi-hop: a good example) |
  | thanks! | 0.487 |
  | What does the X1 cost? | 0.452 |

  Unrelated questions still score about 0.45–0.5 on this model, so the default is **0.7**. Re-measure for your embedder.
- **Storage:** a JSON file (`FEEDBACK_FILE`), written atomically. A corrupt file is moved aside to `*.corrupt` and the app starts clean. Set `ROUTER_EXAMPLES=0` to switch learning off.
- **Proof:** `test_feedback_changes_future_routing`. The same question routes `single_step`, gets a "wrong route → multi_step" correction, and is then routed `multi_step`, with the example shown in the trace.

## What it adds over the earlier folders

| | Earlier folders | adaptive-rag |
|---|---|---|
| Strategy | Same pipeline for every question | **Chosen per question** (none / single / multi-step) |
| Multi-hop | Hope both documents land in top-k | **Iterative**: later sub-queries are rewritten with earlier findings, e.g. "fixed in 3.4.2" → "INC-2041" → "postmortem author" |
| Cost on easy questions | Full retrieval and prompt | `no_retrieval`: one LLM call, no search |
| Improves with use | No | **Yes**: user feedback becomes few-shot routing examples |

## Stack

| Part | Choice |
|---|---|
| Orchestration | **LangGraph** 1.x: conditional routing, a bounded step loop |
| LLM | **OpenAI** `gpt-4o-mini` (router and planner via structured output; step, synthesis and direct answers) |
| Feedback | JSON feedback store with embedding similarity (`feedback.py`) |
| Retrieval | LangChain vector-store integrations: `chroma` (default), `faiss`, `qdrant-local`, `lancedb`, `pinecone`, `qdrant-cloud`, `weaviate-cloud` |
| Embeddings | LangChain integrations: `openai`, `gemini` (768-d), `cohere`, `voyage`, `huggingface` (default `BAAI/bge-small-en-v1.5`, local) |
| UI | Streamlit: route badge, "past feedback that steered the router", step findings, 👍 / 👎 / wrong-route controls |

## Run

```bash
uv sync                               # default stack: HF embeddings + Chroma
cp .env.example .env                  # set OPENAI_API_KEY
uv run python -m adaptive_rag.ingest  # index ../sample_data
uv run streamlit run app.py
```

Try these:
- "thanks!" → `no_retrieval`
- "What does the S2 cost?" → `single_step`
- "Who wrote the postmortem for the incident fixed in firmware 3.4.2, and which customer did it affect?" → `multi_step`

Then correct a route and ask a similar question.

Optional extras: `uv sync --extra faiss`, `qdrant`, `lancedb`, `pinecone`, `weaviate`, `gemini`, `cohere`, `voyage`, or `--extra all`. With pip: `pip install -r requirements.txt` and `pip install -e .`.

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `OPENAI_API_KEY` | – | Required |
| `LLM_MODEL` | `gpt-4o-mini` | Router, planner, generator |
| `FEEDBACK_FILE` | `.feedback/feedback.json` | Git-ignored |
| `ROUTER_EXAMPLES` | `4` | Few-shot examples per routing decision (0 = learning off) |
| `EXAMPLE_MIN_SIMILARITY` | `0.7` | See the table above |
| `MAX_STEPS` | `3` | Sub-questions per multi-step plan (2–5) |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `huggingface` / provider default | `openai \| gemini \| cohere \| voyage \| huggingface` |
| `GEMINI_API_KEY` / `COHERE_API_KEY` / `VOYAGE_API_KEY` | – | That embedding provider |
| `VECTOR_STORE` | `chroma` | Local: `chroma \| faiss \| qdrant-local \| lancedb`; cloud: `pinecone \| qdrant-cloud \| weaviate-cloud` |
| `INDEX_DIR`, `DATA_DIR`, `TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP` | `.index`, `../sample_data`, `4`, `1000`, `150` | |
| `EVAL_LLM`, `ANTHROPIC_API_KEY`, `EVAL_JUDGE_MODEL` | `gpt-4o-mini`, –, `claude-sonnet-5-5` | Evaluation only |

## Tests

```bash
uv sync --extra all --extra dev
uv run pytest -q          # offline: bag-of-words embedding + scripted router/planner
uv run ruff check . && uv run ruff format --check .
```

`tests/test_pipeline.py` covers:
- Each route's exact node path and LLM calls.
- Multi-step resolving later sub-queries with earlier findings, and deduplicating sources.
- Plan capping, and the fallback when the plan is empty.
- **Feedback changing routing**, 👍 reinforcing a route against a drifting model, and dissimilar examples being filtered out.
- `ROUTER_EXAMPLES=0` disabling learning, and feedback persisting across pipelines.

`tests/test_feedback.py` covers labels per rating, validation, similarity ranking, latest-wins, persistence and corrupt-file recovery.

## Evaluation

```bash
uv sync --extra all --extra eval
uv run python eval/run_eval.py     # fair mode; needs OPENAI_API_KEY + ANTHROPIC_API_KEY
python ../scripts/compare.py       # refresh the root README table
```

Fair mode routes, plans and answers with the common `gpt-4o-mini`, with `bge-small` and `chroma`. The router starts from an **empty feedback store** (your saved feedback isn't used), so scores are reproducible. `results.json` records each question's route and node path. The shared set's two-hop questions exercise `multi_step`.

<!-- EVAL_RESULTS -->
_Not run yet. Run `eval/run_eval.py` with your keys._
<!-- /EVAL_RESULTS -->

## Limitations

- **The router can be wrong, and an LLM router costs one extra call.** The paper's trained classifier is cheaper; a misrouted multi-hop question goes `single_step` and misses the second hop until someone corrects it.
- **Feedback is trusted as given.** There is no per-user weighting or review, so one bad correction steers similar questions until it is overridden. Bad files can be inspected and edited by hand (plain JSON).
- **Multi-step is sequential**: steps × (resolve + retrieve + answer). That is fine for 2–3 hops and slow beyond.
- **No answer verification** on any route (see [self-rag](../self-rag/) and [corrective-rag](../corrective-rag/)).

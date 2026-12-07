"""Settings loaded from environment / ``.env``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

EmbeddingProvider = Literal["openai", "gemini", "cohere", "voyage", "huggingface"]
VectorStoreName = Literal[
    "chroma", "faiss", "qdrant-local", "lancedb", "pinecone", "qdrant-cloud", "weaviate-cloud"
]


class ConfigError(Exception):
    """Raised for user-fixable configuration problems (missing key, missing extra, ...)."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM (this folder: OpenAI; router, planner and generator; also openai embeddings)
    openai_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"

    # Router learning: past corrections become few-shot examples in the router prompt
    feedback_file: Path = Path(".feedback/feedback.json")
    router_examples: int = Field(4, ge=0, le=12)  # most similar corrected examples injected
    example_min_similarity: float = Field(0.7, ge=0.0, le=1.0)

    # Multi-step strategy
    max_steps: int = Field(3, ge=2, le=5)  # sub-questions in a multi-step plan

    # Other providers / eval judge
    anthropic_api_key: str | None = None
    gemini_api_key: str | None = None

    # Embeddings
    embedding_provider: EmbeddingProvider = "huggingface"
    embedding_model: str | None = None  # None -> provider default (see embeddings.py)
    cohere_api_key: str | None = None
    voyage_api_key: str | None = None

    # Vector store
    vector_store: VectorStoreName = "chroma"
    index_dir: Path = Path(".index")
    pinecone_api_key: str | None = None
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    weaviate_url: str | None = None
    weaviate_api_key: str | None = None

    # Data / retrieval
    data_dir: Path = Path("../sample_data")
    eval_questions: Path = Path("../sample_data/eval/questions.jsonl")
    top_k: int = 4
    chunk_size: int = 1000  # characters, RecursiveCharacterTextSplitter
    chunk_overlap: int = 150

    # Evaluation (fair mode): common generator + separate judge
    eval_llm: str = "gpt-4o-mini"
    eval_judge_model: str = "claude-sonnet-5-5"


def get_settings(**overrides) -> Settings:
    return Settings(**overrides)


def require(value: str | None, env_var: str) -> str:
    """Return ``value`` or raise a ConfigError naming the env var to set."""
    if not value:
        raise ConfigError(f"Set {env_var} in .env")
    return value


def import_extra(module: str, extra: str):
    """Import an optional dependency or raise a ConfigError naming the uv extra."""
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ConfigError(
            f"Missing optional dependency '{module}'. Install with: uv sync --extra {extra}"
        ) from exc

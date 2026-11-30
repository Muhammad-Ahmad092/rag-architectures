"""Plain data types shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    metadata: dict = field(default_factory=dict)


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


@dataclass
class Step:
    name: str
    detail: Any


@dataclass
class RAGResult:
    answer: str
    sources: list[ScoredChunk]
    steps: list[Step]
    question: str = ""
    mode: str = ""  # hybrid | graph | vector
    entities: list[str] = field(default_factory=list)  # graph entities matched to the question
    facts: list[tuple[str, str, str]] = field(default_factory=list)  # (source, RELATION, target)

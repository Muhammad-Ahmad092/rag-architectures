"""Thread-safe LRU cache of speculatively prefetched follow-ups.

A lookup matches the incoming question against the *predicted* questions: first an exact
match after normalising case and punctuation, then the best cosine similarity of the
question's embedding to a predicted question's embedding at or above ``threshold``.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from .models import ScoredChunk

_NON_WORD = re.compile(r"[^\w\s]")


def normalise(text: str) -> str:
    return " ".join(_NON_WORD.sub(" ", text.lower()).split())


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


@dataclass
class Entry:
    question: str  # the predicted follow-up
    vector: list[float]
    hits: list[ScoredChunk]
    answer: str | None = None  # pre-generated in PREFETCH_MODE=answer
    source_question: str = ""  # the question whose answer led to this prediction
    created: float = field(default_factory=time.time)


class PrefetchCache:
    def __init__(self, maxsize: int, threshold: float):
        self.maxsize, self.threshold = maxsize, threshold
        self._data: OrderedDict[str, Entry] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = self._misses = 0

    def put(self, entry: Entry) -> None:
        key = normalise(entry.question)
        with self._lock:
            self._data[key] = entry
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def lookup(self, question: str, vector: list[float]) -> tuple[Entry, float] | None:
        key = normalise(question)
        with self._lock:
            if key in self._data:
                found: tuple[str, float] | None = (key, 1.0)
            else:
                found = None
                for k, e in self._data.items():
                    sim = cosine(vector, e.vector)
                    if sim >= self.threshold and (found is None or sim > found[1]):
                        found = (k, sim)
            if found is None:
                self._misses += 1
                return None
            self._hits += 1
            self._data.move_to_end(found[0])
            return self._data[found[0]], round(found[1], 4)

    def entries(self) -> list[Entry]:
        with self._lock:
            return list(self._data.values())

    def stats(self) -> dict:
        with self._lock:
            return {"hits": self._hits, "misses": self._misses, "entries": len(self._data)}

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

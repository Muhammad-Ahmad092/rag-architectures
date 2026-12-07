"""Feedback store: how the router learns.

Every 👍 / 👎 / "wrong route" from the UI is saved to a JSON file with the question's
embedding. Records with a known correct route become **few-shot examples**:

* 👍 -> the route taken was right;
* "wrong route" -> the user's chosen route is right;
* 👎 -> the answer was bad, but the right route is unknown: stored, not used.

At routing time the router prompt gets the ``k`` most similar labelled examples, so a
correction changes how *similar* future questions are routed, with no retraining.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

ROUTES = ("no_retrieval", "single_step", "multi_step")
RATINGS = ("up", "down", "wrong_route")
_NON_WORD = re.compile(r"[^\w\s]")


def _norm(q: str) -> str:
    return " ".join(_NON_WORD.sub(" ", q.lower()).split())


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


@dataclass
class FeedbackRecord:
    question: str
    vector: list[float]
    route_taken: str
    rating: str
    correct_route: str | None = None
    ts: float = 0.0

    @property
    def label(self) -> str | None:
        if self.rating == "up":
            return self.route_taken
        if self.rating == "wrong_route":
            return self.correct_route
        return None


class FeedbackStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._records: list[FeedbackRecord] = self._load()

    def _load(self) -> list[FeedbackRecord]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return [FeedbackRecord(**r) for r in data]
        except (ValueError, TypeError):
            # keep the bad file for inspection, start clean rather than crash the app
            os.replace(self.path, self.path.with_name(self.path.name + ".corrupt"))
            return []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(r) for r in self._records]), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic: a crash never leaves half a file

    def add(
        self,
        question: str,
        vector: list[float],
        route_taken: str,
        rating: str,
        correct_route: str | None = None,
    ) -> FeedbackRecord:
        if route_taken not in ROUTES or rating not in RATINGS:
            raise ValueError(f"route must be one of {ROUTES}, rating one of {RATINGS}")
        if rating == "wrong_route" and (
            correct_route not in ROUTES or correct_route == route_taken
        ):
            raise ValueError("wrong_route needs a different, valid correct_route")
        rec = FeedbackRecord(
            question, list(vector), route_taken, rating, correct_route, time.time()
        )
        with self._lock:
            self._records.append(rec)
            self._save()
        return rec

    def examples(
        self, vector: list[float], k: int, min_similarity: float
    ) -> list[tuple[FeedbackRecord, float]]:
        """Most similar labelled records; the latest feedback per question wins."""
        with self._lock:
            latest: dict[str, FeedbackRecord] = {}
            for r in self._records:  # chronological, so later ones overwrite
                latest[_norm(r.question)] = r
        scored = [(r, round(_cosine(vector, r.vector), 4)) for r in latest.values() if r.label]
        scored = [(r, s) for r, s in scored if s >= min_similarity]
        scored.sort(key=lambda pair: -pair[1])
        return scored[:k]

    def stats(self) -> dict:
        with self._lock:
            records = list(self._records)
        counts = {rating: sum(r.rating == rating for r in records) for rating in RATINGS}
        return {
            "total": len(records),
            "examples": sum(r.label is not None for r in records),
            **counts,
        }

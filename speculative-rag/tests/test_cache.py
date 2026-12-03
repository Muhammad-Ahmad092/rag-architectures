from speculative_rag.cache import Entry, PrefetchCache


def _e(q, v, answer=None):
    return Entry(question=q, vector=v, hits=[], answer=answer)


def test_exact_match_ignores_case_and_punctuation():
    c = PrefetchCache(maxsize=4, threshold=0.99)
    c.put(_e("Who wrote the postmortem?", [1.0, 0.0]))
    entry, sim = c.lookup("who wrote the postmortem", [0.0, 1.0])  # vector unrelated
    assert entry.question == "Who wrote the postmortem?" and sim == 1.0


def test_semantic_match_above_threshold_only():
    c = PrefetchCache(maxsize=4, threshold=0.9)
    c.put(_e("a", [1.0, 0.0]))
    assert c.lookup("b", [0.95, 0.312])[0].question == "a"  # cosine ~0.95
    assert c.lookup("c", [0.6, 0.8]) is None  # cosine 0.6


def test_best_of_several_matches_wins():
    c = PrefetchCache(maxsize=4, threshold=0.5)
    c.put(_e("far", [0.6, 0.8]))
    c.put(_e("near", [0.99, 0.141]))
    assert c.lookup("q", [1.0, 0.0])[0].question == "near"


def test_lru_eviction_and_refresh():
    c = PrefetchCache(maxsize=2, threshold=0.99)
    c.put(_e("one", [1.0, 0.0]))
    c.put(_e("two", [0.0, 1.0]))
    c.lookup("one", [1.0, 0.0])  # touch -> most recent
    c.put(_e("three", [0.7, 0.7]))
    assert [e.question for e in c.entries()] == ["one", "three"]


def test_stats_count_hits_and_misses():
    c = PrefetchCache(maxsize=2, threshold=0.99)
    c.put(_e("one", [1.0, 0.0]))
    c.lookup("one", [1.0, 0.0])
    c.lookup("nope", [0.0, 1.0])
    assert c.stats() == {"hits": 1, "misses": 1, "entries": 1}


def test_clear():
    c = PrefetchCache(maxsize=2, threshold=0.5)
    c.put(_e("one", [1.0, 0.0]))
    c.clear()
    assert c.entries() == [] and c.lookup("one", [1.0, 0.0]) is None

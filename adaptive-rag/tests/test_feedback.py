import json

import pytest

from adaptive_rag.feedback import FeedbackStore


@pytest.fixture
def store(tmp_path):
    return FeedbackStore(tmp_path / "fb" / "feedback.json")


def test_thumbs_up_labels_the_route_taken(store):
    store.add("hi there", [1.0, 0.0], route_taken="no_retrieval", rating="up")
    ex = store.examples([1.0, 0.0], k=3, min_similarity=0.0)
    assert [(r.question, r.label) for r, _ in ex] == [("hi there", "no_retrieval")]


def test_wrong_route_labels_the_correction(store):
    store.add("who wrote it and when", [1.0, 0.0], "single_step", "wrong_route", "multi_step")
    assert store.examples([1.0, 0.0], 3, 0.0)[0][0].label == "multi_step"


def test_thumbs_down_is_stored_but_not_an_example(store):
    store.add("bad answer", [1.0, 0.0], "single_step", "down")
    assert store.examples([1.0, 0.0], 3, 0.0) == []
    assert store.stats() == {"total": 1, "examples": 0, "up": 0, "down": 1, "wrong_route": 0}


def test_wrong_route_requires_a_valid_correction(store):
    with pytest.raises(ValueError):
        store.add("q", [1.0], "single_step", "wrong_route", None)
    with pytest.raises(ValueError):
        store.add("q", [1.0], "single_step", "wrong_route", "single_step")
    with pytest.raises(ValueError):
        store.add("q", [1.0], "teleport", "up")


def test_examples_ranked_by_similarity_and_filtered(store):
    store.add("near", [0.9, 0.436], "multi_step", "up")
    store.add("far", [0.0, 1.0], "no_retrieval", "up")
    store.add("nearest", [1.0, 0.0], "single_step", "up")
    ex = store.examples([1.0, 0.0], k=5, min_similarity=0.5)
    assert [r.question for r, _ in ex] == ["nearest", "near"]
    assert store.examples([1.0, 0.0], k=1, min_similarity=0.0)[0][0].question == "nearest"


def test_latest_feedback_for_a_question_wins(store):
    store.add("Who leads S2?", [1.0, 0.0], "multi_step", "up")
    store.add("who leads s2", [1.0, 0.0], "multi_step", "wrong_route", "single_step")
    ex = store.examples([1.0, 0.0], 5, 0.0)
    assert len(ex) == 1 and ex[0][0].label == "single_step"


def test_persists_across_instances(tmp_path):
    path = tmp_path / "feedback.json"
    FeedbackStore(path).add("q", [1.0, 0.0], "single_step", "up")
    again = FeedbackStore(path)
    assert again.stats()["total"] == 1
    assert json.loads(path.read_text(encoding="utf-8"))[0]["question"] == "q"


def test_corrupt_file_is_set_aside_not_fatal(tmp_path):
    path = tmp_path / "feedback.json"
    path.write_text("{not json", encoding="utf-8")
    fb = FeedbackStore(path)
    assert fb.stats()["total"] == 0
    assert (tmp_path / "feedback.json.corrupt").exists()

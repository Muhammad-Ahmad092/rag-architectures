import pytest

from graph_rag.extraction import (
    Extraction,
    QuestionEntities,
    clean_name,
    clean_relation,
    extract,
    question_entities,
)


class ScriptedLLM:
    def __init__(self, payload):
        self.payload = payload
        self.seen = []

    def judge(self, system, user, schema):
        self.seen.append((system, user, schema))
        return schema(**self.payload)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("reports to", "REPORTS_TO"),
        ("Wrote-Postmortem For", "WROTE_POSTMORTEM_FOR"),
        ("  FIXES ", "FIXES"),
        ("!!!", "RELATED_TO"),
        ("x" * 60, "X" * 40),
    ],
)
def test_clean_relation(raw, expected):
    assert clean_relation(raw) == expected


def test_clean_name():
    assert clean_name('  "Priya   Raman". ') == "Priya Raman"


def test_extract_cleans_dedupes_and_drops_bad_relations():
    llm = ScriptedLLM(
        {
            "entities": [
                {"name": "Priya Raman", "type": "Person"},
                {"name": "priya raman", "type": "Person"},  # duplicate, other case
                {"name": " ", "type": "Person"},  # empty
            ],
            "relations": [
                {"source": "Priya Raman", "relation": "reports to", "target": "Lukas Brandt"},
                {"source": "priya raman", "relation": "REPORTS_TO", "target": "lukas brandt"},
                {"source": "INC-2041", "relation": "is", "target": "inc-2041"},  # self-loop
                {"source": "", "relation": "x", "target": "Y1"},  # empty endpoint
            ],
        }
    )
    entities, relations = extract(llm, "some passage")
    assert entities == [("Priya Raman", "Person")]
    assert relations == [("Priya Raman", "REPORTS_TO", "Lukas Brandt")]
    system, user, schema = llm.seen[0]
    assert schema is Extraction and "UPPER_SNAKE_CASE" in system and "some passage" in user


def test_question_entities_cleaned_and_unique():
    llm = ScriptedLLM({"entities": ["INC-2041", " INC-2041 ", "Priya Raman", ""]})
    assert question_entities(llm, "q") == ["INC-2041", "Priya Raman"]
    assert llm.seen[0][2] is QuestionEntities

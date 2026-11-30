import pytest

from graph_rag.config import ConfigError, get_settings
from graph_rag.graphstore import MemoryGraph, Neo4jGraph, get_graph_store, norm


def _seed(g):
    g.upsert(
        "c1",
        "release_notes.txt",
        [("INC-2041", "Incident"), ("Firmware 3.4.2", "Release")],
        [("Firmware 3.4.2", "FIXES", "INC-2041")],
    )
    g.upsert(
        "c2",
        "postmortem.docx",
        [("INC-2041", "Incident"), ("Priya Raman", "Person"), ("Halvorsen Logistics", "Customer")],
        [
            ("Priya Raman", "WROTE_POSTMORTEM_FOR", "INC-2041"),
            ("INC-2041", "AFFECTED", "Halvorsen Logistics"),
        ],
    )
    g.upsert(
        "c3",
        "org_chart.txt",
        [("Priya Raman", "Person"), ("Lukas Brandt", "Person")],
        [("Priya Raman", "REPORTS_TO", "Lukas Brandt")],
    )


@pytest.fixture
def g(tmp_path):
    graph = MemoryGraph(tmp_path / "graph.json")
    _seed(graph)
    return graph


def test_norm():
    assert norm("  Firmware   3.4.2 ") == "firmware 3.4.2"


def test_stats(g):
    assert g.stats() == {"entities": 5, "relations": 4, "chunks": 3}


def test_match_exact_case_insensitive_and_contains(g):
    assert g.match(["inc-2041"]) == ["inc-2041"]
    assert g.match(["Priya"]) == ["priya raman"]  # partial name, >= 4 chars
    assert g.match(["xy"]) == []  # too short to substring-match
    assert g.match(["nobody"]) == []


def test_one_hop_neighbourhood(g):
    triples = g.neighborhood(["firmware 3.4.2"], hops=1, limit=50)
    assert triples == [("Firmware 3.4.2", "FIXES", "INC-2041")]


def test_two_hops_connect_the_release_to_the_postmortem_author(g):
    triples = set(g.neighborhood(["firmware 3.4.2"], hops=2, limit=50))
    assert ("Priya Raman", "WROTE_POSTMORTEM_FOR", "INC-2041") in triples
    assert ("INC-2041", "AFFECTED", "Halvorsen Logistics") in triples
    assert ("Priya Raman", "REPORTS_TO", "Lukas Brandt") not in triples  # 3 hops away


def test_limit_caps_facts(g):
    assert len(g.neighborhood(["inc-2041"], hops=3, limit=2)) == 2


def test_chunks_for_entities_ranked_by_mentions(g):
    got = g.chunks_for(["inc-2041", "priya raman"], k=2)
    assert [(cid, src) for cid, src, _ in got] == [
        ("c2", "postmortem.docx"),
        ("c1", "release_notes.txt"),
    ]


def test_persists_and_resets(tmp_path, g):
    again = MemoryGraph(tmp_path / "graph.json")
    assert again.stats()["relations"] == 4
    again.reset()
    assert MemoryGraph(tmp_path / "graph.json").stats() == {
        "entities": 0,
        "relations": 0,
        "chunks": 0,
    }


def test_relation_endpoints_become_entities(tmp_path):
    graph = MemoryGraph(tmp_path / "g.json")
    graph.upsert("c9", "x.txt", [], [("Mei Tanaka", "LEADS", "Nimbus S2")])
    assert graph.match(["Nimbus S2"]) == ["nimbus s2"]


class FakeDriver:
    def __init__(self):
        self.queries = []

    def execute_query(self, query, parameters_=None, database_=None, **kw):
        self.queries.append((" ".join(query.split()), parameters_ or {}, database_))
        return [], None, None

    def close(self):
        pass


def test_neo4j_upsert_uses_merge_with_normalised_keys():
    d = FakeDriver()
    graph = Neo4jGraph(driver=d, database="neo4j")
    graph.upsert(
        "c1", "a.txt", [("INC-2041", "Incident")], [("Firmware 3.4.2", "FIXES", "INC-2041")]
    )
    q, params, db = d.queries[-1]
    assert "MERGE (c:Chunk {id: $chunk_id})" in q and "MERGE (a)-[r:REL {type: rel.type}]->(b)" in q
    assert params["entities"][0] == {"key": "inc-2041", "name": "INC-2041", "type": "Incident"}
    assert params["relations"][0]["src"] == "firmware 3.4.2" and db == "neo4j"


def test_neo4j_upsert_keeps_relations_when_entity_list_is_empty():
    """UNWIND over an empty list yields no rows and would silently drop the relations."""
    d = FakeDriver()
    Neo4jGraph(driver=d).upsert("c9", "x.txt", [], [("Mei Tanaka", "LEADS", "Nimbus S2")])
    q = d.queries[-1][0]
    assert "UNWIND" not in q
    assert "FOREACH (e IN $entities" in q and "FOREACH (rel IN $relations" in q


def test_neo4j_neighborhood_returns_nearest_facts_first():
    d = FakeDriver()
    Neo4jGraph(driver=d).neighborhood(["inc-2041"], hops=2, limit=5)
    q = d.queries[-1][0]
    assert "min(length(p)) AS dist" in q and "ORDER BY dist" in q
    assert q.index("ORDER BY dist") < q.index("LIMIT $limit")


def test_neo4j_hops_are_validated_integers():
    graph = Neo4jGraph(driver=FakeDriver(), database="neo4j")
    graph.neighborhood(["inc-2041"], hops=2, limit=10)
    assert "[:REL*1..2]" in graph.driver.queries[-1][0]
    with pytest.raises(ValueError):
        graph.neighborhood(["x"], hops=9, limit=10)


def test_get_graph_store(tmp_path):
    s = get_settings(_env_file=None, graph_store="memory", index_dir=tmp_path)
    assert isinstance(get_graph_store(s), MemoryGraph)
    with pytest.raises(ConfigError, match="NEO4J_PASSWORD"):
        get_graph_store(get_settings(_env_file=None, graph_store="neo4j", neo4j_password=None))

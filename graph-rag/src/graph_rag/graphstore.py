"""Knowledge-graph storage: Neo4j (default) or an in-memory graph persisted as JSON.

Model (both backends):

    (:Entity {key, name, type}) -[:REL {type, chunk}]-> (:Entity)
    (:Entity) -[:MENTIONED_IN]-> (:Chunk {id, source})

``key`` is the normalised name (lower-case, single spaces), so "INC-2041" and "inc-2041"
are one node. Relation types are stored as a property (Cypher cannot parameterise
relationship types, and extracted types are free text).
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter, deque
from pathlib import Path

from .config import ConfigError, Settings, require


def norm(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


class MemoryGraph:
    """Same model as the Neo4j backend; for tests, CI and running without Docker."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.entities: dict[str, dict] = {}
        self.relations: list[dict] = []
        self.mentions: dict[str, Counter] = {}
        self.chunks: dict[str, str] = {}
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.entities, self.relations = data["entities"], data["relations"]
            self.mentions = {k: Counter(v) for k, v in data["mentions"].items()}
            self.chunks = data["chunks"]

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "entities": self.entities,
                    "relations": self.relations,
                    "mentions": {k: dict(v) for k, v in self.mentions.items()},
                    "chunks": self.chunks,
                }
            ),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)

    def _entity(self, name: str, etype: str = "") -> str:
        key = norm(name)
        if key not in self.entities:
            self.entities[key] = {"name": name.strip(), "type": etype}
        elif etype and not self.entities[key]["type"]:
            self.entities[key]["type"] = etype
        return key

    def upsert(self, chunk_id: str, source: str, entities, relations, text: str = "") -> None:
        self.chunks[chunk_id] = {"source": source, "text": text}
        for name, etype in entities:
            key = self._entity(name, etype)
            self.mentions.setdefault(key, Counter())[chunk_id] += 1
        for src, rel, dst in relations:
            a, b = self._entity(src), self._entity(dst)
            for key in (a, b):
                self.mentions.setdefault(key, Counter())[chunk_id] += 1
            edge = {"src": a, "type": rel, "dst": b, "chunk": chunk_id}
            if not any((r["src"], r["type"], r["dst"]) == (a, rel, b) for r in self.relations):
                self.relations.append(edge)
        self._save()

    def match(self, names: list[str]) -> list[str]:
        found: list[str] = []
        for name in names:
            key = norm(name)
            if key in self.entities:
                hits = [key]
            elif len(key) >= 4:
                hits = [k for k in self.entities if key in k or (len(k) >= 4 and k in key)]
            else:
                hits = []
            found += [h for h in hits if h not in found]
        return found

    def neighborhood(self, keys: list[str], hops: int, limit: int) -> list[tuple[str, str, str]]:
        """Triples on paths of length <= hops from the seed entities (BFS, both directions)."""
        adjacency: dict[str, list[int]] = {}
        for i, r in enumerate(self.relations):
            adjacency.setdefault(r["src"], []).append(i)
            adjacency.setdefault(r["dst"], []).append(i)
        seen_nodes = set(keys)
        frontier = deque((k, 0) for k in keys)
        edges: list[int] = []
        while frontier:
            node, depth = frontier.popleft()
            if depth == hops:
                continue
            for i in adjacency.get(node, []):
                if i not in edges:
                    edges.append(i)
                r = self.relations[i]
                other = r["dst"] if r["src"] == node else r["src"]
                if other not in seen_nodes:
                    seen_nodes.add(other)
                    frontier.append((other, depth + 1))
        name = lambda k: self.entities[k]["name"]  # noqa: E731
        return [
            (
                name(self.relations[i]["src"]),
                self.relations[i]["type"],
                name(self.relations[i]["dst"]),
            )
            for i in edges[:limit]
        ]

    def chunks_for(self, keys: list[str], k: int) -> list[tuple[str, str, str]]:
        """(chunk id, source, text) of passages mentioning the entities, most mentions first."""
        counts: Counter = Counter()
        for key in keys:
            counts.update(self.mentions.get(key, {}))
        out = []
        for cid, _ in counts.most_common(k):
            c = self.chunks.get(cid, {})
            out.append((cid, c.get("source", "?"), c.get("text", "")))
        return out

    def stats(self) -> dict:
        return {
            "entities": len(self.entities),
            "relations": len(self.relations),
            "chunks": len(self.chunks),
        }

    def reset(self) -> None:
        self.entities, self.relations, self.mentions, self.chunks = {}, [], {}, {}
        self._save()

    def close(self) -> None:
        pass


class Neo4jGraph:
    """Neo4j backend via the official driver (``execute_query``)."""

    def __init__(self, driver=None, database: str = "neo4j", settings: Settings | None = None):
        if driver is None:
            from neo4j import GraphDatabase

            pwd = require(settings.neo4j_password, "NEO4J_PASSWORD")
            driver = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_username, pwd))
        self.driver, self.database = driver, database

    def _q(self, query: str, **params):
        records, _, _ = self.driver.execute_query(
            query, parameters_=params, database_=self.database
        )
        return records

    def upsert(self, chunk_id: str, source: str, entities, relations, text: str = "") -> None:
        ents = [{"key": norm(n), "name": n.strip(), "type": t} for n, t in entities]
        rels = [
            {
                "src": norm(a),
                "src_name": a.strip(),
                "type": r,
                "dst": norm(b),
                "dst_name": b.strip(),
            }
            for a, r, b in relations
        ]
        self._q(
            """
            MERGE (c:Chunk {id: $chunk_id}) SET c.source = $source, c.text = $text
            // FOREACH keeps the row alive: an empty entity list must not drop the relations
            FOREACH (e IN $entities |
              MERGE (n:Entity {key: e.key})
                ON CREATE SET n.name = e.name, n.type = e.type
                ON MATCH SET n.type = coalesce(n.type, e.type)
              MERGE (n)-[:MENTIONED_IN]->(c))
            FOREACH (rel IN $relations |
              MERGE (a:Entity {key: rel.src}) ON CREATE SET a.name = rel.src_name
              MERGE (b:Entity {key: rel.dst}) ON CREATE SET b.name = rel.dst_name
              MERGE (a)-[r:REL {type: rel.type}]->(b) SET r.chunk = $chunk_id
              MERGE (a)-[:MENTIONED_IN]->(c)
              MERGE (b)-[:MENTIONED_IN]->(c))
            """,
            chunk_id=chunk_id,
            source=source,
            text=text,
            entities=ents,
            relations=rels,
        )

    def match(self, names: list[str]) -> list[str]:
        keys = [norm(n) for n in names]
        rows = self._q(
            """
            MATCH (n:Entity)
            WHERE n.key IN $keys
               OR any(k IN $keys WHERE size(k) >= 4 AND (n.key CONTAINS k OR k CONTAINS n.key))
            RETURN n.key AS key
            """,
            keys=keys,
        )
        return [r["key"] for r in rows]

    def neighborhood(self, keys: list[str], hops: int, limit: int):
        if not isinstance(hops, int) or not 1 <= hops <= 3:
            raise ValueError("hops must be an integer 1..3")  # interpolated into Cypher below
        rows = self._q(
            f"""
            MATCH (s:Entity) WHERE s.key IN $keys
            MATCH p = (s)-[:REL*1..{hops}]-(:Entity)
            // every prefix of a path also matches, so the last edge + shortest length gives
            // each relation's distance from the seeds; nearest facts survive the LIMIT
            WITH last(relationships(p)) AS r, min(length(p)) AS dist
            RETURN startNode(r).name AS src, r.type AS type, endNode(r).name AS dst
            ORDER BY dist
            LIMIT $limit
            """,
            keys=keys,
            limit=limit,
        )
        return [(r["src"], r["type"], r["dst"]) for r in rows]

    def chunks_for(self, keys: list[str], k: int):
        rows = self._q(
            """
            MATCH (e:Entity)-[:MENTIONED_IN]->(c:Chunk) WHERE e.key IN $keys
            RETURN c.id AS id, c.source AS source, c.text AS text, count(*) AS n
            ORDER BY n DESC LIMIT $k
            """,
            keys=keys,
            k=k,
        )
        return [(r["id"], r["source"], r["text"] or "") for r in rows]

    def stats(self) -> dict:
        rows = self._q(
            """
            CALL () { MATCH (e:Entity) RETURN count(e) AS entities }
            CALL () { MATCH ()-[r:REL]->() RETURN count(r) AS relations }
            CALL () { MATCH (c:Chunk) RETURN count(c) AS chunks }
            RETURN entities, relations, chunks
            """
        )
        r = rows[0] if rows else {"entities": 0, "relations": 0, "chunks": 0}
        return {"entities": r["entities"], "relations": r["relations"], "chunks": r["chunks"]}

    def reset(self) -> None:
        self._q("MATCH (n) WHERE n:Entity OR n:Chunk DETACH DELETE n")

    def close(self) -> None:
        self.driver.close()


def get_graph_store(settings: Settings):
    if settings.graph_store == "memory":
        return MemoryGraph(Path(settings.index_dir) / "graph.json")
    if settings.graph_store == "neo4j":
        require(settings.neo4j_password, "NEO4J_PASSWORD")
        return Neo4jGraph(database=settings.neo4j_database, settings=settings)
    raise ConfigError(f"Unknown GRAPH_STORE '{settings.graph_store}'")

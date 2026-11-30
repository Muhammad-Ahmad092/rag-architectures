"""LLM extraction of entities and relations: from passages at ingest, from the question at query.

Structured output (pydantic schemas) keeps the graph clean. Relation types are normalised to
UPPER_SNAKE_CASE so "wrote postmortem for" and "WROTE_POSTMORTEM_FOR" become one edge type.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field


class Entity(BaseModel):
    name: str = Field(description="Full name exactly as written, e.g. 'Priya Raman', 'INC-2041'")
    type: str = Field(description="Person, Organization, Customer, Product, Release, Incident, ...")


class Relation(BaseModel):
    source: str = Field(description="Entity name")
    relation: str = Field(description="Short verb phrase in UPPER_SNAKE_CASE, e.g. REPORTS_TO")
    target: str = Field(description="Entity name")


class Extraction(BaseModel):
    entities: list[Entity]
    relations: list[Relation]


class QuestionEntities(BaseModel):
    entities: list[str] = Field(description="Named entities mentioned in the question")


EXTRACT_SYSTEM = (
    "Extract a knowledge graph from the passage. Entities: people, teams, companies, "
    "customers, products, models, releases/versions, incidents, tickets, places. Use each "
    "entity's full name as written. Relations: facts explicitly stated in the passage "
    "between two of those entities, as a short UPPER_SNAKE_CASE verb phrase (REPORTS_TO, "
    "FIXES, AFFECTED, LEADS, WROTE_POSTMORTEM_FOR, LOCATED_IN, PRICED_AT ...). Do not infer "
    "facts that are not stated. Return empty lists if there are none."
)
QUESTION_SYSTEM = (
    "List the named entities in the question (people, teams, companies, customers, "
    "products, releases/versions, incidents, tickets, places), each as written. Do not add "
    "generic words like 'firmware' or 'customer' unless they are part of a name."
)

Triple = tuple[str, str, str]


def clean_name(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip(" \t\"'`.,;:")


def clean_relation(relation: str) -> str:
    rel = re.sub(r"[^0-9A-Za-z]+", "_", relation).strip("_").upper()[:40].rstrip("_")
    return rel or "RELATED_TO"


def extract(llm, text: str) -> tuple[list[tuple[str, str]], list[Triple]]:
    """(entities as (name, type), relations as (source, RELATION, target)), cleaned."""
    out = llm.judge(EXTRACT_SYSTEM, f"Passage:\n{text}", Extraction)
    entities, seen = [], set()
    for e in out.entities:
        name = clean_name(e.name)
        if len(name) >= 2 and name.lower() not in seen:
            seen.add(name.lower())
            entities.append((name, e.type.strip()))
    relations, seen_rel = [], set()
    for r in out.relations:
        a, b = clean_name(r.source), clean_name(r.target)
        if len(a) < 2 or len(b) < 2 or a.lower() == b.lower():
            continue  # empty endpoint or self-loop
        triple = (a, clean_relation(r.relation), b)
        key = (a.lower(), triple[1], b.lower())
        if key not in seen_rel:
            seen_rel.add(key)
            relations.append(triple)
    return entities, relations


def question_entities(llm, question: str) -> list[str]:
    out = llm.judge(QUESTION_SYSTEM, f"Question: {question}", QuestionEntities)
    names = []
    for n in out.entities:
        name = clean_name(n)
        if name and name not in names:
            names.append(name)
    return names

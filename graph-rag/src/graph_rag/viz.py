"""Graphviz DOT for the facts used in an answer (rendered by ``st.graphviz_chart``)."""

from __future__ import annotations

from .graphstore import norm


def _q(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def subgraph_dot(facts: list[tuple[str, str, str]], seeds: list[str] = ()) -> str:
    """Directed graph of the facts; entities matched in the question are highlighted."""
    seed_keys = {norm(s) for s in seeds}
    nodes: list[str] = []
    for a, _, b in facts:
        for n in (a, b):
            if n not in nodes:
                nodes.append(n)
    lines = [
        "digraph G {",
        "  rankdir=LR;",
        '  node [shape=box, style="rounded,filled", fillcolor="#eef2f7", fontname="Helvetica"];',
        '  edge [fontname="Helvetica", fontsize=10];',
    ]
    for n in nodes:
        extra = ', fillcolor="#ffd966", penwidth=2' if norm(n) in seed_keys else ""
        lines.append(f"  {_q(n)} [label={_q(n)}{extra}];")
    for i, (a, rel, b) in enumerate(facts, 1):
        lines.append(f"  {_q(a)} -> {_q(b)} [label={_q(f'G{i} {rel}')}];")
    lines.append("}")
    return "\n".join(lines)

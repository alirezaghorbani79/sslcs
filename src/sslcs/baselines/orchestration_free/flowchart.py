"""Task-Oriented Flowchart (TOF): the knowledge representation of Orchestration-Free.

One flowchart with a subgraph per domain; typed nodes carry an intent descriptor and the dialogues
they were built from (their evidence), so they can be scored with the same coverage metrics as
skills.
"""

from enum import StrEnum
from typing import Self

from pydantic import model_validator

from sslcs.application.routing import RoutingUnit
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId


class NodeType(StrEnum):
    START = "start"
    PROMPT = "prompt"
    ACTION = "action"
    DECISION = "decision"
    OUTPUT = "output"
    REFLECTION = "reflection"
    END = "end"


class Node(Frozen):
    node_id: str
    type: NodeType
    description: str
    domain: str | None
    """``None`` for the global root."""
    evidence: tuple[TicketId, ...] = ()
    """Dialogues whose utterance pairs created or reused this node."""


class Edge(Frozen):
    source: str
    target: str
    label: str = ""


class Flowchart(Frozen):
    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        ids = [n.node_id for n in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate node ids")
        known = set(ids)
        dangling = [e for e in self.edges if e.source not in known or e.target not in known]
        if dangling:
            raise ValueError(f"edges to unknown nodes: {dangling[:3]}")
        return self

    def node(self, node_id: str) -> Node:
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        raise KeyError(node_id)

    def domains(self) -> list[str]:
        return sorted({n.domain for n in self.nodes if n.domain is not None})

    def intent_nodes(self) -> list[Node]:
        """Nodes derived from utterances (everything with evidence)."""
        return [n for n in self.nodes if n.evidence]

    def routing_units(self) -> list[RoutingUnit]:
        """One unit per intent node: its domain and intent descriptor.

        Start nodes and the placeholder branches of decision nodes carry no utterance and are
        not matchable knowledge, so they are not routing targets.
        """
        return [
            RoutingUnit(unit_id=n.node_id, texts=(f"{n.domain}: {n.description}",))
            for n in self.intent_nodes()
        ]

    def evidence(self) -> dict[str, tuple[TicketId, ...]]:
        return {n.node_id: n.evidence for n in self.intent_nodes()}


_SHAPES: dict[NodeType, tuple[str, str]] = {
    NodeType.DECISION: ("{", "}"),
    NodeType.REFLECTION: ("{", "}"),
    NodeType.START: ("([", "])"),
    NodeType.END: ("([", "])"),
}


def to_mermaid(flowchart: Flowchart) -> str:
    """Mermaid source, one subgraph per domain (the form Orchestration-Free gives the model)."""

    def label(text: str) -> str:
        return text.replace('"', "#quot;")

    def node_line(node: Node) -> str:
        left, right = _SHAPES.get(node.type, ("[", "]"))
        return f'{node.node_id}{left}"{label(node.description)}"{right}'

    lines = ["flowchart TD"]
    lines += [f"    {node_line(n)}" for n in flowchart.nodes if n.domain is None]
    for index, domain in enumerate(flowchart.domains()):
        lines.append(f'    subgraph d{index}["{label(domain)}"]')
        lines += [f"        {node_line(n)}" for n in flowchart.nodes if n.domain == domain]
        lines.append("    end")
    for edge in flowchart.edges:
        arrow = f'-->|"{label(edge.label)}"|' if edge.label else "-->"
        lines.append(f"    {edge.source} {arrow} {edge.target}")
    return "\n".join(lines) + "\n"

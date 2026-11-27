"""Iterative flowchart construction (Orchestration-Free, Section 4.1.2).

Psi places each selected dialogue in a domain; phi gives each utterance pair an intent descriptor.
A node with the same descriptor in the same domain is reused; otherwise a new node of the type
chosen by tau is created. Either way it is connected to the previous node.

Deviations from the released notebook: every new or reused node gets an edge from the previous
node (the notebook leaves decision, reflection and end nodes unconnected), and descriptors are
compared after trimming whitespace. Independent oracle calls run in parallel; assembly is
sequential and deterministic.
"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Final

from pydantic import Field

from sslcs.baselines.orchestration_free.flowchart import Edge, Flowchart, Node, NodeType
from sslcs.baselines.orchestration_free.oracles import (
    DomainAnswer,
    IntentAnswer,
    NodeTypeAnswer,
    Oracle,
    domain_prompt,
    intent_prompt,
    node_type_prompt,
)
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId

ROOT: Final = "ROOT"
FALLBACK_DOMAIN: Final = "general"


class Dialogue(Frozen):
    dialogue_id: TicketId
    pairs: Annotated[tuple[tuple[str, str], ...], Field(min_length=1)]
    """(customer utterance, agent response) pairs, in order."""


def _slug(domain: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in domain.upper())


class _Builder:
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {
            ROOT: Node(
                node_id=ROOT, type=NodeType.START, description="Start: Begin dialogue", domain=None
            )
        }
        self.edges: list[Edge] = []
        self.by_intent: dict[tuple[str, str], str] = {}
        self.count = 0

    def edge(self, source: str, target: str, label: str = "") -> None:
        candidate = Edge(source=source, target=target, label=label)
        if candidate not in self.edges:
            self.edges.append(candidate)

    def domain_start(self, domain: str) -> str:
        node_id = f"{_slug(domain)}_START"
        if node_id not in self.nodes:
            self.nodes[node_id] = Node(
                node_id=node_id,
                type=NodeType.START,
                description=f"Start: Begin {domain} task",
                domain=domain,
            )
            self.edge(ROOT, node_id, domain)
        return node_id

    def add_evidence(self, node_id: str, dialogue: TicketId) -> None:
        node = self.nodes[node_id]
        if dialogue not in node.evidence:
            self.nodes[node_id] = node.model_copy(update={"evidence": (*node.evidence, dialogue)})

    def new_node(self, domain: str, intent: str, node_type: NodeType, dialogue: TicketId) -> str:
        self.count += 1
        node_id = f"{_slug(domain)}_N{self.count}"
        self.nodes[node_id] = Node(
            node_id=node_id,
            type=node_type,
            description=intent,
            domain=domain,
            evidence=(dialogue,),
        )
        self.by_intent[(domain, intent)] = node_id
        if node_type is NodeType.DECISION:
            for branch, text, kind in (
                ("YES", "Continue", NodeType.ACTION),
                ("NO", "Re-prompt", NodeType.PROMPT),
            ):
                branch_id = f"{node_id}_{branch}"
                self.nodes[branch_id] = Node(
                    node_id=branch_id, type=kind, description=text, domain=domain
                )
                self.edge(node_id, branch_id, branch.capitalize())
        elif node_type is NodeType.REFLECTION:
            self.edge(node_id, self.domain_start(domain), "No")
        return node_id

    def build(self) -> Flowchart:
        return Flowchart(nodes=tuple(self.nodes.values()), edges=tuple(self.edges))


def construct(
    dialogues: Sequence[Dialogue],
    domains: Sequence[str],
    oracle: Oracle,
    *,
    workers: int = 4,
) -> Flowchart:
    known = {d.strip().lower(): d.strip().lower() for d in domains}
    choices = sorted(known)

    def domain_of(dialogue: Dialogue) -> str:
        customer, agent = dialogue.pairs[0]
        answer = oracle.ask("domain", domain_prompt(customer, agent, choices), DomainAnswer)
        return known.get(answer.domain.strip().lower(), FALLBACK_DOMAIN)

    def intent_of(job: tuple[str, str, str]) -> str:
        customer, agent, domain = job
        return oracle.ask(
            "intent", intent_prompt(customer, agent, domain), IntentAnswer
        ).intent.strip()

    def type_of(key: tuple[str, str]) -> NodeType:
        domain, intent = key
        return oracle.ask("node_type", node_type_prompt(intent, domain), NodeTypeAnswer).node_type

    with ThreadPoolExecutor(max_workers=workers) as pool:
        dialogue_domains = list(pool.map(domain_of, dialogues))
        jobs = [
            (customer, agent, domain)
            for dialogue, domain in zip(dialogues, dialogue_domains, strict=True)
            for customer, agent in dialogue.pairs
        ]
        intents = list(pool.map(intent_of, jobs))
        # (domain, intent) pairs that need a new node, in dialogue order
        new_keys: list[tuple[str, str]] = []
        for (_, _, domain), intent in zip(jobs, intents, strict=True):
            if (domain, intent) not in new_keys:
                new_keys.append((domain, intent))
        types = list(pool.map(type_of, new_keys))
    node_types = dict(zip(new_keys, types, strict=True))

    builder = _Builder()
    position = 0
    for dialogue, domain in zip(dialogues, dialogue_domains, strict=True):
        current = builder.domain_start(domain)
        pair_intents = intents[position : position + len(dialogue.pairs)]
        position += len(dialogue.pairs)
        for intent in pair_intents:
            existing = builder.by_intent.get((domain, intent))
            if existing is not None:
                builder.add_evidence(existing, dialogue.dialogue_id)
                builder.edge(current, existing)
                current = existing
                continue
            node_type = node_types[(domain, intent)]
            node_id = builder.new_node(domain, intent, node_type, dialogue.dialogue_id)
            builder.edge(current, node_id)
            current = node_id
            if node_type is NodeType.END:
                break  # the dialogue has reached its conclusion
    return builder.build()

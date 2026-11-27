import re
import threading
from itertools import pairwise

import pytest
from pydantic import BaseModel, ValidationError

from sslcs.application.teacher import Teacher
from sslcs.baselines.orchestration_free.construction import (
    FALLBACK_DOMAIN,
    ROOT,
    Dialogue,
    construct,
)
from sslcs.baselines.orchestration_free.flowchart import (
    Edge,
    Flowchart,
    Node,
    NodeType,
    to_mermaid,
)
from sslcs.baselines.orchestration_free.oracles import (
    ChatOracle,
    DomainAnswer,
    IntentAnswer,
    NodeTypeAnswer,
    OracleError,
    TeacherOracle,
    domain_prompt,
    intent_prompt,
    node_type_prompt,
)
from sslcs.domain.ids import TicketId
from sslcs.ports.llm import ChatOptions, ChatResponse
from tests.fakes import FakeChat, FakeTeacherBackend


class ScriptedOracle:
    """Domain = first keyword found; intent = 'Handle <keyword>'; node type from a table."""

    def __init__(self, types: dict[str, NodeType] | None = None) -> None:
        self.types = types or {}
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def ask[T: BaseModel](self, kind: str, prompt: str, output: type[T]) -> T:
        with self._lock:
            self.calls.append(kind)
        if kind == "domain":
            customer = re.search(r"Customer: '([^']*)'", prompt)
            assert customer is not None
            domain = "order" if "order" in customer.group(1).lower() else "unknown-domain"
            return output.model_validate({"domain": domain})
        if kind == "intent":
            customer = re.search(r"Customer: '([^']*)'", prompt)
            assert customer is not None
            words = customer.group(1).split()
            return output.model_validate({"intent": f"  Handle {words[0]} "})
        intent = re.search(r"Intent: '([^']*)'", prompt)
        assert intent is not None
        return output.model_validate(
            {"node_type": self.types.get(intent.group(1), NodeType.ACTION).value}
        )


def _dialogue(n: int, *pairs: tuple[str, str]) -> Dialogue:
    return Dialogue(dialogue_id=TicketId(f"d{n}"), pairs=pairs)


DOMAINS = ["ORDER", "Refund "]


def test_single_turn_dialogues_become_one_node_per_intent() -> None:
    dialogues = [
        _dialogue(1, ("cancel my order", "ok")),
        _dialogue(2, ("cancel order please", "sure")),
        _dialogue(3, ("track order", "here")),
    ]
    oracle = ScriptedOracle()
    chart = construct(dialogues, DOMAINS, oracle, workers=2)
    intent_nodes = chart.intent_nodes()
    assert [(n.description, n.evidence) for n in intent_nodes] == [
        ("Handle cancel", ("d1", "d2")),  # reused: same descriptor, same domain
        ("Handle track", ("d3",)),
    ]
    assert all(n.domain == "order" for n in intent_nodes)
    assert chart.domains() == ["order"]
    assert Edge(source=ROOT, target="ORDER_START", label="order") in chart.edges
    assert Edge(source="ORDER_START", target=intent_nodes[0].node_id) in chart.edges
    # one domain + one intent call per dialogue, one type call per NEW intent
    assert oracle.calls.count("domain") == 3
    assert oracle.calls.count("intent") == 3
    assert oracle.calls.count("node_type") == 2


def test_multi_turn_flow_and_node_types() -> None:
    oracle = ScriptedOracle(
        {
            "Handle is": NodeType.DECISION,
            "Handle bye": NodeType.END,
            "Handle check": NodeType.REFLECTION,
        }
    )
    dialogue = _dialogue(
        1,
        ("order something", "what?"),
        ("is it valid", "yes"),
        ("check goals", "done"),
        ("bye now", "bye"),
        ("never processed", "-"),
    )
    chart = construct([dialogue], DOMAINS, oracle)
    nodes = {n.description: n for n in chart.nodes}
    decision = nodes["Handle is"]
    assert decision.type is NodeType.DECISION
    assert {"Continue", "Re-prompt"} <= set(nodes)
    assert (
        Edge(source=decision.node_id, target=f"{decision.node_id}_YES", label="Yes") in chart.edges
    )
    reflection = nodes["Handle check"]
    assert Edge(source=reflection.node_id, target="ORDER_START", label="No") in chart.edges
    assert nodes["Handle bye"].type is NodeType.END
    assert "Handle never" not in nodes  # processing stops at an end node
    chain = [
        nodes["Handle order"].node_id,
        decision.node_id,
        reflection.node_id,
        nodes["Handle bye"].node_id,
    ]
    for source, target in pairwise(chain):
        assert Edge(source=source, target=target) in chart.edges
    # placeholders and starts are not routing targets
    assert [u.unit_id for u in chart.routing_units()] == [n.node_id for n in chart.intent_nodes()]
    assert chart.routing_units()[0].texts == ("order: Handle order",)
    assert chart.evidence()[nodes["Handle bye"].node_id] == ("d1",)


def test_unknown_domain_falls_back() -> None:
    chart = construct([_dialogue(1, ("hello there", "hi"))], DOMAINS, ScriptedOracle())
    assert chart.intent_nodes()[0].domain == FALLBACK_DOMAIN


def test_reused_node_gets_incoming_edge_from_new_context() -> None:
    oracle = ScriptedOracle()
    dialogues = [
        _dialogue(1, ("order a", "x"), ("pay now", "y")),
        _dialogue(2, ("order b", "x"), ("track it", "z"), ("pay now", "y")),
    ]
    chart = construct(dialogues, DOMAINS, oracle)
    by_text = {n.description: n.node_id for n in chart.intent_nodes()}
    assert Edge(source=by_text["Handle track"], target=by_text["Handle pay"]) in chart.edges
    assert chart.node(by_text["Handle pay"]).evidence == ("d1", "d2")


def test_deterministic_regardless_of_workers() -> None:
    dialogues = [_dialogue(i, (f"order {w}", "ok")) for i, w in enumerate("abcabd")]
    assert construct(dialogues, DOMAINS, ScriptedOracle(), workers=1) == construct(
        dialogues, DOMAINS, ScriptedOracle(), workers=4
    )


def test_flowchart_validation_and_lookup() -> None:
    node = Node(node_id="a", type=NodeType.ACTION, description="x", domain="d")
    with pytest.raises(ValidationError, match="duplicate node ids"):
        Flowchart(nodes=(node, node), edges=())
    with pytest.raises(ValidationError, match="unknown nodes"):
        Flowchart(nodes=(node,), edges=(Edge(source="a", target="b"),))
    chart = Flowchart(nodes=(node,), edges=())
    assert chart.node("a") == node
    with pytest.raises(KeyError):
        chart.node("zz")


def test_mermaid() -> None:
    oracle = ScriptedOracle({"Handle is": NodeType.DECISION})
    chart = construct([_dialogue(1, ("order x", "?"), ('is "it" ok', "yes"))], DOMAINS, oracle)
    text = to_mermaid(chart)
    assert text.startswith('flowchart TD\n    ROOT(["Start: Begin dialogue"])')
    assert '    subgraph d0["order"]' in text
    assert '{"Handle is"}' in text
    assert '    ROOT -->|"order"| ORDER_START' in text
    assert "ORDER_N1 --> ORDER_N2" in text


def test_prompts_carry_the_needed_context() -> None:
    assert "Choose exactly one of: order, refund" in domain_prompt("c", "a", ["order", "refund"])
    assert "Domain: order" in intent_prompt("c", "a", "order")
    assert "capitalised verb" in intent_prompt("c", "a", "order")
    text = node_type_prompt("Cancel order", "order")
    for kind in NodeType:
        assert kind.value in text


def test_teacher_oracle() -> None:
    backend = FakeTeacherBackend([{"intent": "Cancel order"}])
    answer = TeacherOracle(Teacher(backend)).ask("intent", "prompt", IntentAnswer)
    assert answer.intent == "Cancel order"
    assert backend.requests[0][0].task == "of_intent"


def test_chat_oracle() -> None:
    chat = FakeChat(
        [
            ChatResponse(model="m", content='{"node_type": "output"}'),
            ChatResponse(model="m", content="not json"),
        ]
    )
    oracle = ChatOracle(chat, ChatOptions(reasoning_effort="none"))
    assert oracle.ask("node_type", "p", NodeTypeAnswer).node_type is NodeType.OUTPUT
    assert chat.calls[0].response_schema is not None
    assert chat.calls[0].options == ChatOptions(reasoning_effort="none", max_tokens=128)
    with pytest.raises(OracleError, match="node_type oracle returned"):
        oracle.ask("node_type", "p", NodeTypeAnswer)
    assert DomainAnswer(domain="x").domain == "x"


def test_repeated_intent_within_one_dialogue_counts_once() -> None:
    chart = construct([_dialogue(1, ("order x", "a"), ("order y", "b"))], DOMAINS, ScriptedOracle())
    (node,) = chart.intent_nodes()
    assert node.evidence == ("d1",)
    assert Edge(source=node.node_id, target=node.node_id) in chart.edges  # the flow loops back

"""The turn-based conversation agent: routing, skill sessions, chaining and hand-over."""

from collections.abc import Sequence

import pytest
from pydantic import JsonValue

from sslcs.application.routing import SkillRouter
from sslcs.application.runtime.conversation import (
    ANYTHING_ELSE,
    CLARIFY,
    GLAD_TO_HELP,
    GOODBYE,
    AgentAction,
    AgentText,
    AgentToolCall,
    ConversationAgent,
    ConversationState,
    CustomerTurn,
    Handoff,
    RequestReader,
    ToolTurn,
)
from sslcs.domain.trace import Outcome
from sslcs.ports.llm import Message
from sslcs.ports.runtime import ToolResult
from tests.application.test_runtime import (
    REFUND,
    ScriptChat,
    make_executor,
    make_order,
    make_tools,
)
from tests.fakes import KeywordEmbedder
from tests.helpers import example_skill

AUTH = example_skill("authenticate_customer")
HANDOFF = Handoff(tool="transfer_to_human_agents", message="YOU ARE BEING TRANSFERRED.")
CONFIRM = "Shall I refund order 7? (yes/no)"
FINAL = "[reply] Confirm the refund, quoting the refund id and the expected 5-7 business days."
EMBEDDER = KeywordEmbedder(["refund", "money", "email", "account", "login"])


def make_agent(
    chat: ScriptChat | None = None,
    order: dict[str, JsonValue] | None = None,
    reader: RequestReader | None = None,
    **options: int,
) -> tuple[ConversationAgent, ScriptChat]:
    chat = chat or ScriptChat()
    skills = [REFUND, AUTH]
    agent = ConversationAgent(
        skills,
        SkillRouter(skills, EMBEDDER),
        make_executor(make_tools(order), chat),
        route_threshold=0.5,
        handoff=HANDOFF,
        read_requests=reader,
        **options,
    )
    return agent, chat


class Backend:
    """Executes the agent's tool calls with the in-memory tools (the benchmark environment)."""

    def __init__(self, order: dict[str, JsonValue] | None = None) -> None:
        self.tools = make_tools(order)
        self.handoffs: list[dict[str, JsonValue]] = []

    def run(self, action: AgentToolCall) -> ToolTurn:
        if action.tool == HANDOFF.tool:
            self.handoffs.append(action.arguments)
            return ToolTurn(result=ToolResult(ok=True, output="Transfer successful"))
        return ToolTurn(result=self.tools.call(action.tool, action.arguments))


def _talk(
    agent: ConversationAgent, state: ConversationState, customer: list[str], backend: Backend
) -> list[AgentAction]:
    """Play a conversation: each customer line, then tool calls until the agent speaks."""
    actions: list[AgentAction] = []
    for line in customer:
        action = agent.respond(state, CustomerTurn(text=line))
        actions.append(action)
        while isinstance(action, AgentToolCall):
            action = agent.respond(state, backend.run(action))
            actions.append(action)
    return actions


def test_a_single_request_conversation() -> None:
    agent, _ = make_agent()
    state = agent.start("c1", history=[Message.assistant("Hi! How can I help you today?")])
    backend = Backend()
    actions = _talk(agent, state, ["please refund order 7", "yes, go ahead"], backend)
    assert actions == [
        AgentToolCall(tool="get_order", arguments={"order_id": "7"}),
        AgentText(text=CONFIRM),
        AgentToolCall(tool="refund_api", arguments={"order_id": "7"}),
        AgentText(text=FINAL),
    ]
    assert [m.content for m in state.history] == [
        "Hi! How can I help you today?",
        "please refund order 7",
        CONFIRM,
        "yes, go ahead",
        FINAL,
    ]
    (run,) = state.runs
    assert (run.skill_id, run.outcome) == ("request_refund", None)  # still waiting on a reply


def test_the_next_request_is_routed_to_the_next_skill_with_context() -> None:
    agent, chat = make_agent()
    state = agent.start("c2")
    backend = Backend()
    _talk(agent, state, ["please refund order 7", "yes, go ahead"], backend)
    chat.prompts.clear()
    actions = _talk(agent, state, ["also my account login fails, email me"], backend)
    assert [r.skill_id for r in state.runs] == ["request_refund", "authenticate_customer"]
    assert state.runs[0].outcome is Outcome.RESOLVED
    assert actions  # the new skill acted
    assert any("please refund order 7" in p for p in chat.prompts)  # earlier context is shown


def test_an_escalating_skill_hands_over_with_the_prescribed_message() -> None:
    agent, _ = make_agent(order=make_order(total=900))
    state = agent.start("c3")
    backend = Backend(order=make_order(total=900))
    actions = _talk(agent, state, ["please refund order 7"], backend)
    call, message = actions[-2:]
    assert isinstance(call, AgentToolCall)
    assert call.tool == "transfer_to_human_agents"
    assert str(call.arguments["summary"]).startswith("request_refund: policy")
    assert message == AgentText(text="YOU ARE BEING TRANSFERRED.")
    assert backend.handoffs == [call.arguments]
    assert state.runs[-1].outcome is Outcome.ESCALATED
    assert state.session is None


def test_an_unroutable_request_gets_one_question_then_a_hand_over() -> None:
    agent, _ = make_agent()
    state = agent.start("c4")
    backend = Backend()
    first = _talk(agent, state, ["hello there"], backend)
    assert first == [AgentText(text=CLARIFY)]
    second = _talk(agent, state, ["just chatting"], backend)
    assert second[-1] == AgentText(text="YOU ARE BEING TRANSFERRED.")
    assert backend.handoffs == [{"summary": "no skill handles the request: just chatting"}]
    assert [r.skill_id for r in state.runs] == [None, None]


def test_a_routed_request_resets_the_clarification_count() -> None:
    agent, _ = make_agent()
    state = agent.start("c5")
    backend = Backend()
    _talk(agent, state, ["hello there"], backend)
    _talk(agent, state, ["please refund order 7", "yes, go ahead"], backend)
    assert state.unrouted_in_a_row == 0


def test_chaining_stops_at_the_configured_limit() -> None:
    agent, _ = make_agent(max_chained_requests=0)
    state = agent.start("c6")
    backend = Backend()
    actions = _talk(agent, state, ["please refund order 7", "yes, go ahead", "thanks!"], backend)
    assert actions[-1] == AgentText(text=ANYTHING_ELSE)
    assert len(state.runs) == 1


def test_protocol_violations_are_errors() -> None:
    agent, _ = make_agent()
    state = agent.start("c7")
    with pytest.raises(RuntimeError, match="no tool call is pending"):
        agent.respond(state, ToolTurn(result=ToolResult(ok=True)))
    action = agent.respond(state, CustomerTurn(text="please refund order 7"))
    assert isinstance(action, AgentToolCall)
    with pytest.raises(RuntimeError, match="while a tool call is pending"):
        agent.respond(state, CustomerTurn(text="hello?"))


def test_the_router_must_rank_active_skills_only() -> None:
    with pytest.raises(ValueError, match="not active skills"):
        ConversationAgent(
            [REFUND],
            SkillRouter([REFUND, AUTH], EMBEDDER),
            make_executor(make_tools()),
            route_threshold=0.5,
            handoff=HANDOFF,
        )


def test_a_skill_is_not_started_a_third_time() -> None:
    agent, _ = make_agent()
    state = agent.start("c8")
    backend = Backend()
    request = "please refund order 7"
    _talk(agent, state, [request, "yes, go ahead"], backend)  # run 1
    _talk(agent, state, [request, "yes, go ahead"], backend)  # run 2 (chained)
    actions = _talk(agent, state, [request], backend)  # would be run 3
    assert actions[-1] == AgentText(text="YOU ARE BEING TRANSFERRED.")
    assert backend.handoffs == [
        {"summary": "request_refund already ran 2 times in this conversation"}
    ]
    assert [r.skill_id for r in state.runs] == ["request_refund"] * 3


class Reader:
    """A scripted request reader: message -> requests."""

    def __init__(self, answers: dict[str, list[str] | None]) -> None:
        self.answers = answers
        self.calls: list[str] = []

    def __call__(self, message: str, conversation: Sequence[Message]) -> list[str] | None:
        self.calls.append(message)
        return self.answers.get(message)


def test_a_message_with_two_requests_is_served_by_two_skills_in_turn() -> None:
    """The whole message routes to no skill; each of its requests does."""
    message = "refund order 7, and also my account login fails"
    reader = Reader({message: ["please refund order 7", "my account login fails"]})
    agent, chat = make_agent(reader=reader)
    state = agent.start("r1")
    backend = Backend()
    _talk(agent, state, [message, "yes, go ahead"], backend)
    assert [r.skill_id for r in state.runs] == ["request_refund"]
    assert list(state.queued) == ["my account login fails"]
    chat.prompts.clear()
    _talk(agent, state, ["great"], backend)  # the refund is done: the queued request runs
    assert [r.skill_id for r in state.runs] == ["request_refund", "authenticate_customer"]
    assert [r.request for r in state.runs] == ["please refund order 7", "my account login fails"]
    assert not state.queued
    assert reader.calls == [message]  # answers inside a skill are not read as new requests


def test_parts_for_the_same_skill_stay_one_request() -> None:
    """Exchanging two items of one order must stay one exchange (an order changes only once)."""
    message = "refund order 7 and give me my money back"
    reader = Reader({message: ["refund order 7", "give me my money back"]})
    agent, _ = make_agent(reader=reader)
    state = agent.start("r2")
    _talk(agent, state, [message], Backend())
    assert [r.request for r in state.runs] == [message]  # the customer's own words are routed
    assert not state.queued


def test_a_single_request_is_routed_in_the_customers_own_words() -> None:
    reader = Reader({"refund order 7 pls": ["The customer wants a refund for order 7."]})
    agent, _ = make_agent(reader=reader)
    state = agent.start("r3")
    _talk(agent, state, ["refund order 7 pls"], Backend())
    assert [r.request for r in state.runs] == ["refund order 7 pls"]


def test_thanks_gets_a_closing_line_not_a_skill() -> None:
    """Regression: "thank you, I'm all set" was routed into the order skill again."""
    reader = Reader({"thanks, all set": [], "bye!": [], "  ": [" "]})
    agent, _ = make_agent(reader=reader)
    state = agent.start("r4")
    backend = Backend()
    assert _talk(agent, state, ["thanks, all set"], backend) == [AgentText(text=GLAD_TO_HELP)]
    assert _talk(agent, state, ["bye!"], backend) == [AgentText(text=GOODBYE)]
    assert _talk(agent, state, ["  "], backend) == [AgentText(text=GOODBYE)]
    assert state.runs == []
    assert state.unrouted_in_a_row == 0


def test_without_an_answer_from_the_reader_the_message_is_routed_as_it_is() -> None:
    agent, _ = make_agent(reader=Reader({}))
    state = agent.start("r5")
    _talk(agent, state, ["please refund order 7"], Backend())
    assert [r.skill_id for r in state.runs] == ["request_refund"]


def test_a_hand_over_drops_the_queued_requests() -> None:
    message = "refund order 7, and also my account login fails"
    reader = Reader({message: ["please refund order 7", "my account login fails"]})
    agent, _ = make_agent(order=make_order(total=900), reader=reader)
    state = agent.start("r6")
    actions = _talk(agent, state, [message], Backend(order=make_order(total=900)))
    assert actions[-1] == AgentText(text="YOU ARE BEING TRANSFERRED.")
    assert not state.queued


def test_a_request_the_reader_misses_is_still_served() -> None:
    """Regression: the reader found no request in "I need to return my orders"."""
    reader = Reader({"please refund order 7": []})
    agent, _ = make_agent(reader=reader)
    state = agent.start("r7")
    _talk(agent, state, ["please refund order 7"], Backend())
    assert [r.skill_id for r in state.runs] == ["request_refund"]


def test_after_a_hand_over_the_agent_stays_out() -> None:
    """Regression: a customer who kept talking after a transfer got skills and transfers again."""
    agent, _ = make_agent(order=make_order(total=900))
    state = agent.start("r8")
    backend = Backend(order=make_order(total=900))
    _talk(agent, state, ["please refund order 7"], backend)
    assert state.handed_over
    later = _talk(agent, state, ["hello? please refund order 7"], backend)
    assert later == [AgentText(text="YOU ARE BEING TRANSFERRED.")]
    assert len(backend.handoffs) == 1
    assert len(state.runs) == 1

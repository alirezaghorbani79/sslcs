"""The conversation agent behind τ³-bench's interface, with its real messages and registry."""

import importlib
import uuid
from typing import Any

import pytest

from sslcs.adapters.bench.tau_agent import (
    RETAIL_HANDOFF,
    TauSkillAgent,
    register,
    to_assistant_message,
    to_history,
    to_turn,
)
from sslcs.application.runtime.conversation import (
    AgentError,
    AgentText,
    AgentToolCall,
    ConversationAgent,
    ConversationState,
    CustomerTurn,
    ToolTurn,
)
from sslcs.ports.runtime import ToolResult
from tests.application.test_conversation import make_agent

tau: Any = pytest.importorskip("tau2.data_model.message")
base_agent: Any = importlib.import_module("tau2.agent.base_agent")


def _tool(content: str, *, error: bool = False) -> Any:
    return tau.ToolMessage(
        id="call_1", role="tool", content=content, requestor="assistant", error=error
    )


def test_customer_and_tool_messages_become_turns() -> None:
    assert to_turn(tau.UserMessage(role="user", content="hi")) == CustomerTurn(text="hi")
    assert to_turn(_tool('{"status": "pending"}')) == ToolTurn(
        result=ToolResult(ok=True, output={"status": "pending"})
    )
    assert to_turn(_tool("Transfer successful")) == ToolTurn(
        result=ToolResult(ok=True, output="Transfer successful")
    )
    assert to_turn(_tool("Error: order not found", error=True)) == ToolTurn(
        result=ToolResult(ok=False, error="Error: order not found")
    )
    one = tau.MultiToolMessage(role="tool", tool_messages=[_tool('"ok"')])
    assert to_turn(one) == ToolTurn(result=ToolResult(ok=True, output="ok"))


def test_unexpected_messages_are_errors() -> None:
    two = tau.MultiToolMessage(role="tool", tool_messages=[_tool("1"), _tool("2")])
    with pytest.raises(ValueError, match="expected one tool result, got 2"):
        to_turn(two)
    with pytest.raises(TypeError, match="AssistantMessage"):
        to_turn(tau.AssistantMessage(role="assistant", content="x"))


def test_history_keeps_text_messages() -> None:
    greeting = tau.AssistantMessage(role="assistant", content="Hi! How can I help you today?")
    user = tau.UserMessage(role="user", content="hello")
    assert [(m.role.value, m.content) for m in to_history([greeting, user])] == [
        ("assistant", "Hi! How can I help you today?"),
        ("user", "hello"),
    ]
    assert to_history(None) == []


def test_actions_become_valid_tau_messages() -> None:
    text = to_assistant_message(AgentText(text="Which order?"))
    call = to_assistant_message(
        AgentToolCall(tool="get_order_details", arguments={"order_id": "#W1"})
    )
    for message in (text, call):
        valid, problem = base_agent.validate_message_format(message)
        assert valid, problem
    assert text.content == "Which order?"
    assert call.content is None
    (tool_call,) = call.tool_calls
    assert (tool_call.name, tool_call.arguments, tool_call.requestor) == (
        "get_order_details",
        {"order_id": "#W1"},
        "assistant",
    )
    assert tool_call.id.startswith("call_")
    other = to_assistant_message(AgentToolCall(tool="x", arguments={}))
    assert other.tool_calls[0].id != tool_call.id  # ids are unique


def test_the_retail_handoff_matches_the_policy() -> None:
    from sslcs.adapters.bench.tau import load_domain  # noqa: PLC0415

    policy = load_domain("retail").policy
    assert f"tool call to {RETAIL_HANDOFF.tool}" in policy
    assert f"'{RETAIL_HANDOFF.message}'" in policy


def test_registered_agent_runs_a_conversation_through_tau() -> None:
    registry: Any = importlib.import_module("tau2.registry").registry
    built: list[ConversationAgent] = []

    def build() -> ConversationAgent:
        agent, _ = make_agent()
        built.append(agent)
        return agent

    name = f"sslcs_test_{uuid.uuid4().hex[:8]}"
    register(build, name)
    factory = registry.get_agent_factory(name)
    agent = factory(tools=[], domain_policy="policy", llm=None, llm_args=None)
    assert isinstance(agent, base_agent.HalfDuplexAgent)
    greeting = tau.AssistantMessage(role="assistant", content="Hi! How can I help you today?")
    state = agent.get_init_state([greeting])
    reply, state = agent.generate_next_message(
        tau.UserMessage(role="user", content="please refund order 7"), state
    )
    assert reply.tool_calls[0].name == "get_order"
    reply, state = agent.generate_next_message(
        _tool('{"status": "delivered", "total": 120, "days_since_delivery": 3}'), state
    )
    assert reply.content == "Shall I refund order 7? (yes/no)"
    factory(tools=[], domain_policy="policy")  # a second agent reuses the built conversation
    assert len(built) == 1


def test_an_exception_in_the_agent_becomes_a_recorded_handover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversation, _ = make_agent()
    errors: list[AgentError] = []
    agent = TauSkillAgent(conversation, errors)
    state = agent.get_init_state([])

    def broken(state: ConversationState, turn: object) -> AgentToolCall:
        raise KeyError("missing binding")

    monkeypatch.setattr(conversation, "respond", broken)
    reply, state = agent.generate_next_message(tau.UserMessage(role="user", content="hi"), state)
    (call,) = reply.tool_calls
    assert call.name == "transfer_to_human_agents"
    assert call.arguments == {"summary": "agent error: KeyError"}
    (error,) = errors
    assert error.conversation_id == state.conversation_id
    assert error.error == "KeyError: 'missing binding'"
    assert "raise KeyError" in error.traceback
    monkeypatch.undo()
    reply, state = agent.generate_next_message(_tool("Transfer successful"), state)
    assert reply.content == "YOU ARE BEING TRANSFERRED."  # the hand-over message follows

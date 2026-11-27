"""The Claude-played τ-bench customer: prompt, reply, cost, and τ-bench registration."""

import importlib
from typing import Any

import pytest

from sslcs.adapters.bench.tau_user import ClaudeCustomer, register, transcript
from sslcs.ports.llm import Usage
from tests.fakes import FakeTeacherBackend


def test_transcript_marks_the_customers_own_turns() -> None:
    turns = [("user", "Hi! How can I help you today?"), ("assistant", "I want a refund.")]
    assert (
        transcript(turns)
        == "Agent: Hi! How can I help you today?\nYou (customer): I want a refund."
    )


def test_a_reply_uses_the_benchmark_prompt_and_counts_its_cost() -> None:
    backend = FakeTeacherBackend(
        [{"message": "  I'm Mei Kovacs, zip 28236.  "}, {"message": "###STOP###"}],
        usage=Usage(input_tokens=900, output_tokens=20, cost_usd=0.004),
    )
    customer = ClaudeCustomer(backend)
    reply = customer.reply("GUIDELINES + SCENARIO", [("user", "Your name and zip code?")])
    assert reply.text == "I'm Mei Kovacs, zip 28236."
    customer.reply("GUIDELINES + SCENARIO", [])
    assert (customer.calls, customer.cost_usd) == (2, pytest.approx(0.008))
    (first, schema), (second, _) = backend.requests
    assert first.system == "GUIDELINES + SCENARIO"
    assert "Agent: Your name and zip code?" in first.prompt
    assert "(the agent has not spoken yet)" in second.prompt
    assert schema["required"] == ["message"]


@pytest.mark.parametrize("output", [{"message": "  "}, {"text": "hi"}, "hi"])
def test_an_empty_or_malformed_answer_is_an_error(output: Any) -> None:
    with pytest.raises(ValueError, match="no message"):
        ClaudeCustomer(FakeTeacherBackend([output])).reply("s", [])


def test_the_customer_plays_inside_tau_bench() -> None:
    """τ-bench builds the customer like its own simulator and passes on its system prompt."""
    backend = FakeTeacherBackend([{"message": "I'd like to return my order."}])
    register(ClaudeCustomer(backend), name="test_claude_customer")
    register(ClaudeCustomer(backend), name="test_claude_customer")  # a second call is harmless
    registry: Any = importlib.import_module("tau2.registry").registry
    messages: Any = importlib.import_module("tau2.data_model.message")
    customer = registry.get_user_constructor("test_claude_customer")(
        instructions="You want to return order #W1.", llm="claude-code:test", llm_args={}
    )
    state = customer.get_init_state()
    greeting = messages.AssistantMessage(role="assistant", content="Hi! How can I help you today?")
    reply, state = customer.generate_next_message(greeting, state)
    assert reply.content == "I'd like to return my order."
    assert reply.cost == 0.01
    ((request, _),) = backend.requests
    assert "You want to return order #W1." in request.system
    assert "Agent: Hi! How can I help you today?" in request.prompt
    assert [m.content for m in state.messages][-1] == "I'd like to return my order."

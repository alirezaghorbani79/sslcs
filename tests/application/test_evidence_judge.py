"""The evidence-checked judge used for escalation rules."""

import json
from typing import Any

import pytest

from sslcs.application.runtime.actor import StepActor, quote_is_customers
from sslcs.application.runtime.policy import PolicyGuard
from sslcs.ports.llm import ChatOptions, ChatResponse, Message
from tests.application.test_runtime import REFUND
from tests.fakes import FakeChat

CONVERSATION = [
    Message.assistant("Could you give me your email, or your name and zip code?"),
    Message.user("My name is Mei Kovacs, zip 28236. I don't remember my email address!"),
    Message.assistant("Thank you, let me look that up."),
]


def _judge(answer: Any) -> bool | None:
    content = answer if isinstance(answer, str) else json.dumps(answer)
    chat = FakeChat([ChatResponse(model="fake", content=content)])
    result = StepActor(chat, ChatOptions()).judge_with_evidence("statement", CONVERSATION)
    (call,) = chat.calls
    assert "Split the statement into its parts" in call.messages[-1].content
    assert call.response_schema is not None
    return result


def _part(shown: bool, quote: str) -> dict[str, Any]:
    return {"part": "p", "shown": shown, "quote": quote}


def test_quotes_must_come_from_the_customer() -> None:
    assert quote_is_customers("i don't remember my EMAIL address", CONVERSATION)
    assert quote_is_customers("  Mei   Kovacs ", CONVERSATION)
    assert not quote_is_customers("let me look that up", CONVERSATION)  # the agent said it
    assert not quote_is_customers("I forgot my password", CONVERSATION)  # nobody said it
    assert not quote_is_customers("i", CONVERSATION)  # too short to prove anything


def test_true_only_if_every_part_is_shown_with_a_real_quote() -> None:
    real = "I don't remember my email address"
    assert _judge({"parts": [_part(True, real), _part(True, "Mei Kovacs")]}) is True
    assert _judge({"parts": [_part(True, real), _part(False, "")]}) is False
    assert _judge({"parts": [_part(True, "after three failed attempts")]}) is False  # invented
    assert _judge({"parts": [_part(True, "let me look that up")]}) is False  # agent's words


@pytest.mark.parametrize(
    "answer",
    ["not json", {"parts": []}, {"parts": "x"}, {"parts": [{"part": "p", "quote": "q"}]}, []],
)
def test_unusable_answers_are_unknown(answer: Any) -> None:
    assert _judge(answer) is None


def test_the_guard_uses_the_strict_judge_for_escalation_only() -> None:
    asked: list[str] = []

    def lenient(statement: str, bindings: object) -> bool:
        asked.append(f"lenient: {statement}")
        return True

    def strict(statement: str, bindings: object) -> bool:
        asked.append(f"strict: {statement}")
        return False

    guard = PolicyGuard(REFUND.policy, judge=lenient, escalation_judge=strict)
    assert guard.escalation({}, include_nl=True) is None  # the strict judge said no
    assert asked
    assert all(a.startswith("strict: ") for a in asked)
    plain = PolicyGuard(REFUND.policy, judge=lenient)
    assert plain.escalation({}, include_nl=True) is not None  # falls back to the plain judge

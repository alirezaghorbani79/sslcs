"""The confirmation judge behind the enforced logical layer."""

import json

import pytest

from sslcs.application.runtime.confirmation import SCHEMA, ConfirmationJudge, conflicts, describe
from sslcs.ports.llm import ChatResponse
from tests.fakes import FakeChat


def _judge(content: str) -> tuple[ConfirmationJudge, FakeChat]:
    chat = FakeChat([ChatResponse(model="f", content=content)])
    return ConfirmationJudge(chat), chat


def test_describe() -> None:
    action = describe("return_delivered_order_items", {"order_id": "#W1", "item_ids": ["1", "2"]})
    assert action == 'return_delivered_order_items({"item_ids": ["1", "2"], "order_id": "#W1"})'


@pytest.mark.parametrize(
    ("answer", "confirmed"),
    [
        ({"conflict": False, "agreed": True}, True),
        ({"conflict": False, "agreed": False}, False),  # "no, only the mouse"
        ({"conflict": True, "agreed": True}, False),  # said PayPal, the call pays by card
        ({"conflict": "no", "agreed": True}, False),
        ([True], False),
    ],
)
def test_no_conflict_and_agreement_must_both_hold(answer: object, confirmed: bool) -> None:
    judge, _ = _judge(json.dumps(answer))
    assert judge("act()", "Shall I?", "yes") is confirmed


def test_an_unreadable_answer_is_not_a_confirmation() -> None:
    judge, _ = _judge("sure")
    assert judge("act()", "Shall I?", "yes") is False


def test_the_judge_sees_the_action_the_message_and_the_reply() -> None:
    judge, chat = _judge('{"conflict": false, "agreed": true}')
    judge("return(order #W1)", "I will return the mouse from #W1. OK?", "Yes please")
    (call,) = chat.calls
    prompt = call.messages[-1].content
    assert "return(order #W1)" in prompt
    assert "I will return the mouse from #W1. OK?" in prompt
    assert "Yes please" in prompt
    assert call.response_schema == SCHEMA
    assert call.options is not None
    assert call.options.max_tokens == 60


ACTION = describe(
    "return_delivered_order_items",
    {"order_id": "#W5490111", "item_ids": ["1"], "payment_method_id": "credit_card_3124723"},
)


@pytest.mark.parametrize(
    ("message", "found"),
    [
        ("Return the bottle from #W5490111 to your credit card ending 2478?", []),
        (
            "Return the bottle to your PayPal?",
            ["the message names ['paypal'], the action pays by credit_card"],
        ),
        (
            "Return the bottle to your gift card?",
            ["the message names ['gift_card'], the action pays by credit_card"],
        ),
        (
            "Your PayPal is not allowed, so the credit card it is. OK?",
            [],
        ),  # both named: no conflict
        (
            "Return the bottle from #W7387996?",
            ["the message names ['#W7387996'], the action is on ['#W5490111']"],
        ),
        ("Shall I go ahead with the return?", []),  # nothing named: nothing to contradict
    ],
)
def test_conflicts_are_checked_exactly(message: str, found: list[str]) -> None:
    assert conflicts(ACTION, message) == found


def test_a_conflict_needs_no_model_call() -> None:
    chat = FakeChat([])  # would fail if asked
    assert ConfirmationJudge(chat)(ACTION, "Refund to your PayPal?", "Yes") is False
    assert chat.calls == []

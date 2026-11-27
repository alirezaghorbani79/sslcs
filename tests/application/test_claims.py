"""Reported changes no tool made, and a customer's plain yes."""

import pytest

from sslcs.application.runtime.claims import (
    ANY,
    agrees,
    announces,
    asks_to_confirm,
    claimed,
    closes,
    unbacked,
)

CANCEL = "cancel_pending_order"
RETURN = "return_delivered_order_items"
MODIFY = "modify_pending_order_items"


CLAIMS: list[tuple[str, set[str]]] = [
    ("Your order #W1 has been successfully cancelled.", {"cancel"}),
    ("I've processed all your requests.", {ANY}),
    ("I have initiated the return process for the e-reader.", {ANY}),
    ("The luggage set has been successfully swapped with the coat.", {"exchange"}),
    ("I've gone ahead and returned the watch.", {"return"}),
    ("Your order is now canceled and the refund has been issued.", {"cancel", ANY}),
    ("The address has been modified.", {"modify"}),
    ("The status has been updated to 'return requested'.", {ANY}),
    ("Your default shipping address is now set to Chicago.", {ANY}),
    # not a report of a change made now
    ("I have found your order. It has been delivered.", set()),
    ("Once you confirm, I will cancel it.", set()),
    ("The order has not been cancelled yet.", set()),
    ("Has your order been cancelled?", set()),
]


@pytest.mark.parametrize(("text", "kinds"), CLAIMS)
def test_reported_changes_are_read_off_the_reply(text: str, kinds: set[str]) -> None:
    assert claimed(text) == kinds


def test_a_report_needs_a_call_that_made_that_change() -> None:
    text = "Your order has been cancelled and the refund has been processed."
    assert unbacked(text, []) == ["cancel", ANY]
    assert unbacked(text, [RETURN]) == ["cancel"]  # some change, but not a cancellation
    assert unbacked(text, [CANCEL]) == []
    swapped = "The shirt has been exchanged for the blue one."
    assert unbacked(swapped, [MODIFY]) == []  # a pending order's items are swapped by "modify"
    assert unbacked("I can help with that.", []) == []


@pytest.mark.parametrize(
    ("reply", "yes"),
    [
        ("Yes, please proceed.", True),
        ("Yeah, go ahead and cancel it.", True),
        ("Go ahead!", True),
        ("I confirm.", True),
        ("Okay, so I'm almost ready to say yes, but I have one question.", False),
        ("Yes, but only the mouse.", False),
        ("Yes - and how long does the refund take?", False),
        ("No, only the mouse.", False),
    ],
)
def test_a_plain_yes_is_told_from_a_hedged_one(reply: str, yes: bool) -> None:
    assert agrees(reply) is yes


def test_a_confirmation_question_is_recognised() -> None:
    assert asks_to_confirm("Shall I cancel order #W1? (yes/no)")
    assert asks_to_confirm("Please confirm: return the mouse to your card?")
    assert not asks_to_confirm("Please confirm your email.")  # no question
    assert not asks_to_confirm("What is your email?")


def test_a_closing_message_is_recognised() -> None:
    assert closes("Is there anything else I can help you with?")
    assert closes("Glad I could help - have a great day!")
    assert not closes("Shall I cancel order #W1? (yes/no)")


def test_an_announced_lookup_is_recognised() -> None:
    assert announces("Let me check the system for your order.")
    assert announces("I'll now look up your recent orders.")
    assert not announces("Let me check: could you give me your order id?")  # asks the customer
    assert not announces("Your order has two items.")

"""Tool-call hygiene from the tools' own documentation."""

from pydantic import JsonValue

from sslcs.application.runtime.hygiene import (
    examples,
    identifiers,
    merged,
    normalise,
    placeholders,
    tokens,
    unchanged,
    ungrounded,
)

ORDER = "The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning."
ITEMS = "The item ids to be exchanged, each such as '1008292230'."
PAYMENT = "The payment method id, such as 'gift_card_0000000' or 'credit_card_0000000'."
EXPRESSION = "The expression to calculate, such as '2 + 2'."
TOOL = {"order_id": ORDER, "item_ids": ITEMS, "payment_method_id": PAYMENT}


def test_examples_are_the_quoted_ids_after_such_as() -> None:
    assert examples(ORDER) == ["#W0000000"]  # not the '#' symbol
    assert examples(PAYMENT) == ["gift_card_0000000", "credit_card_0000000"]
    assert examples(EXPRESSION) == []  # has spaces: not an id
    assert examples("The user id.") == []


def test_identifiers_get_their_documented_form() -> None:
    fixed = normalise(
        {"order_id": "W9502127", "item_ids": ["123", 4], "payment_method_id": None, "x": 1}, TOOL
    )
    assert fixed == {
        "order_id": "#W9502127",
        "item_ids": ["123", 4],
        "payment_method_id": None,
        "x": 1,
    }
    assert normalise({"order_id": "#W9502127"}, TOOL) == {"order_id": "#W9502127"}


def test_a_copied_example_is_found() -> None:
    arguments: dict[str, JsonValue] = {
        "order_id": "#W3947049",
        "item_ids": ["3358616356", "1008292230"],
        "payment_method_id": "credit_card_0000000",
    }
    assert placeholders(arguments, TOOL) == [
        ("item_ids", "1008292230"),
        ("payment_method_id", "credit_card_0000000"),
    ]
    assert placeholders({"order_id": "#W3947049"}, TOOL) == []
    assert placeholders({"other": "1008292230"}, TOOL) == []  # undocumented parameter


def test_ordinary_values_shared_with_an_example_are_not_placeholders() -> None:
    """Regression: a real address in the "USA", the documented example, was refused."""
    address = {"country": "The country, such as 'USA'.", "state": "The state, such as 'CA'."}
    assert placeholders({"country": "USA", "state": "CA"}, address) == []
    names = {
        "first_name": "The first name, such as 'John'.",
        "zip": "The zip code, such as '12345'.",
        "email": "The email, such as 'something@example.com'.",
    }
    copied = {"first_name": "John", "zip": "12345", "email": "something@example.com"}
    assert placeholders(copied, names) == [("zip", "12345"), ("email", "something@example.com")]


PROFILE = {
    "email": "The email of the user, such as 'something@example.com'.",
    "first_name": "The first name of the customer, such as 'John'.",
    "zip": "The zip code of the customer, such as '12345'.",
    "address1": "The first line of the address, such as '123 Main St'.",
}


def test_identifiers_are_the_parameters_with_an_id_like_example() -> None:
    assert identifiers({**TOOL, "expression": EXPRESSION, **PROFILE}) == {
        "order_id",
        "item_ids",
        "payment_method_id",
        "email",
        "zip",
    }


def test_an_identifier_must_come_from_the_conversation() -> None:
    seen = tokens(
        "My email is Ana.Lee@mail.com. "
        + '{"order_id": "#W3947049", "items": [{"item_id": "3358616356"}]}'
    )
    assert {"ana.lee@mail.com", "w3947049", "3358616356"} <= seen
    assert ungrounded({"email": "ana.lee@mail.com", "first_name": "Ana"}, PROFILE, seen) == []
    assert ungrounded({"email": "user@example.com", "zip": "90210"}, PROFILE, seen) == [
        ("email", "user@example.com"),
        ("zip", "90210"),
    ]
    order: dict[str, JsonValue] = {"order_id": "W3947049", "item_ids": ["3358616356", "1111111111"]}
    assert ungrounded(order, TOOL, seen) == [("item_ids", "1111111111")]  # "#" is no matter
    assert ungrounded({"zip": ""}, PROFILE, seen) == []  # nothing given, nothing invented


def test_several_ids_in_one_field_are_found() -> None:
    assert merged({"order_id": "#W2905754,#W4073673"}, TOOL) == [
        ("order_id", "#W2905754,#W4073673")
    ]
    assert merged({"order_id": "#W2905754 and #W4073673"}, TOOL) != []
    assert merged({"order_id": "#W2905754", "item_ids": ["1", "2"]}, TOOL) == []
    assert merged({"address1": "123 Main St"}, PROFILE) == []  # not an identifier


def test_an_item_swapped_for_itself_is_found() -> None:
    assert unchanged({"item_ids": ["1", "2"], "new_item_ids": ["3", "2"]}) == ["2"]
    assert unchanged({"item_ids": ["1"], "new_item_ids": ["3"]}) == []
    assert unchanged({"item_ids": ["1"]}) == []

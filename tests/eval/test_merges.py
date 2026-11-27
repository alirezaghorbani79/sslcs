from pathlib import Path

import pytest
from pydantic import ValidationError

from sslcs.domain.ids import TicketId
from sslcs.domain.ticket import Ticket
from sslcs.eval.data import LabeledTicket
from sslcs.eval.merges import (
    IntentMerges,
    annotation_sheet,
    check_merges,
    load_merges,
    merge_items,
    merged_intents,
)
from sslcs.eval.naming import evaluation_name

INTENTS = ["check_invoice", "get_invoice", "cancel_order", "track_order"]
MERGES = IntentMerges(dataset="bitext", groups=(("get_invoice", "check_invoice"),), blind=True)


def _item(n: int, intent: str, category: str = "") -> LabeledTicket:
    return LabeledTicket(
        ticket=Ticket(ticket_id=TicketId(f"t{n}"), text=f"message {n} about {intent}"),
        intent=intent,
        category=category,
    )


def test_a_group_becomes_one_sorted_label_and_other_intents_stay() -> None:
    assert MERGES.label("get_invoice") == "check_invoice+get_invoice"
    assert MERGES.label("check_invoice") == "check_invoice+get_invoice"
    assert MERGES.label("cancel_order") == "cancel_order"
    assert merged_intents(INTENTS, MERGES) == [
        "cancel_order",
        "check_invoice+get_invoice",
        "track_order",
    ]
    items = [_item(1, "get_invoice"), _item(2, "cancel_order")]
    merged = merge_items(items, MERGES)
    assert [m.intent for m in merged] == ["check_invoice+get_invoice", "cancel_order"]
    assert [m.ticket for m in merged] == [i.ticket for i in items]  # only the label changes


def test_check_merges_names_every_problem() -> None:
    assert check_merges(MERGES, "bitext", INTENTS) == []
    bad = IntentMerges(
        dataset="banking77",
        groups=(("get_invoice", "refund_status"), ("get_invoice", "check_invoice")),
    )
    assert check_merges(bad, "bitext", INTENTS) == [
        "the merges are for 'banking77', not for 'bitext'",
        "unknown intent 'refund_status'",
        "intent 'get_invoice' is in 2 groups; an intent may be in one group only",
    ]
    with pytest.raises(ValidationError):
        IntentMerges(dataset="bitext", groups=(("get_invoice",),))  # a group needs two intents


def test_files_round_trip_and_name_the_evaluation(tmp_path: Path) -> None:
    path = tmp_path / "bitext-procedures.json"
    path.write_text(MERGES.model_dump_json())
    assert load_merges(path) == MERGES
    assert evaluation_name("v2-embed") == "v2-embed"
    assert evaluation_name("v2-embed", path) == "v2-embed+bitext-procedures"
    assert evaluation_name("v2", None, "test") == "v2@test"
    assert evaluation_name("v2", path, "test") == "v2+bitext-procedures@test"


def test_the_sheet_lists_every_intent_with_examples_and_no_result() -> None:
    items = [_item(n, intent, "INVOICE") for n, intent in enumerate(INTENTS * 4)]
    sheet = annotation_sheet("bitext", items, examples=2, seed=3)
    assert sheet == annotation_sheet("bitext", items, examples=2, seed=3)  # deterministic
    assert sheet.startswith("# Which intents need the same procedure? (bitext)")
    for intent in INTENTS:
        section = sheet.split(f"## {intent} (INVOICE)\n\n", 1)[1].split("\n\n", 1)[0]
        examples = section.splitlines()
        assert len(examples) == 2
        assert all(line.startswith("- message ") and intent in line for line in examples)
    assert "configs/merges/bitext.json" in sheet
    assert "refund" not in sheet.lower()  # the instructions use no example from the dataset
    plain = annotation_sheet("banking77", [_item(1, "card_arrival")])
    assert "## card_arrival\n" in plain  # no category

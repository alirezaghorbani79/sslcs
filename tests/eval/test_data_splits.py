from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from sslcs.domain.ids import TicketId
from sslcs.domain.ticket import Ticket
from sslcs.eval.data import LabeledTicket, gold_intents, tickets
from sslcs.eval.splits import (
    SplitError,
    SplitFractions,
    load_or_create_splits,
    sample,
    stratified_split,
)


def _items(per_intent: int = 10, intents: int = 3) -> list[LabeledTicket]:
    return [
        LabeledTicket(
            ticket=Ticket(ticket_id=TicketId(f"t{i}-{j:03d}"), text=f"text {i} {j}"),
            intent=f"intent_{i}",
            category="c",
        )
        for i in range(intents)
        for j in range(per_intent)
    ]


def test_labels_are_separate_from_tickets() -> None:
    items = _items(2, 2)
    assert all(isinstance(t, Ticket) for t in tickets(items))
    assert gold_intents(items)[TicketId("t1-000")] == "intent_1"
    assert "intent" not in Ticket.model_fields


def test_stratified_proportions_and_disjointness() -> None:
    splits = stratified_split(_items(), SplitFractions(), seed=1)
    for part, expected in ((splits.build, 6), (splits.dev, 2), (splits.test, 2)):
        assert Counter(i.intent for i in part) == {f"intent_{k}": expected for k in range(3)}
    ids = [i.ticket.ticket_id for p in splits.named().values() for i in p]
    assert len(ids) == len(set(ids)) == 30


def test_deterministic_and_seed_dependent() -> None:
    a = stratified_split(_items(), SplitFractions(), seed=1)
    b = stratified_split(list(reversed(_items())), SplitFractions(), seed=1)
    assert {i.ticket.ticket_id for i in a.dev} == {i.ticket.ticket_id for i in b.dev}
    c = stratified_split(_items(), SplitFractions(), seed=2)
    assert {i.ticket.ticket_id for i in a.dev} != {i.ticket.ticket_id for i in c.dev}


def test_split_keeps_input_order() -> None:
    items = _items()
    splits = stratified_split(items, SplitFractions(), seed=1)
    position = {i.ticket.ticket_id: n for n, i in enumerate(items)}
    order = [position[i.ticket.ticket_id] for i in splits.build]
    assert order == sorted(order)


def test_fractions_validation() -> None:
    with pytest.raises(ValidationError, match="sum to 1"):
        SplitFractions(build=0.5, dev=0.2, test=0.2)


def test_manifest_created_then_verified(tmp_path: Path) -> None:
    manifest = tmp_path / "splits" / "toy.json"
    first = load_or_create_splits("toy", _items(), manifest, seed=5)
    assert manifest.exists()
    again = load_or_create_splits("toy", _items(), manifest, seed=999)  # manifest seed wins
    assert again == first


def test_manifest_mismatch_is_refused(tmp_path: Path) -> None:
    manifest = tmp_path / "toy.json"
    load_or_create_splits("toy", _items(), manifest)
    with pytest.raises(SplitError, match="no longer matches"):
        load_or_create_splits("toy", _items(per_intent=11), manifest)


def test_sample() -> None:
    items = _items()
    assert sample(items, 5, seed=3) == sample(items, 5, seed=3)
    assert len({i.ticket.ticket_id for i in sample(items, 30, seed=3)}) == 30
    with pytest.raises(ValueError, match="cannot sample"):
        sample(items, 31, seed=3)

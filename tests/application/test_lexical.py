import math

import pytest

from sslcs.application.lexical import BM25, LexicalRouter, tokenize
from sslcs.application.routing import EXCLUDED, RoutingUnit
from sslcs.domain.ids import TicketId
from sslcs.domain.ticket import Ticket


def _ticket(text: str, n: int = 1) -> Ticket:
    return Ticket(ticket_id=TicketId(f"t{n}"), text=text)


def test_tokenize_lowercases_and_drops_punctuation() -> None:
    assert tokenize("Cancel ORDER #123, please!") == ["cancel", "order", "123", "please"]


def test_bm25_matches_the_formula() -> None:
    index = BM25([["refund", "money"], ["cancel", "order", "order"]])
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    average = 2.5
    tf, length = 2, 3
    norm = 1.5 * (1 - 0.75 + 0.75 * length / average)
    expected = idf * tf * 2.5 / (tf + norm)
    scores = index.scores(["order"])
    assert scores[0] == 0.0
    assert scores[1] == pytest.approx(expected)
    assert index.scores(["unknown"]) == [0.0, 0.0]
    with pytest.raises(ValueError, match="at least one document"):
        BM25([])


def test_lexical_router_ranks_by_shared_rare_words_and_honours_negative_keywords() -> None:
    units = [
        RoutingUnit(unit_id="refund", texts=("refund my money", "money back")),
        RoutingUnit(unit_id="cancel", texts=("cancel my order",), negative_keywords=("refund",)),
        RoutingUnit(unit_id="empty", texts=()),
    ]
    router = LexicalRouter(units)
    assert router.unit_ids == ["refund", "cancel"]  # units without texts are dropped
    first, second = router.route([_ticket("I want my money back", 1), _ticket("cancel refund", 2)])
    assert [r.unit_id for r in first.ranked] == ["refund", "cancel"]
    assert second.ranked[0].unit_id == "refund"
    assert second.ranked[1].score == EXCLUDED


def test_lexical_router_without_units_returns_empty_rankings() -> None:
    (result,) = LexicalRouter([]).route([_ticket("anything")])
    assert result.ranked == ()

import json

import pytest
import scipy.stats  # pyright: ignore[reportMissingTypeStubs]

from sslcs.application.routing import Route, RouteResult
from sslcs.domain.ids import TicketId
from sslcs.domain.ticket import Ticket
from sslcs.eval.coverage import UnitIntent
from sslcs.eval.llm_match import (
    MAX_ANSWER_TOKENS,
    NONE,
    llm_match,
    match_prompt,
    match_schema,
    score_matches,
)
from sslcs.eval.paired import exact_two_sided_p, mcnemar, top1_hits
from sslcs.ports.llm import ChatResponse
from tests.fakes import FakeChat

T = [TicketId(f"t{i}") for i in range(5)]
INTENTS = {
    "a": UnitIntent(unit_id="a", intent="x", intents=("v", "x"), purity=0.6, evidence=5),
    "b": UnitIntent(unit_id="b", intent="y", intents=("y",), purity=1, evidence=2),
}
GOLD = {T[0]: "x", T[1]: "v", T[2]: "y", T[3]: "z"}


def _route(ticket: TicketId, *units: str) -> RouteResult:
    return RouteResult(ticket_id=ticket, ranked=tuple(Route(unit_id=u, score=0.5) for u in units))


def test_top1_hits() -> None:
    routes = [
        _route(T[0], "a"),
        _route(T[1], "a"),
        _route(T[2], "a", "b"),
        _route(T[3]),
        _route(T[4], "b"),  # no gold label: skipped
        _route(TicketId("t9"), "ghost"),
    ]
    gold = {**GOLD, TicketId("t9"): "x"}
    assert top1_hits(routes, gold, INTENTS, lenient=True) == {
        T[0]: True,
        T[1]: True,
        T[2]: False,
        T[3]: False,
        TicketId("t9"): False,
    }
    assert top1_hits(routes, gold, INTENTS, lenient=False)[T[1]] is False


@pytest.mark.parametrize(
    ("k", "n"), [(0, 0), (1, 10), (5, 10), (0, 7), (13, 40), (400, 1000), (2, 3)]
)
def test_exact_p_matches_scipy(k: int, n: int) -> None:
    expected = 1.0 if n == 0 else float(scipy.stats.binomtest(k, n, 0.5).pvalue)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    assert exact_two_sided_p(k, n) == pytest.approx(expected, rel=1e-9, abs=1e-300)


def test_exact_p_handles_large_counts() -> None:
    assert 0 < exact_two_sided_p(2000, 5000) < 1e-40
    assert exact_two_sided_p(2500, 5000) == 1.0


def test_mcnemar() -> None:
    first = {T[0]: True, T[1]: True, T[2]: False, T[3]: False, T[4]: True}
    second = {T[0]: True, T[1]: False, T[2]: True, T[3]: False}
    result = mcnemar(first, second)
    assert (result.both, result.only_first, result.only_second, result.neither) == (1, 1, 1, 1)
    assert result.p_value == 1.0
    with pytest.raises(ValueError, match="share no scored tickets"):
        mcnemar({T[0]: True}, {T[1]: True})


def test_match_prompt_and_schema() -> None:
    units = [("a", "Cancel order"), ("b", "Track refund")]
    prompt = match_prompt("cancel it", units)
    assert "Customer message: 'cancel it'" in prompt
    assert "- a: Cancel order\n- b: Track refund" in prompt
    schema = match_schema(units)
    properties = schema["properties"]
    assert isinstance(properties, dict)
    assert properties["handler"] == {"type": "string", "enum": ["a", "b", NONE]}


def test_llm_match_and_scores() -> None:
    replies = [
        ChatResponse(model="m", content=json.dumps({"handler": "a"})),
        ChatResponse(model="m", content=json.dumps({"handler": NONE})),
        ChatResponse(model="m", content="garbage"),
        ChatResponse(model="m", content=json.dumps({"handler": "ghost"})),
        ChatResponse(model="m", content=json.dumps(["a"])),
    ]
    chat = FakeChat(replies)
    tickets = [Ticket(ticket_id=t, text=f"message {t}") for t in T]
    matches = llm_match(tickets, [("a", "A"), ("b", "B")], chat, workers=1)
    assert matches == {T[0]: "a", T[1]: None, T[2]: None, T[3]: None, T[4]: None}
    assert chat.calls[0].response_schema == match_schema([("a", "A"), ("b", "B")])
    assert chat.calls[0].options is not None
    assert chat.calls[0].options.max_tokens == MAX_ANSWER_TOKENS
    scores = score_matches({T[0]: "a", T[1]: "a", T[2]: None, T[3]: "b"}, GOLD, INTENTS)
    assert (scores.tickets, scores.umr, scores.coverage_at_1) == (4, 0.75, 0.5)
    with pytest.raises(ValueError, match="no matched ticket has a gold label"):
        score_matches({T[4]: "a"}, GOLD, INTENTS)
    assert score_matches({T[0]: "ghost"}, GOLD, INTENTS).coverage_at_1 == 0.0


def test_llm_match_reports_progress() -> None:
    chat = FakeChat([ChatResponse(model="m", content=json.dumps({"handler": "a"}))] * 3)
    tickets = [Ticket(ticket_id=T[i], text="x") for i in range(3)]
    seen: list[tuple[int, int]] = []
    llm_match(tickets, [("a", "A")], chat, workers=2, progress=lambda d, n: seen.append((d, n)))
    assert sorted(seen) == [(1, 3), (2, 3), (3, 3)]

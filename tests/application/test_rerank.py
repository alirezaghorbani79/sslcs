import json
from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from sslcs.application.rerank import (
    CachedReranker,
    LLMReranker,
    RerankConfig,
    RerankingRouter,
    choice_key,
)
from sslcs.application.routing import Route, Router, RouteResult, RoutingUnit
from sslcs.domain.ids import TicketId
from sslcs.domain.ticket import Ticket
from sslcs.ports.cache import Choice
from sslcs.ports.llm import ChatOptions, ChatResponse, Usage
from tests.fakes import FakeChat, KeywordEmbedder

EMBEDDER = KeywordEmbedder(["open", "switch", "account", "refund", "track"])


def _ticket(text: str) -> Ticket:
    return Ticket(ticket_id=TicketId("t"), text=text)


def _answer(content: str) -> ChatResponse:
    return ChatResponse(model="fake", content=content, usage=Usage(input_tokens=10))


class ScriptedReranker:
    def __init__(self, choice: int | None) -> None:
        self.calls = 0
        self.choice = choice
        self.seen: list[tuple[str, list[str]]] = []

    def choose(self, text: str, summaries: Sequence[str]) -> int | None:
        self.calls += 1
        self.seen.append((text, list(summaries)))
        return self.choice


def _router(summaries: bool = True) -> Router:
    units = [
        RoutingUnit(unit_id="open", texts=("open account",), summary="Open: a new account"),
        RoutingUnit(unit_id="switch", texts=("switch account",), summary="Switch: account tier"),
        RoutingUnit(
            unit_id="refund", texts=("refund",), summary="Refund: money back" if summaries else ""
        ),
    ]
    return Router(units, EMBEDDER)


def _result(scores: list[float]) -> RouteResult:
    ids = ["open", "switch", "refund"]
    ranked = tuple(Route(unit_id=u, score=s) for u, s in zip(ids, scores, strict=True))
    return RouteResult(ticket_id=TicketId("t"), ranked=ranked)


def test_config_defaults_and_validation() -> None:
    config = RerankConfig()
    assert (config.candidates, config.margin) == (3, 0.06)
    with pytest.raises(ValidationError):
        RerankConfig(candidates=1)
    with pytest.raises(ValidationError):
        RerankConfig(margin=-0.1)


def test_clear_winner_is_not_reranked() -> None:
    reranker = ScriptedReranker(1)
    router = RerankingRouter(_router(), reranker, RerankConfig(margin=0.05))
    result = _result([0.9, 0.8, 0.1])
    assert router.rerank(_ticket("x"), result) == result
    assert reranker.seen == []


def test_close_call_moves_the_chosen_unit_to_the_front() -> None:
    reranker = ScriptedReranker(2)
    router = RerankingRouter(_router(), reranker, RerankConfig(margin=0.05))
    result = router.rerank(_ticket("x"), _result([0.9, 0.88, 0.87]))
    assert [r.unit_id for r in result.ranked] == ["refund", "open", "switch"]
    assert [r.score for r in result.ranked] == [0.87, 0.9, 0.88]  # embedding scores kept
    assert result.reranked
    assert reranker.seen == [
        ("x", ["Open: a new account", "Switch: account tier", "Refund: money back"])
    ]


def test_only_the_configured_number_of_candidates_is_shown() -> None:
    reranker = ScriptedReranker(1)
    router = RerankingRouter(_router(), reranker, RerankConfig(candidates=2, margin=0.05))
    result = router.rerank(_ticket("x"), _result([0.9, 0.88, 0.87]))
    assert [r.unit_id for r in result.ranked] == ["switch", "open", "refund"]
    assert len(reranker.seen[0][1]) == 2


@pytest.mark.parametrize("choice", [None, 0])
def test_undecided_or_confirmed_keeps_the_embedding_order(choice: int | None) -> None:
    router = RerankingRouter(_router(), ScriptedReranker(choice), RerankConfig(margin=0.05))
    result = _result([0.9, 0.88, 0.87])
    assert router.rerank(_ticket("x"), result) == result


def test_candidate_without_summary_is_not_reranked() -> None:
    reranker = ScriptedReranker(2)
    router = RerankingRouter(_router(summaries=False), reranker, RerankConfig(margin=0.05))
    result = _result([0.9, 0.88, 0.87])
    assert router.rerank(_ticket("x"), result) == result
    assert reranker.seen == []


def test_fewer_than_two_units_is_never_reranked() -> None:
    reranker = ScriptedReranker(0)
    router = RerankingRouter(_router(), reranker, RerankConfig(margin=1.0))
    single = RouteResult(ticket_id=TicketId("t"), ranked=(Route(unit_id="open", score=0.5),))
    empty = RouteResult(ticket_id=TicketId("t"), ranked=())
    assert router.rerank(_ticket("x"), single) == single
    assert router.rerank(_ticket("x"), empty) == empty
    assert reranker.seen == []


def test_route_runs_the_embedding_router_then_reranks() -> None:
    reranker = ScriptedReranker(1)
    router = RerankingRouter(_router(), reranker, RerankConfig(margin=1.0))
    assert router.unit_ids == ["open", "switch", "refund"]
    (result,) = router.route([_ticket("account")])
    plain = _router().route([_ticket("account")])[0]
    assert result.ranked[0] == plain.ranked[1]
    assert result.ranked[1] == plain.ranked[0]
    assert result.reranked
    assert router.route([]) == []


def test_llm_reranker_asks_for_a_letter_under_a_schema() -> None:
    chat = FakeChat([_answer(json.dumps({"procedure": "B"}))])
    reranker = LLMReranker(chat, ChatOptions(reasoning_effort="none", max_tokens=999))
    assert reranker.choose("I want gold", ["Open: new", "Switch: tier"]) == 1
    (call,) = chat.calls
    prompt = call.messages[-1].content
    assert "'I want gold'" in prompt
    assert "A. Open: new\nB. Switch: tier" in prompt
    assert call.response_schema is not None
    assert call.response_schema["properties"] == {
        "procedure": {"type": "string", "enum": ["A", "B"]}
    }
    assert call.options is not None
    assert call.options.max_tokens == 32  # a letter needs few tokens: caps runaway generation
    assert call.options.reasoning_effort == "none"
    assert reranker.calls == 1
    assert reranker.usage.input_tokens == 10


@pytest.mark.parametrize(
    "content", ["not json", json.dumps(["B"]), json.dumps({"procedure": "Z"}), json.dumps({})]
)
def test_llm_reranker_malformed_answers_are_undecided(content: str) -> None:
    reranker = LLMReranker(FakeChat([_answer(content)]))
    assert reranker.choose("x", ["a", "b"]) is None
    assert reranker.calls == 1


class DictStore:
    def __init__(self) -> None:
        self.data: dict[str, Choice] = {}

    def get(self, key: str) -> Choice | None:
        return self.data.get(key)

    def put(self, key: str, choice: Choice) -> None:
        self.data[key] = choice


def test_cached_reranker_asks_once_per_question() -> None:
    inner = ScriptedReranker(1)
    store = DictStore()
    cached = CachedReranker(inner, store, "qwen")
    assert cached.choose("x", ["a", "b"]) == 1
    assert cached.choose("x", ["a", "b"]) == 1
    assert (cached.calls, cached.hits, inner.calls) == (2, 1, 1)
    assert store.data == {choice_key("qwen", "x", ["a", "b"]): Choice(index=1)}


def test_cached_reranker_remembers_undecided_answers() -> None:
    inner = ScriptedReranker(None)
    cached = CachedReranker(inner, DictStore(), "qwen")
    assert cached.choose("x", ["a", "b"]) is None
    assert cached.choose("x", ["a", "b"]) is None
    assert inner.calls == 1


def test_choice_key_covers_model_text_and_candidates() -> None:
    key = choice_key("qwen", "x", ["a", "b"])
    assert key == choice_key("qwen", "x", ("a", "b"))
    assert (
        len(
            {
                key,
                choice_key("other", "x", ["a", "b"]),
                choice_key("qwen", "y", ["a", "b"]),
                choice_key("qwen", "x", ["b", "a"]),
            }
        )
        == 4
    )

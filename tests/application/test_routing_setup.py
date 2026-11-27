from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from sslcs.application.rerank import RerankConfig, RerankingRouter
from sslcs.application.routing import RouterConfig, SkillRouter
from sslcs.application.routing_setup import RoutingSetup, make_router
from sslcs.domain.ids import TicketId
from sslcs.domain.skill import Skill
from sslcs.domain.ticket import Ticket
from tests.fakes import KeywordEmbedder
from tests.helpers import example_data, example_skill

EMBEDDER = KeywordEmbedder(["refund", "money", "login", "email"])
PLAIN = RoutingSetup(name="plain", embed_model="keyword", route_threshold=0.5)
FULL = RoutingSetup(
    name="full",
    embed_model="keyword",
    router=RouterConfig(top_k=2, max_exemplars=5),
    rerank=RerankConfig(margin=1.0),
    route_threshold=0.5,
)


class LastChoice:
    calls = 0

    def choose(self, text: str, summaries: Sequence[str]) -> int | None:
        return len(summaries) - 1


def _skills() -> list[Skill]:
    data = example_data("request_refund")
    data["provenance"]["evidence"] = ["e1"]
    return [Skill.model_validate(data), example_skill("authenticate_customer")]


def test_setup_names_are_file_safe() -> None:
    for bad in ("", "V2", "a b", "-x", "a/b"):
        with pytest.raises(ValidationError):
            RoutingSetup(name=bad, embed_model="m", route_threshold=0.5)
    assert not PLAIN.uses_exemplars
    assert FULL.uses_exemplars


def test_plain_setup_is_the_embedding_router() -> None:
    router = make_router(PLAIN, _skills(), EMBEDDER)
    assert isinstance(router, SkillRouter)
    assert router.unit_ids == ["request_refund", "authenticate_customer"]


def test_full_setup_adds_exemplars_and_reranking() -> None:
    exemplars = {TicketId("e1"): "email money"}
    router = make_router(FULL, _skills(), EMBEDDER, exemplars=exemplars, reranker=LastChoice())
    assert isinstance(router, RerankingRouter)
    (result,) = router.route([Ticket(ticket_id=TicketId("t"), text="refund money")])
    assert result.reranked
    assert result.top is not None
    assert result.top.unit_id == "authenticate_customer"  # the reranker's (last) choice


def test_missing_pieces_are_errors() -> None:
    other = PLAIN.model_copy(update={"embed_model": "bge"})
    with pytest.raises(ValueError, match="needs bge, got keyword"):
        make_router(other, _skills(), EMBEDDER)
    with pytest.raises(ValueError, match="pass exemplars"):
        make_router(FULL, _skills(), EMBEDDER, reranker=LastChoice())
    with pytest.raises(ValueError, match="pass a reranker"):
        make_router(FULL, _skills(), EMBEDDER, exemplars={})

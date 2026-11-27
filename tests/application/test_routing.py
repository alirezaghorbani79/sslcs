import numpy as np
import pytest
from pydantic import ValidationError

from sslcs.application.routing import (
    EXCLUDED,
    RouterConfig,
    RouteResult,
    SkillRouter,
    profile_text,
    routing_texts,
    skill_summary,
    skill_unit,
)
from sslcs.domain.ids import SkillId, TicketId
from sslcs.domain.skill import Skill, SkillStatus
from sslcs.domain.ticket import Ticket
from tests.fakes import KeywordEmbedder
from tests.helpers import example_data, example_skill

EMBEDDER = KeywordEmbedder(["refund", "money", "email", "account", "login", "status"])


def _ticket(text: str, n: int = 0) -> Ticket:
    return Ticket(ticket_id=TicketId(f"t{n}"), text=text)


def _skills() -> list[Skill]:
    return [example_skill("request_refund"), example_skill("authenticate_customer")]


def test_routing_texts() -> None:
    skill = example_skill("request_refund")
    assert profile_text(skill) == f"Request refund: {skill.scheduling.goal}"
    assert routing_texts(skill)[1:] == list(skill.scheduling.intent_examples)


def test_ranks_every_skill() -> None:
    router = SkillRouter(_skills(), EMBEDDER)
    (result,) = router.route([_ticket("I want my money back, refund please")])
    assert [r.unit_id for r in result.ranked] == ["request_refund", "authenticate_customer"]
    assert result.top is not None
    assert result.top.unit_id == "request_refund"
    assert result.ranked[0].score > result.ranked[1].score
    assert router.unit_ids == ["request_refund", "authenticate_customer"]


def test_negative_keywords_exclude_a_skill() -> None:
    router = SkillRouter(_skills(), EMBEDDER)
    (result,) = router.route([_ticket("what is my refund status")])
    scores = {r.unit_id: r.score for r in result.ranked}
    assert scores["request_refund"] == EXCLUDED
    assert result.ranked[-1].unit_id == "request_refund"


def test_threshold() -> None:
    router = SkillRouter(_skills(), EMBEDDER)
    (on_topic, off_topic) = router.route([_ticket("refund money", 1), _ticket("hello there", 2)])
    assert on_topic.routed(0.6)
    assert not on_topic.routed(0.8)
    assert not off_topic.routed(0.6)
    assert RouteResult(ticket_id=TicketId("x"), ranked=()).top is None
    assert not RouteResult(ticket_id=TicketId("x"), ranked=()).routed(0.0)


def test_retired_skills_are_ignored() -> None:
    retired = example_skill("request_refund").model_copy(update={"status": SkillStatus.RETIRED})
    router = SkillRouter([retired, example_skill("authenticate_customer")], EMBEDDER)
    assert router.unit_ids == ["authenticate_customer"]


def test_empty_inputs() -> None:
    assert SkillRouter(_skills(), EMBEDDER).route([]) == []
    empty = SkillRouter([], EMBEDDER)
    assert empty.scores([_ticket("x")]).shape == (1, 0)
    (result,) = empty.route([_ticket("x")])
    assert result.ranked == ()


def test_score_is_best_matching_text() -> None:
    data = example_data("authenticate_customer")
    data["scheduling"]["intent_examples"] = ["login trouble", "account email"]
    skill = Skill.model_validate(data)
    router = SkillRouter([skill], EMBEDDER)
    scores = router.scores([_ticket("login"), _ticket("email account")])
    expected = EMBEDDER.embed_documents(["login", "login trouble"])
    assert np.isclose(scores[0, 0], float(expected[0] @ expected[1]))
    assert scores[1, 0] > 0.9


def test_skill_ids_are_typed() -> None:
    router = SkillRouter(_skills(), EMBEDDER)
    assert all(isinstance(s, str) for s in router.unit_ids)
    assert SkillId("request_refund") in router.unit_ids


def _with(skill_name: str, examples: list[str], evidence: list[str] = []) -> Skill:  # noqa: B006
    data = example_data(skill_name)
    data["scheduling"]["intent_examples"] = examples
    data["provenance"]["evidence"] = evidence
    return Skill.model_validate(data)


def test_default_config_is_the_original_router() -> None:
    config = RouterConfig()
    assert (config.top_k, config.max_exemplars) == (1, 0)
    skill = _with("authenticate_customer", ["login trouble"], ["e1"])
    unit = skill_unit(skill, {TicketId("e1"): "email email email"})
    assert "email email email" not in unit.texts


def test_config_is_validated() -> None:
    with pytest.raises(ValidationError):
        RouterConfig(top_k=0)
    with pytest.raises(ValidationError):
        RouterConfig(max_exemplars=-1)


def test_exemplars_are_added_capped_and_deduplicated() -> None:
    skill = _with("authenticate_customer", ["login trouble"], ["e1", "e2", "missing", "e3"])
    exemplars = {
        TicketId("e1"): "cannot login",
        TicketId("e2"): "login trouble",  # duplicate of an intent example
        TicketId("e3"): "third",
        TicketId("other"): "not evidence of this skill",
    }
    unit = skill_unit(skill, exemplars, max_exemplars=2)
    assert unit.texts == (profile_text(skill), "login trouble", "cannot login")
    unit = skill_unit(skill, exemplars, max_exemplars=10)
    assert unit.texts == (profile_text(skill), "login trouble", "cannot login", "third")
    assert skill_unit(skill, None, max_exemplars=10).texts == (profile_text(skill), "login trouble")


def test_top_k_scores_are_the_mean_of_the_best_texts() -> None:
    skill = _with("authenticate_customer", ["login", "login email", "status"])
    query = _ticket("login")
    vectors = EMBEDDER.embed_documents(["login", *routing_texts(skill)])
    similarities = sorted((vectors[1:] @ vectors[0]).tolist(), reverse=True)
    top1 = SkillRouter([skill], EMBEDDER).scores([query])[0, 0]
    top2 = SkillRouter([skill], EMBEDDER, RouterConfig(top_k=2)).scores([query])[0, 0]
    top9 = SkillRouter([skill], EMBEDDER, RouterConfig(top_k=9)).scores([query])[0, 0]
    assert np.isclose(top1, similarities[0])
    assert np.isclose(top2, np.mean(similarities[:2]))
    assert np.isclose(top9, np.mean(similarities))  # fewer texts than k: mean of all
    assert top1 >= top2 >= top9


def test_top_k_keeps_negative_keyword_exclusion() -> None:
    router = SkillRouter(_skills(), EMBEDDER, RouterConfig(top_k=3))
    (result,) = router.route([_ticket("what is my refund status")])
    assert {r.unit_id: r.score for r in result.ranked}["request_refund"] == EXCLUDED


def test_exemplars_change_the_ranking() -> None:
    refund = _with("request_refund", ["refund please"], ["e1"])
    login = _with("authenticate_customer", ["login trouble"])
    exemplars = {TicketId("e1"): "email me the money"}
    ticket = _ticket("money email")
    (plain,) = SkillRouter([refund, login], EMBEDDER).route([ticket])
    config = RouterConfig(max_exemplars=5)
    (enriched,) = SkillRouter([refund, login], EMBEDDER, config, exemplars).route([ticket])
    assert plain.ranked[0].score < enriched.ranked[0].score
    assert enriched.top is not None
    assert enriched.top.unit_id == "request_refund"


def test_units_carry_a_summary() -> None:
    skill = _with("authenticate_customer", ["a", "b", "c", "d"])
    assert skill_summary(skill) == f"{profile_text(skill)} (e.g. a; b; c)"
    assert skill_summary(skill, examples=0) == profile_text(skill)
    router = SkillRouter([skill], EMBEDDER)
    assert [u.summary for u in router.units] == [skill_summary(skill)]
    assert not RouteResult(ticket_id=TicketId("x"), ranked=()).reranked

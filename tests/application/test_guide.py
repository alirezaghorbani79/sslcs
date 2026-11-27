"""Skill guidance: the catalog (scheduling layer, ranked) and opening a skill's procedure."""

import pytest

from sslcs.application.routing import SkillRouter
from sslcs.application.runtime.guide import CATALOG, SKILL_PREFIX, SkillGuide
from sslcs.domain.render import to_prompt
from tests.fakes import KeywordEmbedder
from tests.helpers import example_skill

REFUND = example_skill("request_refund")
AUTH = example_skill("authenticate_customer")
EMBEDDER = KeywordEmbedder(["refund", "money", "email", "account", "login"])


def _guide() -> SkillGuide:
    skills = [REFUND, AUTH]
    return SkillGuide(skills, SkillRouter(skills, EMBEDDER))


def test_skills_are_ranked_for_the_latest_message() -> None:
    guide = _guide()
    assert guide.rank("please refund order 7", "c") == ["request_refund", "authenticate_customer"]
    assert guide.rank("my account login fails", "c") == ["authenticate_customer", "request_refund"]
    assert guide.rank("  ", "c") == guide.skill_ids == ["authenticate_customer", "request_refund"]


def test_the_catalog_shows_only_the_scheduling_layer_in_the_given_order() -> None:
    guide = _guide()
    text = guide.catalog(guide.rank("please refund order 7", "c"))
    assert text.startswith(CATALOG)
    assert "skill_..." in CATALOG
    assert REFUND.scheduling.intent_examples[0] == "I want my money back for order 1234"
    example = "I want my money back for order ..."  # a ticket's id is not shown as an example
    refund = f'- `skill_request_refund`: {REFUND.scheduling.goal} (e.g. "{example}")'
    assert refund in text
    assert "changes nothing in the store" in CATALOG
    assert text.index("`skill_request_refund`") < text.index("`skill_authenticate_customer`")
    assert "Steps:" not in text  # the procedure is only shown when opened


def test_opening_a_skill_returns_its_procedure_or_the_valid_ids() -> None:
    guide = _guide()
    assert guide.open("request_refund") == to_prompt(REFUND)
    assert guide.open("refund_please") == (
        "There is no skill `refund_please`. "
        "The skill ids are: authenticate_customer, request_refund."
    )


def test_a_custom_rendering_is_used_and_a_guide_needs_skills() -> None:
    skills = [REFUND]
    guide = SkillGuide(skills, SkillRouter(skills, EMBEDDER), render=lambda s: f"<{s.skill_id}>")
    assert guide.open("request_refund") == "<request_refund>"
    retired = REFUND.model_copy(update={"status": "retired"})
    with pytest.raises(ValueError, match="at least one active skill"):
        SkillGuide([retired], SkillRouter(skills, EMBEDDER))


def test_every_skill_is_a_tool_named_after_it() -> None:
    guide = _guide()
    assert SKILL_PREFIX == "skill_"
    assert guide.tools() == [
        ("skill_authenticate_customer", f"Get the procedure for: {AUTH.scheduling.goal}"),
        ("skill_request_refund", f"Get the procedure for: {REFUND.scheduling.goal}"),
    ]
    assert guide.skill_of("skill_request_refund") == "request_refund"
    assert guide.skill_of("skill_unknown") is None
    assert guide.skill_of("request_refund") is None  # a store tool may share the skill's id


def test_the_tools_a_skill_calls_are_known() -> None:
    guide = _guide()
    assert guide.tools_of("request_refund") == {"get_order", "refund_api"}
    assert guide.tools_of("unknown") == frozenset()

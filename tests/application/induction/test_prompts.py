from sslcs.application.induction.models import SkillDraft, TicketGroup
from sslcs.application.induction.prompts import (
    AUDIT_SYSTEM,
    BACKEND_GUIDANCE,
    CATALOG_SYSTEM,
    EXAMPLE_CATALOG,
    EXAMPLE_SKILL,
    INVENTORY_SYSTEM,
    LEFTOVER_SYSTEM,
    MERGE_SYSTEM,
    SKILL_SYSTEM,
    audit_prompt,
    catalog_prompt,
    inventory_prompt,
    leftover_prompt,
    merge_prompt,
    skill_prompt,
)
from sslcs.application.json_schema import output_schema
from sslcs.domain.condition_syntax import CONDITION_SYNTAX_HELP
from sslcs.domain.layers import ActType, SceneType
from sslcs.domain.skill import Skill
from sslcs.domain.tools import ToolCatalog, check_tool_usage
from tests.helpers import example_skill

GROUP = TicketGroup(
    skill_id="cancel_order", name="Cancel order", description="Cancel it.", tickets=(1, 2)
)


def test_example_skill_is_valid_and_consistent() -> None:
    draft = SkillDraft.model_validate(EXAMPLE_SKILL)
    skill = Skill.model_validate(
        {
            **draft.model_dump(mode="json"),
            "skill_id": "change_shipping_address",
            "version": 1,
            "provenance": {"origin": "manual"},
        }
    )
    assert skill.issues() == []
    assert check_tool_usage(skill, EXAMPLE_CATALOG) == []


def test_skill_guide_states_every_rule() -> None:
    for act in ActType:
        assert act.value in SKILL_SYSTEM
    for scene in SceneType:
        assert scene.value in SKILL_SYSTEM
    for rule in (
        "LAST transition must be unconditional",
        "'guards' lists TOOL NAMES",
        "must contain an ASK_CUSTOMER step",
        "must pass through a RECOVER scene",
        "YIELD_SUCCESS / YIELD_FAIL",
        "END_SUCCESS",
        "Every required entity must be an output",
        "never both",
        "declare EVERY write tool",
        "not LOW if any side effect is irreversible",
        "Do not invent",
        "'prerequisites' may only name",
        "Step ids are unique",
    ):
        assert rule in SKILL_SYSTEM, rule
    assert CONDITION_SYNTAX_HELP in SKILL_SYSTEM
    assert '"change_shipping_address"' in SKILL_SYSTEM


def test_skill_prompt_with_policy() -> None:
    group = TicketGroup(skill_id="cancel_order", name="Cancel", description="d", tickets=(1,))
    catalog = ToolCatalog()
    plain = skill_prompt(group, ["t"], catalog)
    with_policy = skill_prompt(group, ["t"], catalog, policy="  Confirm before any change.\n")
    assert "## Company policy" not in plain
    assert with_policy.startswith(plain.split("\n\nUse paraphrases")[0])
    assert "## Company policy (the skill must follow it" in with_policy
    assert "\nConfirm before any change.\n" in with_policy


def test_backend_guidance_only_for_a_real_backend() -> None:
    group = TicketGroup(skill_id="cancel_order", name="Cancel", description="d", tickets=(1,))
    plain = skill_prompt(group, ["t"], ToolCatalog())
    real = skill_prompt(group, ["t"], ToolCatalog(), real_backend=True)
    assert BACKEND_GUIDANCE not in plain
    assert BACKEND_GUIDANCE in real
    assert "Look things up instead of asking" in BACKEND_GUIDANCE
    assert real.replace("\n\n" + BACKEND_GUIDANCE, "") == plain  # nothing else changes


def test_discovery_prompts() -> None:
    text = audit_prompt("cancel_order", "Cancel", "Cancel an order.", ["a", "b"])
    assert text.startswith("## Skill\ncancel_order: Cancel. Cancel an order.")
    assert "## Tickets (2)\n1. a\n2. b" in text
    assert "If you are unsure, keep the ticket" in AUDIT_SYSTEM
    text = leftover_prompt(["x"], [("cancel_order", "Cancel", "Cancel an order.")])
    assert "## Tickets (1)\n1. x" in text
    assert "- cancel_order: Cancel. Cancel an order." in text
    assert "even if it is the only ticket of its kind" in LEFTOVER_SYSTEM
    assert "unintelligible" in LEFTOVER_SYSTEM


def test_system_prompts_mention_placeholders() -> None:
    for system in (INVENTORY_SYSTEM, SKILL_SYSTEM, AUDIT_SYSTEM, LEFTOVER_SYSTEM):
        assert "{{Order Number}}" in system
    assert "irreversible" in CATALOG_SYSTEM
    assert "merged" in MERGE_SYSTEM


def test_skill_draft_schema_is_self_contained() -> None:
    schema = output_schema(SkillDraft)
    assert "$defs" not in str(schema)
    required = schema["required"]
    assert isinstance(required, list)
    assert set(map(str, required)) == {"name", "scheduling", "structure", "policy"}


def test_inventory_prompt() -> None:
    first = inventory_prompt(["cancel it", "refund?"])
    assert "## Tickets (2)\n1. cancel it\n2. refund?" in first
    assert "'existing' must be empty" in first
    later = inventory_prompt(["x"], [("cancel_order", "Cancel", "Cancel an order.")])
    assert "- cancel_order: Cancel. Cancel an order." in later
    assert "never reuse an existing skill_id" in later


def test_catalog_prompt() -> None:
    first = catalog_prompt([(GROUP, ["cancel 1", "cancel 2"])])
    assert "- cancel_order: Cancel order. Cancel it.\n    e.g. cancel 1" in first
    assert "Propose the tool catalog." in first
    extension = catalog_prompt([(GROUP, [])], EXAMPLE_CATALOG)
    assert "## Tools that already exist" in extension
    assert "- get_order(order_id: identifier) [read]" in extension
    assert "Return ONLY the additional tools" in extension


def test_skill_prompt() -> None:
    text = skill_prompt(GROUP, ["cancel 1"], EXAMPLE_CATALOG, [("auth", "Authenticate.")])
    assert text.startswith("Write the skill 'cancel_order' (Cancel order): Cancel it.")
    assert "## Tickets this skill must handle (1)\n- cancel 1" in text
    assert "update_order_address" in text
    assert "- auth: Authenticate." in text
    assert "scheduling.intent to 'cancel_order'" in text
    assert "(no tools)" in skill_prompt(GROUP, [], EXAMPLE_CATALOG.model_copy(update={"tools": ()}))


def test_merge_prompt() -> None:
    text = merge_prompt(example_skill("request_refund"), example_skill("authenticate_customer"))
    assert "### request_refund: Request refund" in text
    assert "### authenticate_customer" in text
    assert "LOOKUP(get_order)" in text
    assert text.endswith("Should these two skills be merged?")

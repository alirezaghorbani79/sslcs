import pytest
from pydantic import ValidationError

from sslcs.domain.graph import IssueCode
from sslcs.domain.ids import SceneId, StepId
from sslcs.domain.layers import ActType
from sslcs.domain.skill import Skill, SkillStatus
from tests.helpers import example_data, example_skill, step


def test_refund_example_is_valid() -> None:
    skill = example_skill("request_refund")
    assert skill.skill_id == "request_refund"
    assert skill.status is SkillStatus.ACTIVE
    assert skill.is_active
    assert skill.issues() == []
    assert skill.warnings() == []


def test_invalid_skill_cannot_be_constructed() -> None:
    data = example_data("request_refund")
    data["structure"]["entry_scene"] = "S_NOPE"
    step(data, "lookup_order").pop("tool")
    with pytest.raises(ValidationError) as info:
        Skill.model_validate(data)
    message = str(info.value)
    assert IssueCode.UNKNOWN_ENTRY_SCENE in message
    assert IssueCode.TOOL_REQUIRED in message


def test_warnings_do_not_block_construction() -> None:
    data = example_data("request_refund")
    data["policy"]["risk_level"] = "LOW"
    skill = Skill.model_validate(data)
    assert [w.code for w in skill.warnings()] == [IssueCode.RISK_UNDERSTATED]


def test_version_must_be_positive() -> None:
    data = example_data("request_refund")
    data["version"] = 0
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        Skill.model_validate(data)


def test_navigation() -> None:
    skill = example_skill("request_refund")
    entry_scene, entry_step = skill.entry()
    assert (entry_scene.scene_id, entry_step.step_id) == ("S_ACQUIRE", "extract_order")
    scene, found = skill.step(StepId("issue_refund"))
    assert scene.scene_id == "S_REFUND"
    assert found.act is ActType.CALL_TOOL
    assert skill.scene(SceneId("S_VERIFY")).entry_step == "check_eligibility"
    assert len(skill.steps()) == 8
    with pytest.raises(KeyError):
        skill.step(StepId("ghost"))
    with pytest.raises(KeyError):
        skill.scene(SceneId("ghost"))


def test_tools_and_variables() -> None:
    skill = example_skill("request_refund")
    assert skill.tools() == {"get_order", "refund_api"}
    assert skill.variables() == {"ticket", "order_id", "refund_reason", "order", "refund_id"}


def test_control_flow_features() -> None:
    refund = example_skill("request_refund").control_flow()
    assert refund.has_branch
    assert refund.has_loop
    assert refund.has_tool_call
    assert refund.has_irreversible_effect
    assert refund.asks_customer
    assert refund.can_escalate
    auth = example_skill("authenticate_customer").control_flow()
    assert not auth.has_loop
    assert not auth.has_irreversible_effect
    assert not auth.can_escalate


def test_skill_is_hashable_and_comparable() -> None:
    assert example_skill("request_refund") == example_skill("request_refund")
    assert hash(example_skill("request_refund")) == hash(example_skill("request_refund"))

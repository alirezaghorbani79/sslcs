from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from sslcs.domain.ids import SkillId
from sslcs.domain.library import LibraryIssueCode, RejectReason, SkillLibrary
from sslcs.domain.patch import AddSkill, EditSkill, RetireSkill, SkillPatch
from sslcs.domain.result import Err, Ok
from sslcs.domain.skill import Skill, SkillStatus
from tests.helpers import example_skill

REFUND = SkillId("request_refund")
AUTH = SkillId("authenticate_customer")


def _library() -> SkillLibrary:
    return SkillLibrary(
        skills=(example_skill("authenticate_customer"), example_skill("request_refund"))
    )


def _variant(skill: Skill, **changes: Any) -> Skill:
    return Skill.model_validate({**skill.model_dump(), **changes})


def _ok(result: Ok[SkillLibrary] | Err[Any]) -> SkillLibrary:
    assert isinstance(result, Ok), result
    return result.value


def _rejected(result: Ok[SkillLibrary] | Err[Any]) -> RejectReason:
    assert isinstance(result, Err), result
    reason: RejectReason = result.error.reason
    return reason


def test_basic_queries() -> None:
    library = _library()
    assert len(library) == 2
    assert library.get(REFUND) is not None
    assert library.get(SkillId("ghost")) is None
    assert [s.skill_id for s in library.active()] == [AUTH, REFUND]


def test_duplicate_ids_rejected() -> None:
    refund = example_skill("request_refund")
    with pytest.raises(ValidationError, match="duplicate skill ids"):
        SkillLibrary(skills=(refund, refund))


def test_add() -> None:
    new = _variant(example_skill("request_refund"), skill_id="refund_v2")
    library = _ok(_library().apply(AddSkill(skill=new, rationale="new cluster")))
    assert library.get(SkillId("refund_v2")) == new
    assert len(_library()) == 2  # original untouched


def test_add_rejections() -> None:
    refund = example_skill("request_refund")
    assert (
        _rejected(_library().apply(AddSkill(skill=refund, rationale="r")))
        is RejectReason.DUPLICATE_SKILL
    )
    v2 = _variant(refund, skill_id="other", version=2)
    assert (
        _rejected(_library().apply(AddSkill(skill=v2, rationale="r"))) is RejectReason.BAD_VERSION
    )


def test_edit() -> None:
    edited = _variant(example_skill("request_refund"), version=2, name="Refund (edited)")
    patch = EditSkill(skill_id=REFUND, base_version=1, new_skill=edited, rationale="threshold")
    library = _ok(_library().apply(patch))
    updated = library.get(REFUND)
    assert updated is not None
    assert updated.version == 2
    assert updated.name == "Refund (edited)"
    assert [s.skill_id for s in library.skills] == [AUTH, REFUND]  # order preserved


@pytest.mark.parametrize(
    ("skill_id", "base", "changes", "reason"),
    [
        ("ghost", 1, {"version": 2}, RejectReason.UNKNOWN_SKILL),
        ("request_refund", 3, {"version": 4}, RejectReason.VERSION_CONFLICT),
        ("request_refund", 1, {"version": 2, "skill_id": "other"}, RejectReason.ID_MISMATCH),
        ("request_refund", 1, {"version": 1}, RejectReason.BAD_VERSION),
        ("request_refund", 1, {"version": 2, "status": "retired"}, RejectReason.BAD_VERSION),
    ],
)
def test_edit_rejections(
    skill_id: str, base: int, changes: dict[str, Any], reason: RejectReason
) -> None:
    new = _variant(example_skill("request_refund"), **changes)
    patch = EditSkill(skill_id=SkillId(skill_id), base_version=base, new_skill=new, rationale="r")
    assert _rejected(_library().apply(patch)) is reason


def test_retire_then_changes_rejected() -> None:
    library = _ok(
        _library().apply(RetireSkill(skill_id=REFUND, base_version=1, rationale="unused"))
    )
    retired = library.get(REFUND)
    assert retired is not None
    assert retired.status is SkillStatus.RETIRED
    assert retired.version == 2
    assert [s.skill_id for s in library.active()] == [AUTH]
    again = RetireSkill(skill_id=REFUND, base_version=2, rationale="r")
    assert _rejected(library.apply(again)) is RejectReason.RETIRED
    edit = EditSkill(
        skill_id=REFUND,
        base_version=2,
        new_skill=_variant(example_skill("request_refund"), version=3),
        rationale="r",
    )
    assert _rejected(library.apply(edit)) is RejectReason.RETIRED


def test_retire_version_conflict() -> None:
    patch = RetireSkill(skill_id=REFUND, base_version=5, rationale="r")
    assert _rejected(_library().apply(patch)) is RejectReason.VERSION_CONFLICT


def test_patch_parses_by_kind() -> None:
    adapter: TypeAdapter[SkillPatch] = TypeAdapter(SkillPatch)
    patch = adapter.validate_python(
        {"kind": "retire", "skill_id": "request_refund", "base_version": 1, "rationale": "x"}
    )
    assert isinstance(patch, RetireSkill)
    with pytest.raises(ValidationError):
        adapter.validate_python(
            {"kind": "retire", "skill_id": "x", "base_version": 1, "rationale": " "}
        )


def test_library_issues() -> None:
    assert _library().issues() == []
    alone = SkillLibrary(skills=(example_skill("request_refund"),))
    assert [i.code for i in alone.issues()] == [LibraryIssueCode.UNKNOWN_PREREQUISITE]
    retired = _ok(_library().apply(RetireSkill(skill_id=AUTH, base_version=1, rationale="r")))
    assert [i.code for i in retired.issues()] == [LibraryIssueCode.RETIRED_PREREQUISITE]


def test_prerequisite_cycle() -> None:
    auth = example_skill("authenticate_customer")
    scheduling = auth.scheduling.model_copy(update={"prerequisites": (REFUND,)})
    cyclic = SkillLibrary(
        skills=(_variant(auth, scheduling=scheduling.model_dump()), example_skill("request_refund"))
    )
    cycle = {i.skill_id for i in cyclic.issues() if i.code is LibraryIssueCode.PREREQUISITE_CYCLE}
    assert cycle == {AUTH, REFUND}


def test_skill_issues_lists_warnings() -> None:
    low_risk = _variant(
        example_skill("request_refund"),
        policy={**example_skill("request_refund").policy.model_dump(), "risk_level": "LOW"},
    )
    library = SkillLibrary(skills=(example_skill("authenticate_customer"), low_risk))
    assert list(library.skill_issues()) == [REFUND]

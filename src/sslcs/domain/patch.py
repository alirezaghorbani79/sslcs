"""Typed changes to a skill library, proposed by the teacher model from operator feedback.

An edit carries the complete new skill rather than a JSON patch, so the result is validated as a
whole and the readable diff is the diff of two YAML files. ``base_version`` gives optimistic
concurrency: a patch computed against an outdated version is rejected.
"""

from typing import Annotated, Literal

from pydantic import Field

from sslcs.domain.base import Frozen
from sslcs.domain.ids import ID, NON_EMPTY, SkillId, TicketId
from sslcs.domain.skill import Skill


class _PatchBase(Frozen):
    rationale: Annotated[str, NON_EMPTY]
    evidence: tuple[TicketId, ...] = ()
    """Tickets whose feedback motivated the change."""


class EditSkill(_PatchBase):
    kind: Literal["edit"] = "edit"
    skill_id: Annotated[SkillId, ID]
    base_version: Annotated[int, Field(ge=1)]
    new_skill: Skill


class AddSkill(_PatchBase):
    kind: Literal["add"] = "add"
    skill: Skill


class RetireSkill(_PatchBase):
    kind: Literal["retire"] = "retire"
    skill_id: Annotated[SkillId, ID]
    base_version: Annotated[int, Field(ge=1)]


type SkillPatch = Annotated[EditSkill | AddSkill | RetireSkill, Field(discriminator="kind")]

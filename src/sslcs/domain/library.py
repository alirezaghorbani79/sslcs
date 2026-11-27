"""An immutable, versioned collection of skills and the rules for changing it."""

from enum import StrEnum
from typing import Self

from pydantic import model_validator

from sslcs.domain.base import Frozen
from sslcs.domain.graph import Issue
from sslcs.domain.ids import SkillId
from sslcs.domain.patch import AddSkill, EditSkill, RetireSkill, SkillPatch
from sslcs.domain.result import Err, Ok, Result
from sslcs.domain.skill import Skill, SkillStatus


class RejectReason(StrEnum):
    UNKNOWN_SKILL = "unknown_skill"
    DUPLICATE_SKILL = "duplicate_skill"
    VERSION_CONFLICT = "version_conflict"
    ID_MISMATCH = "id_mismatch"
    BAD_VERSION = "bad_version"
    RETIRED = "retired"


class PatchRejected(Frozen):
    reason: RejectReason
    message: str


class LibraryIssueCode(StrEnum):
    UNKNOWN_PREREQUISITE = "unknown_prerequisite"
    RETIRED_PREREQUISITE = "retired_prerequisite"
    PREREQUISITE_CYCLE = "prerequisite_cycle"


class LibraryIssue(Frozen):
    code: LibraryIssueCode
    skill_id: SkillId
    message: str


class SkillLibrary(Frozen):
    skills: tuple[Skill, ...] = ()

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        ids = [s.skill_id for s in self.skills]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate skill ids in library: {dupes}")
        return self

    def __len__(self) -> int:
        return len(self.skills)

    def get(self, skill_id: SkillId) -> Skill | None:
        return next((s for s in self.skills if s.skill_id == skill_id), None)

    def active(self) -> tuple[Skill, ...]:
        return tuple(s for s in self.skills if s.is_active)

    def apply(self, patch: SkillPatch) -> Result["SkillLibrary", PatchRejected]:
        match patch:
            case AddSkill(skill=skill):
                return self._add(skill)
            case EditSkill(skill_id=skill_id, base_version=base, new_skill=new):
                return self._edit(skill_id, base, new)
            case RetireSkill(skill_id=skill_id, base_version=base):
                return self._retire(skill_id, base)

    def _replace(self, skill: Skill) -> "SkillLibrary":
        skills = tuple(skill if s.skill_id == skill.skill_id else s for s in self.skills)
        return SkillLibrary(skills=skills)

    def _current(self, skill_id: SkillId, base: int) -> Result[Skill, PatchRejected]:
        current = self.get(skill_id)
        if current is None:
            return _reject(RejectReason.UNKNOWN_SKILL, f"no skill {skill_id!r}")
        if not current.is_active:
            return _reject(RejectReason.RETIRED, f"skill {skill_id!r} is retired")
        if current.version != base:
            return _reject(
                RejectReason.VERSION_CONFLICT,
                f"patch is based on v{base} but {skill_id!r} is at v{current.version}",
            )
        return Ok(current)

    def _add(self, skill: Skill) -> Result["SkillLibrary", PatchRejected]:
        if self.get(skill.skill_id) is not None:
            return _reject(RejectReason.DUPLICATE_SKILL, f"skill {skill.skill_id!r} exists")
        if skill.version != 1 or not skill.is_active:
            return _reject(RejectReason.BAD_VERSION, "a new skill must be active and at v1")
        return Ok(SkillLibrary(skills=(*self.skills, skill)))

    def _edit(
        self, skill_id: SkillId, base: int, new: Skill
    ) -> Result["SkillLibrary", PatchRejected]:
        match self._current(skill_id, base):
            case Err() as rejected:
                return rejected
            case Ok():
                pass
        if new.skill_id != skill_id:
            return _reject(RejectReason.ID_MISMATCH, f"{new.skill_id!r} != {skill_id!r}")
        if new.version != base + 1 or not new.is_active:
            return _reject(RejectReason.BAD_VERSION, f"edited skill must be active at v{base + 1}")
        return Ok(self._replace(new))

    def _retire(self, skill_id: SkillId, base: int) -> Result["SkillLibrary", PatchRejected]:
        match self._current(skill_id, base):
            case Err() as rejected:
                return rejected
            case Ok(value=current):
                retired = current.model_copy(
                    update={"status": SkillStatus.RETIRED, "version": current.version + 1}
                )
                return Ok(self._replace(retired))

    def issues(self) -> list[LibraryIssue]:
        issues: list[LibraryIssue] = []
        for skill in self.active():
            for prereq in skill.scheduling.prerequisites:
                target = self.get(prereq)
                if target is None:
                    issues.append(_issue(LibraryIssueCode.UNKNOWN_PREREQUISITE, skill, prereq))
                elif not target.is_active:
                    issues.append(_issue(LibraryIssueCode.RETIRED_PREREQUISITE, skill, prereq))
        issues += [
            LibraryIssue(
                code=LibraryIssueCode.PREREQUISITE_CYCLE,
                skill_id=skill_id,
                message="skill transitively requires itself",
            )
            for skill_id in self._prerequisite_cycle_members()
        ]
        return issues

    def _prerequisite_cycle_members(self) -> list[SkillId]:
        edges = {s.skill_id: s.scheduling.prerequisites for s in self.active()}

        def reaches_self(start: SkillId) -> bool:
            stack, seen = list(edges.get(start, ())), set[SkillId]()
            while stack:
                node = stack.pop()
                if node == start:
                    return True
                if node not in seen:
                    seen.add(node)
                    stack.extend(edges.get(node, ()))
            return False

        return [skill_id for skill_id in edges if reaches_self(skill_id)]

    def skill_issues(self) -> dict[SkillId, list[Issue]]:
        """Per-skill warnings (errors cannot exist: every ``Skill`` is valid by construction)."""
        return {s.skill_id: w for s in self.skills if (w := s.warnings())}


def _reject(reason: RejectReason, message: str) -> Err[PatchRejected]:
    return Err(PatchRejected(reason=reason, message=message))


def _issue(code: LibraryIssueCode, skill: Skill, prereq: SkillId) -> LibraryIssue:
    return LibraryIssue(code=code, skill_id=skill.skill_id, message=f"prerequisite {prereq!r}")

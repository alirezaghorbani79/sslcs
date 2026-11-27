"""The ``Skill`` aggregate: identity plus the three SSL-CS layers.

Construction runs every ``ERROR``-level check from ``graph`` and fails with the full issue list,
so downstream code can rely on the graph invariants without re-checking.
"""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, model_validator

from sslcs.domain.base import Frozen
from sslcs.domain.graph import (
    Issue,
    Severity,
    bound_variables,
    check_layers,
    has_loop,
    iter_steps,
    tools_used,
)
from sslcs.domain.ids import ID, NON_EMPTY, SceneId, SkillId, StepId, TicketId, ToolName, VarName
from sslcs.domain.layers import (
    ActType,
    PolicyLayer,
    Scene,
    SchedulingLayer,
    Step,
    StructuralLayer,
)


class SkillStatus(StrEnum):
    ACTIVE = "active"
    RETIRED = "retired"


class Origin(StrEnum):
    MANUAL = "manual"
    """Written by a person."""
    INDUCED = "induced"
    """Extracted by the teacher model from raw tickets (offline phase)."""
    REFINED = "refined"
    """Rewritten by the teacher model from operator feedback."""


class Provenance(Frozen):
    origin: Origin
    note: str = ""
    evidence: tuple[TicketId, ...] = ()
    """Tickets the skill (or this revision) was derived from."""


class ControlFlowFeatures(Frozen):
    """Summary flags, as in the SSL paper's scheduling record; derived, never stored."""

    has_branch: bool
    has_loop: bool
    has_tool_call: bool
    has_irreversible_effect: bool
    asks_customer: bool
    can_escalate: bool


class SkillValidationError(ValueError):
    def __init__(self, skill_id: str, issues: list[Issue]) -> None:
        lines = "\n".join(f"  - {issue}" for issue in issues)
        super().__init__(f"skill {skill_id!r} is invalid:\n{lines}")
        self.issues = issues


class Skill(Frozen):
    skill_id: Annotated[SkillId, ID]
    name: Annotated[str, NON_EMPTY]
    version: Annotated[int, Field(ge=1)]
    status: SkillStatus = SkillStatus.ACTIVE
    provenance: Provenance
    scheduling: SchedulingLayer
    structure: StructuralLayer
    policy: PolicyLayer

    @model_validator(mode="after")
    def _well_formed(self) -> Self:
        errors = [i for i in self.issues() if i.severity is Severity.ERROR]
        if errors:
            raise SkillValidationError(self.skill_id, errors)
        return self

    def issues(self) -> list[Issue]:
        return check_layers(self.skill_id, self.scheduling, self.structure, self.policy)

    def warnings(self) -> list[Issue]:
        return [i for i in self.issues() if i.severity is Severity.WARNING]

    @property
    def is_active(self) -> bool:
        return self.status is SkillStatus.ACTIVE

    def scene(self, scene_id: SceneId) -> Scene:
        for scene in self.structure.scenes:
            if scene.scene_id == scene_id:
                return scene
        raise KeyError(scene_id)

    def step(self, step_id: StepId) -> tuple[Scene, Step]:
        """The step with ``step_id`` and its enclosing scene (step ids are unique per skill)."""
        for scene, step in iter_steps(self.structure):
            if step.step_id == step_id:
                return scene, step
        raise KeyError(step_id)

    def steps(self) -> list[Step]:
        return [step for _, step in iter_steps(self.structure)]

    def entry(self) -> tuple[Scene, Step]:
        scene = self.scene(self.structure.entry_scene)
        return scene, self.step(scene.entry_step)[1]

    def tools(self) -> frozenset[ToolName]:
        return tools_used(self.structure)

    def variables(self) -> frozenset[VarName]:
        return bound_variables(self.scheduling, self.structure)

    def control_flow(self) -> ControlFlowFeatures:
        steps = self.steps()
        return ControlFlowFeatures(
            has_branch=any(len(step.next) > 1 for step in steps),
            has_loop=has_loop(self.structure),
            has_tool_call=bool(self.tools()),
            has_irreversible_effect=any(e.irreversible for e in self.policy.side_effects),
            asks_customer=any(step.act is ActType.ASK_CUSTOMER for step in steps),
            can_escalate=bool(self.policy.escalation_rules)
            or bool(self.policy.invariants)
            or any(step.act is ActType.ESCALATE for step in steps),
        )

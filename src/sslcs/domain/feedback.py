"""Operator feedback: the four error labels operators attach to wrong system outputs."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field

from sslcs.domain.base import Frozen
from sslcs.domain.ids import ID, NON_EMPTY, SkillId, StepId, TicketId, ToolName


class _LabelBase(Frozen):
    ticket_id: Annotated[TicketId, NON_EMPTY]
    skill_id: Annotated[SkillId, ID] | None
    """Skill the system used (``None`` if routing found no skill)."""
    skill_version: Annotated[int, Field(ge=1)] | None = None
    note: str = ""
    operator_id: str | None = None
    created_at: datetime | None = None


class WrongSkill(_LabelBase):
    """The ticket was routed to the wrong skill (or to none)."""

    kind: Literal["wrong_skill"] = "wrong_skill"
    expected_skill: Annotated[SkillId, ID] | None = None
    """The correct skill, if one exists; ``None`` means a new skill is needed."""


class WrongStep(_LabelBase):
    """The right skill was used but execution went wrong at a particular step."""

    kind: Literal["wrong_step"] = "wrong_step"
    step_id: Annotated[StepId, ID]


class ToolError(_LabelBase):
    """A tool was called with wrong arguments, at the wrong time, or should not have been called."""

    kind: Literal["tool_error"] = "tool_error"
    step_id: Annotated[StepId, ID]
    tool: Annotated[ToolName, ID]


class BadResponse(_LabelBase):
    """The final message to the customer was wrong, incomplete, or inappropriate."""

    kind: Literal["bad_response"] = "bad_response"
    better_response: str | None = None


type FeedbackLabel = Annotated[
    WrongSkill | WrongStep | ToolError | BadResponse, Field(discriminator="kind")
]

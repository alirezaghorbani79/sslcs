"""Structured answers the teacher returns during induction."""

from typing import Annotated

from pydantic import Field

from sslcs.domain.base import Frozen
from sslcs.domain.ids import ID, NON_EMPTY
from sslcs.domain.layers import PolicyLayer, SchedulingLayer, StructuralLayer

type TicketNumber = Annotated[int, Field(ge=1)]
type TicketNumbers = Annotated[tuple[TicketNumber, ...], Field(min_length=1)]


class TicketGroup(Frozen):
    """Tickets that need the same procedure, and the skill that will handle them."""

    skill_id: Annotated[str, ID]
    name: Annotated[str, NON_EMPTY]
    description: Annotated[str, NON_EMPTY]
    """What the customer wants and what the agent must do, in one or two sentences."""
    tickets: TicketNumbers


class ExistingAssignment(Frozen):
    """Tickets that an already existing skill handles (gap-filling rounds only)."""

    skill_id: Annotated[str, ID]
    tickets: TicketNumbers


class SkillInventory(Frozen):
    groups: tuple[TicketGroup, ...]
    existing: tuple[ExistingAssignment, ...] = ()
    unassigned: tuple[TicketNumber, ...] = ()
    """Tickets too vague or off-topic to define or join a skill."""


class TicketRequest(Frozen):
    """One request found in a ticket (a ticket may hold several)."""

    ticket: TicketNumber
    text: Annotated[str, NON_EMPTY]


class RequestSplit(Frozen):
    requests: tuple[TicketRequest, ...]


class ImaginedRequests(Frozen):
    """Customer messages the teacher wrote from the policy alone (the policy-only control)."""

    messages: tuple[Annotated[str, NON_EMPTY], ...]


# The docstring is part of the JSON schema sent to the teacher: keep it verbatim, or cached
# answers no longer match.
class GroupAudit(Frozen):
    """The teacher's second look at one proposed group (Phase 4b)."""

    misfits: tuple[TicketNumber, ...] = ()
    """Tickets whose customer wants a different outcome than the group's skill provides."""
    reason: str = ""


class GroupRefinement(Frozen):
    """The teacher's check whether one group needs more than one procedure (granularity)."""

    subgroups: Annotated[tuple[TicketGroup, ...], Field(min_length=1)]
    """A partition of the group's tickets; one subgroup means the group stays as it is."""
    reason: str = ""


class SkillDraft(Frozen):
    """A skill as the teacher writes it.

    Identity (``skill_id``), version and provenance are set by the pipeline, not by the teacher.
    """

    name: Annotated[str, NON_EMPTY]
    scheduling: SchedulingLayer
    structure: StructuralLayer
    policy: PolicyLayer


class RefusedDeviation(Frozen):
    """A recorded deviation the teacher will not encode because it contradicts the policy."""

    deviation: Annotated[int, Field(ge=1)]
    reason: Annotated[str, NON_EMPTY]


class TraceRepair(Frozen):
    """A skill revised against recorded agent actions (``trace_repair``)."""

    skill: SkillDraft
    refused: tuple[RefusedDeviation, ...] = ()


class MergeDecision(Frozen):
    same_procedure: bool
    """True if both skills serve the same customer goal with the same procedure."""
    reason: Annotated[str, NON_EMPTY]

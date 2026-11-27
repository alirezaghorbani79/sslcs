"""Same-teacher LLM baseline: one prompt that groups the tickets by intent.

The teacher reads the tickets of an induction run in one prompt and groups them by intent, with
no number of groups given and no skill writing. Each group is routed by its tickets' texts, as for
``ours-evidence``. The baseline sees ticket texts only, never a label.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Final

from pydantic import Field

from sslcs.application.induction.prompts import TICKET_NOTE
from sslcs.application.repair import generate_with_repair
from sslcs.application.routing import RoutingUnit
from sslcs.application.teacher import Teacher
from sslcs.domain.base import Frozen
from sslcs.domain.ids import NON_EMPTY, TicketId
from sslcs.domain.ticket import Ticket
from sslcs.ports.llm import TeacherRequest

type MessageNumber = Annotated[int, Field(ge=1)]

TASK: Final = "intent_grouping"

SYSTEM: Final = f"""\
You analyse the messages customers send to a company. {TICKET_NOTE}

Group the messages by the customer's intent: what the customer wants. Messages with the same \
intent belong to the same group, however differently they are phrased; messages with different \
intents belong to different groups. Give every group a short name (a few words) for its intent.
Refer to messages by their number. Every message number may appear at most once in the whole \
answer. Put messages that are too vague or off-topic to assign in 'unassigned'."""


class IntentGroup(Frozen):
    name: Annotated[str, NON_EMPTY]
    messages: Annotated[tuple[MessageNumber, ...], Field(min_length=1)]


class IntentGrouping(Frozen):
    groups: tuple[IntentGroup, ...]
    unassigned: tuple[MessageNumber, ...] = ()


@dataclass(frozen=True, slots=True)
class Grouping:
    """Named groups of tickets (in the teacher's order) and the tickets left out."""

    groups: tuple[tuple[str, tuple[Ticket, ...]], ...]
    unassigned: tuple[Ticket, ...]


def grouping_prompt(texts: Sequence[str]) -> str:
    lines = [f"{i}. {text}" for i, text in enumerate(texts, start=1)]
    return "\n".join([f"## Messages ({len(texts)})", *lines, "", "Group the messages by intent."])


def check_grouping(answer: IntentGrouping, n_messages: int) -> list[str]:
    numbers = [n for g in answer.groups for n in g.messages] + list(answer.unassigned)
    problems = [
        f"message number {n} does not exist (there are {n_messages} messages)"
        for n in sorted({n for n in numbers if n > n_messages})
    ]
    problems += [
        f"message {n} appears {c} times; each message may appear at most once"
        for n, c in sorted(Counter(numbers).items())
        if c > 1
    ]
    return problems


def group_by_intent(
    teacher: Teacher, tickets: Sequence[Ticket], *, max_repairs: int = 3
) -> Grouping:
    """One teacher call (plus repairs); messages the answer does not mention are unassigned."""
    request = TeacherRequest(
        task=TASK, system=SYSTEM, prompt=grouping_prompt([t.text for t in tickets])
    )
    answer = generate_with_repair(
        teacher,
        request,
        IntentGrouping,
        check=lambda a: check_grouping(a, len(tickets)),
        max_repairs=max_repairs,
    ).value
    mentioned = {n for g in answer.groups for n in g.messages}
    return Grouping(
        groups=tuple((g.name, tuple(tickets[n - 1] for n in g.messages)) for g in answer.groups),
        unassigned=tuple(t for i, t in enumerate(tickets, start=1) if i not in mentioned),
    )


def grouping_units(
    grouping: Grouping, *, prefix: str
) -> tuple[list[RoutingUnit], dict[str, list[TicketId]]]:
    """One routing unit per group (texts: its tickets) and each unit's evidence tickets."""
    units: list[RoutingUnit] = []
    evidence: dict[str, list[TicketId]] = {}
    for index, (name, members) in enumerate(grouping.groups):
        unit_id = f"{prefix}{index:03d}"
        units.append(
            RoutingUnit(
                unit_id=unit_id,
                texts=tuple(dict.fromkeys(t.text for t in members)),
                summary=name,
            )
        )
        evidence[unit_id] = [t.ticket_id for t in members]
    return units, evidence

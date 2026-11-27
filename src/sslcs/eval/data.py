"""Tickets paired with gold labels, for evaluation only.

Pipelines take ``Ticket`` (text only); only evaluation code sees ``LabeledTicket``, so gold labels
cannot leak into induction or routing.
"""

from collections.abc import Mapping, Sequence
from typing import Annotated

from sslcs.domain.base import Frozen
from sslcs.domain.ids import NON_EMPTY, TicketId
from sslcs.domain.ticket import Ticket


class LabeledTicket(Frozen):
    ticket: Ticket
    intent: Annotated[str, NON_EMPTY]
    category: str = ""
    response: str = ""
    """The historical agent reply, when the corpus has one. Only baselines that are defined on
    dialogues (Orchestration-Free) receive it; the induction pipeline never does."""
    dialogue: str = ""
    """The whole historical conversation, when the corpus has one (ABCD). Only the input setting
    that reads whole conversations receives it."""
    actions: tuple[str, ...] = ()
    """The agent's gold actions in order, when the corpus records them (ABCD); for evaluation
    only."""


def tickets(items: Sequence[LabeledTicket]) -> list[Ticket]:
    """Strip the labels: what a pipeline is allowed to see."""
    return [item.ticket for item in items]


def gold_intents(items: Sequence[LabeledTicket]) -> Mapping[TicketId, str]:
    return {item.ticket.ticket_id: item.intent for item in items}

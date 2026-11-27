"""A raw, unlabeled support ticket as it enters the system."""

from datetime import datetime
from typing import Annotated

from pydantic import Field

from sslcs.domain.base import Frozen
from sslcs.domain.ids import NON_EMPTY, TicketId


class Ticket(Frozen):
    ticket_id: Annotated[TicketId, NON_EMPTY]
    text: Annotated[str, NON_EMPTY]
    channel: str = "unknown"
    created_at: datetime | None = None
    metadata: dict[str, str] = Field(default_factory=dict[str, str])
    """Source-specific fields (dataset name, gold intent for evaluation, ...). Never shown to models
    during induction or execution unless a pipeline stage explicitly opts in."""

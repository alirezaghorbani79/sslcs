"""End-to-end handling of a ticket: route to a skill, then execute it (the SSL-CS runtime)."""

from collections.abc import Sequence
from typing import Final

from sslcs.application.routing import RouteResult, TicketRouter
from sslcs.application.runtime.executor import ExecutionResult, GraphExecutor
from sslcs.domain.base import Frozen
from sslcs.domain.ids import QueueName
from sslcs.domain.library import SkillLibrary
from sslcs.domain.skill import Skill
from sslcs.domain.ticket import Ticket
from sslcs.domain.trace import Outcome
from sslcs.ports.runtime import CustomerChannel

FALLBACK_QUEUE: Final = QueueName("support")
"""Where tickets go that no skill matches."""


class HandledTicket(Frozen):
    ticket: Ticket
    route: RouteResult
    routed: bool
    """False if no skill was similar enough; the ticket then goes to a human."""
    execution: ExecutionResult | None
    outcome: Outcome
    queue: QueueName | None


class SupportAgent:
    def __init__(
        self,
        library: SkillLibrary,
        router: TicketRouter,
        executor: GraphExecutor,
        *,
        route_threshold: float,
        fallback_queue: QueueName = FALLBACK_QUEUE,
    ) -> None:
        self._skills: dict[str, Skill] = {s.skill_id: s for s in library.active()}
        unknown = set(router.unit_ids) - set(self._skills)
        if unknown:
            raise ValueError(
                f"the router ranks units that are not active skills: {sorted(unknown)}"
            )
        self._router = router
        self._executor = executor
        self._threshold = route_threshold
        self._fallback = fallback_queue

    def handle(self, ticket: Ticket, channel: CustomerChannel) -> HandledTicket:
        (route,) = self._router.route([ticket])
        top = route.top
        if top is None or not route.routed(self._threshold):
            return HandledTicket(
                ticket=ticket,
                route=route,
                routed=False,
                execution=None,
                outcome=Outcome.ESCALATED,
                queue=self._fallback,
            )
        skill = self._skills[top.unit_id]
        execution = self._executor.run(skill, ticket, channel)
        return HandledTicket(
            ticket=ticket,
            route=route,
            routed=True,
            execution=execution,
            outcome=execution.outcome,
            queue=execution.queue,
        )

    def handle_all(
        self, tickets: Sequence[Ticket], channels: Sequence[CustomerChannel]
    ) -> list[HandledTicket]:
        return [self.handle(t, c) for t, c in zip(tickets, channels, strict=True)]

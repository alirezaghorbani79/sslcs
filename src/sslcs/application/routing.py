"""Embedding router: rank knowledge units (skills, or a baseline's flowchart nodes) for tickets.

A unit has several texts (for a skill: name and goal, each intent example and optionally its raw
evidence tickets). A ticket's score for a unit is the mean cosine similarity of its ``top_k`` best
texts. A ticket containing one of a unit's negative keywords is never routed to that unit.
"""

from collections.abc import Mapping, Sequence
from typing import Annotated, Final, Protocol

import numpy as np
from pydantic import Field

from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.skill import Skill
from sslcs.domain.ticket import Ticket
from sslcs.ports.embedder import Embedder

EXCLUDED: Final = -1.0
"""Score of a unit excluded by a negative keyword (below any cosine similarity in practice)."""


class RouterConfig(Frozen):
    """How units are matched. The defaults are the original router (used during induction, so
    existing libraries stay reproducible)."""

    top_k: Annotated[int, Field(ge=1)] = 1
    """A unit's score is the mean similarity of its ``top_k`` best texts (fewer if it has fewer)."""
    max_exemplars: Annotated[int, Field(ge=0)] = 0
    """Raw evidence tickets of a skill added to its routing texts (0: none)."""


class RoutingUnit(Frozen):
    unit_id: str
    texts: tuple[str, ...]
    negative_keywords: tuple[str, ...] = ()
    summary: str = ""
    """Short human-readable description, shown to a re-ranker ("" = none)."""


class Route(Frozen):
    unit_id: str
    score: float


class RouteResult(Frozen):
    ticket_id: TicketId
    ranked: tuple[Route, ...]
    """Every unit, best first."""
    reranked: bool = False
    """True if a re-ranker reordered the embedding ranking (scores stay the embedding scores)."""

    @property
    def top(self) -> Route | None:
        return self.ranked[0] if self.ranked else None

    def routed(self, threshold: float) -> bool:
        """True if the best unit is similar enough to trust the routing."""
        return self.top is not None and self.top.score >= threshold


class TicketRouter(Protocol):
    """Anything that ranks units for tickets (the embedding router, or it plus a re-ranker)."""

    @property
    def unit_ids(self) -> list[str]: ...

    def route(self, tickets: Sequence[Ticket]) -> list[RouteResult]: ...


def profile_text(skill: Skill) -> str:
    return f"{skill.name}: {skill.scheduling.goal}"


def routing_texts(skill: Skill) -> list[str]:
    return [profile_text(skill), *skill.scheduling.intent_examples]


def skill_summary(skill: Skill, examples: int = 3) -> str:
    shown = skill.scheduling.intent_examples[:examples]
    suffix = f" (e.g. {'; '.join(shown)})" if shown else ""
    return f"{profile_text(skill)}{suffix}"


def skill_unit(
    skill: Skill, exemplars: Mapping[TicketId, str] | None = None, max_exemplars: int = 0
) -> RoutingUnit:
    """The skill's routing unit, plus up to ``max_exemplars`` of its evidence tickets as texts.

    Exact duplicates are dropped so they cannot count twice in a top-k mean.
    """
    texts = routing_texts(skill)
    if exemplars and max_exemplars:
        evidence = [exemplars[t] for t in skill.provenance.evidence if t in exemplars]
        texts += evidence[:max_exemplars]
    return RoutingUnit(
        unit_id=skill.skill_id,
        texts=tuple(dict.fromkeys(texts)),
        negative_keywords=skill.scheduling.negative_keywords,
        summary=skill_summary(skill),
    )


class Router:
    def __init__(
        self,
        units: Sequence[RoutingUnit],
        embedder: Embedder,
        config: RouterConfig | None = None,
    ) -> None:
        self._units = [u for u in units if u.texts]
        self._embedder = embedder
        self._config = config or RouterConfig()
        texts: list[str] = []
        owners: list[int] = []
        for index, unit in enumerate(self._units):
            texts += unit.texts
            owners += [index] * len(unit.texts)
        self._owners = np.asarray(owners, dtype=np.int64)
        self._doc_vectors = embedder.embed_documents(texts)
        self._negative = [tuple(k.lower() for k in u.negative_keywords) for u in self._units]

    @property
    def unit_ids(self) -> list[str]:
        return [u.unit_id for u in self._units]

    @property
    def units(self) -> list[RoutingUnit]:
        return list(self._units)

    def scores(self, tickets: Sequence[Ticket]) -> np.ndarray:
        """Matrix ``(tickets, units)`` of routing scores."""
        n_units = len(self._units)
        if not tickets or n_units == 0:
            return np.zeros((len(tickets), n_units), dtype=np.float32)
        # Tickets and intent examples are both short customer messages: embed them the same way.
        queries = self._embedder.embed_documents([t.text for t in tickets])
        similarities = queries @ self._doc_vectors.T
        scores = np.full((len(tickets), n_units), -np.inf, dtype=np.float32)
        top_k = self._config.top_k
        for unit_index in range(n_units):
            columns = similarities[:, self._owners == unit_index]
            if top_k == 1:
                scores[:, unit_index] = columns.max(axis=1)
            else:
                scores[:, unit_index] = np.sort(columns, axis=1)[:, -top_k:].mean(axis=1)
        for row, ticket in enumerate(tickets):
            text = ticket.text.lower()
            for unit_index, negatives in enumerate(self._negative):
                if any(keyword in text for keyword in negatives):
                    scores[row, unit_index] = EXCLUDED
        return scores

    def route(self, tickets: Sequence[Ticket]) -> list[RouteResult]:
        scores = self.scores(tickets)
        results: list[RouteResult] = []
        for row, ticket in enumerate(tickets):
            order: list[int] = np.argsort(-scores[row], kind="stable").tolist()
            ranked = tuple(
                Route(unit_id=self._units[i].unit_id, score=round(float(scores[row, i]), 6))
                for i in order
            )
            results.append(RouteResult(ticket_id=ticket.ticket_id, ranked=ranked))
        return results


class SkillRouter(Router):
    """Router over the active skills of a library."""

    def __init__(
        self,
        skills: Sequence[Skill],
        embedder: Embedder,
        config: RouterConfig | None = None,
        exemplars: Mapping[TicketId, str] | None = None,
    ) -> None:
        config = config or RouterConfig()
        units = [skill_unit(s, exemplars, config.max_exemplars) for s in skills if s.is_active]
        super().__init__(units, embedder, config)

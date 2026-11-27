"""A named routing configuration: embedder, unit matching and optional re-ranking.

A setup only changes how a finished library is routed; induction uses its own embedder.
"""

from collections.abc import Mapping, Sequence
from typing import Annotated

from pydantic import Field

from sslcs.application.rerank import RerankConfig, Reranker, RerankingRouter
from sslcs.application.routing import RouterConfig, SkillRouter, TicketRouter
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.skill import Skill
from sslcs.ports.embedder import Embedder


class RoutingSetup(Frozen):
    name: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]*$")]
    """Used in file names (``coverage-<name>.json``)."""
    embed_model: str
    router: RouterConfig = RouterConfig()
    rerank: RerankConfig | None = None
    route_threshold: Annotated[float, Field(ge=-1, le=1)]
    """Best-score cut-off below which a ticket counts as unrouted; depends on the embedder."""

    @property
    def uses_exemplars(self) -> bool:
        return self.router.max_exemplars > 0


def make_router(
    setup: RoutingSetup,
    skills: Sequence[Skill],
    embedder: Embedder,
    *,
    exemplars: Mapping[TicketId, str] | None = None,
    reranker: Reranker | None = None,
) -> TicketRouter:
    """The router ``setup`` describes, over the active ``skills``.

    ``embedder`` must be the setup's model; ``exemplars`` (ticket id -> raw text) are required if
    the setup uses evidence tickets, and ``reranker`` if it re-ranks.
    """
    if embedder.model_name != setup.embed_model:
        raise ValueError(f"setup {setup.name} needs {setup.embed_model}, got {embedder.model_name}")
    if setup.uses_exemplars and exemplars is None:
        raise ValueError(f"setup {setup.name} routes with evidence tickets: pass exemplars")
    router = SkillRouter(skills, embedder, setup.router, exemplars)
    if setup.rerank is None:
        return router
    if reranker is None:
        raise ValueError(f"setup {setup.name} re-ranks: pass a reranker")
    return RerankingRouter(router, reranker, setup.rerank)

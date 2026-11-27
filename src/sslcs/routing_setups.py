"""The named routing setups used in the experiments.

* ``v1``       - bge-small, best-matching text, profile + intent examples.
* ``v2-embed`` - embedding stage of v2: all-mpnet-base-v2, mean of the 3 best texts, plus the
                 raw evidence tickets of each skill as further routing texts.
* ``v2``       - ``v2-embed`` plus local-model re-ranking of close calls.
"""

from typing import Final

from sslcs.application.rerank import RerankConfig
from sslcs.application.routing import RouterConfig
from sslcs.application.routing_setup import RoutingSetup

V1: Final = RoutingSetup(name="v1", embed_model="BAAI/bge-small-en-v1.5", route_threshold=0.82)

V2_EMBED: Final = RoutingSetup(
    name="v2-embed",
    embed_model="sentence-transformers/all-mpnet-base-v2",
    router=RouterConfig(top_k=3, max_exemplars=50),
    route_threshold=0.60,  # same unrouted share on the tuning sample as v1 at 0.82
)

V2: Final = V2_EMBED.model_copy(
    update={"name": "v2", "rerank": RerankConfig(candidates=3, margin=0.12)}
)

SETUPS: Final = {s.name: s for s in (V1, V2_EMBED, V2)}

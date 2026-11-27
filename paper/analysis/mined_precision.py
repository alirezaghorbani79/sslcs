"""Walk precision on dev and the share of paths seen once, for the mined library.

    .venv/bin/python paper/analysis/mined_precision.py

The mined library uses only build conversations (the 200 a library reads and the repair's 1,000
traces) and k = the number of skills of the unrepaired library. Walk precision is the share of a
group's paths that some dev agent took exactly.

Writes paper/analysis/out/mined_precision.json.
"""

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from sslcs.adapters.datasets import registry
from sslcs.adapters.embed.caching import CachingEmbedder
from sslcs.config import Settings
from sslcs.induce import RunConfig, choose_tickets
from sslcs.reroute import load_library
from sslcs.routing_setups import V2_EMBED
from sslcs.trace_repair import load_traces
from sslcs.wiring import build_route_embedder

RUNS = Path("runs/induction")


def main() -> None:
    settings = Settings()
    corpus = registry.load("abcd", settings)
    by_id = {i.ticket.ticket_id: i for i in corpus.items}
    build_ids = {i.ticket.ticket_id for i in corpus.splits.build}
    dev_seqs = {i.actions for i in corpus.splits.dev if i.actions}
    emb = CachingEmbedder(build_route_embedder(V2_EMBED))
    rows = []
    for seed in (0, 1, 2):
        cfg = RunConfig.model_validate_json(
            (RUNS / f"abcd-guided-n200-s{seed}/config.json").read_text()
        )
        read, _ = choose_tickets(corpus.splits, cfg.n, cfg.gap_pool, cfg.seed)
        logged = [by_id[t.ticket.ticket_id] for t in load_traces(corpus, 1000, cfg.seed)]
        pool = [i for i in {i.ticket.ticket_id: i for i in [*read, *logged]}.values() if i.actions]
        assert all(i.ticket.ticket_id in build_ids for i in pool)  # no dev or test conversation
        k = len(load_library(RUNS / f"abcd-guided-n200-s{seed}").active())
        vec = np.asarray(emb.embed_documents([i.ticket.text for i in pool]), dtype=np.float64)
        vec /= np.linalg.norm(vec, axis=1, keepdims=True)
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(vec)
        groups = defaultdict(Counter)
        for item, label in zip(pool, labels, strict=True):
            groups[label][item.actions] += 1
        precision = [sum(s in dev_seqs for s in g) / len(g) for g in groups.values()]
        paths = [s for g in groups.values() for s in g]
        once = [c == 1 for g in groups.values() for c in g.values()]
        rows.append(
            {
                "groups": k,
                "paths": len(paths),
                "paths_per_group": len(paths) / k,
                "walk_precision_dev": statistics.mean(precision),
                "paths_never_on_dev": sum(s not in dev_seqs for s in paths) / len(paths),
                "paths_seen_once": sum(once) / len(once),
            }
        )
    result = {key: statistics.mean(r[key] for r in rows) for key in rows[0]}
    Path("paper/analysis/out/mined_precision.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

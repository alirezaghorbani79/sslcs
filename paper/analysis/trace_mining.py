"""Trace mining at a matched number of paths and with fewer logs.

    .venv/bin/python paper/analysis/trace_mining.py

k-means groups of the opening messages (k = the library's number of skills); each group keeps its
m most frequent action sequences (all of them for m = None). Logs: the 200 messages a library reads
plus 0, 100, 300 or 1,000 recorded build conversations (the repair's own samples). Also reports the
number of paths each variant holds, next to the total walks of the repaired messages + guidelines
libraries.

Writes paper/analysis/out/trace_mining.json.
"""

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from sslcs.adapters.datasets import registry
from sslcs.adapters.embed.caching import CachingEmbedder
from sslcs.application.routing import Router, RoutingUnit
from sslcs.config import Settings
from sslcs.eval.data import tickets
from sslcs.eval.procedure_match import FixedProcedure, GoldTask, SkillGraph, match_task
from sslcs.induce import RunConfig, choose_tickets
from sslcs.procedures import HANDOFF
from sslcs.reroute import load_library
from sslcs.routing_setups import V2_EMBED
from sslcs.trace_repair import load_traces
from sslcs.wiring import build_route_embedder

RUNS = Path("runs/induction")
OUT = Path("paper/analysis/out")


class Union:
    def __init__(self, sequences):
        self.procedures = [FixedProcedure(s) for s in sequences]

    def tools(self):
        return frozenset().union(*(p.tools() for p in self.procedures))

    def reach(self, gold, start=0):
        return max(p.reach(gold, start) for p in self.procedures)

    def ends(self, gold, start=0):
        return frozenset().union(*(p.ends(gold, start) for p in self.procedures))


def main() -> None:
    settings = Settings()
    corpus = registry.load("abcd", settings)
    by_id = {i.ticket.ticket_id: i for i in corpus.items}
    embedder = CachingEmbedder(build_route_embedder(V2_EMBED))
    evaluation = [i for i in corpus.splits.dev if i.actions]
    rows: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
    ours_walks = []
    for seed in (0, 1, 2):
        base = RUNS / f"abcd-guided-n200-s{seed}"
        config = RunConfig.model_validate_json((base / "config.json").read_text())
        read, _ = choose_tickets(corpus.splits, config.n, config.gap_pool, config.seed)
        k = len(load_library(base).active())
        repaired = load_library(RUNS / f"abcd-guided-repair-n200-s{seed}").active()
        ours_walks.append(
            sum(len(SkillGraph(s, handoff=HANDOFF).walks(limit=1000)) for s in repaired)
        )
        for traces in (0, 100, 300, 1000):
            extra = (
                [by_id[t.ticket.ticket_id] for t in load_traces(corpus, traces, config.seed)]
                if traces
                else []
            )
            pool = [
                i for i in {i.ticket.ticket_id: i for i in [*read, *extra]}.values() if i.actions
            ]
            vectors = np.asarray(
                embedder.embed_documents([i.ticket.text for i in pool]), dtype=np.float64
            )
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(vectors)
            groups = defaultdict(list)
            for item, label in zip(pool, labels, strict=True):
                groups[f"k{label}"].append(item)
            units = [
                RoutingUnit(unit_id=g, texts=tuple(i.ticket.text for i in items))
                for g, items in groups.items()
            ]
            routes = [
                r.top.unit_id if r.top else ""
                for r in Router(units, embedder, V2_EMBED.router).route(tickets(evaluation))
            ]
            for m in (1, 3, 5, 8, None):
                graphs, paths = {}, 0
                for g, items in groups.items():
                    seqs = [s for s, _ in Counter(i.actions for i in items).most_common(m)]
                    graphs[g] = Union(seqs)
                    paths += len(seqs)
                matches = [
                    match_task(
                        GoldTask(
                            task_id=i.ticket.ticket_id,
                            requests=(i.ticket.text,),
                            writes=i.actions,
                            reads=(),
                        ),
                        [r],
                        graphs,
                    )
                    for i, r in zip(evaluation, routes, strict=True)
                    if r in graphs
                ]
                n = len(evaluation)
                rows[f"traces={traces}, m={m or 'all'}"].append(
                    (sum(x.complete for x in matches) / n, sum(x.exact for x in matches) / n, paths)
                )
    result = {
        name: {
            "complete": statistics.mean(r[0] for r in v),
            "exact": statistics.mean(r[1] for r in v),
            "paths": statistics.mean(r[2] for r in v),
        }
        for name, v in rows.items()
    } | {"ours (messages + guidelines, repaired): total walks": statistics.mean(ours_walks)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "trace_mining.json").write_text(json.dumps(result, indent=2))
    for k, v in result.items():
        print(k, v)


if __name__ == "__main__":
    main()

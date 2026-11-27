"""A label-free selector between the documented skills and the mined practice.

    .venv/bin/python paper/analysis/selector.py

A request is served by the mined practice of its k-means group (every action sequence the group's
logged conversations show) if the cosine similarity of its opening message to the nearest logged
opening message is at least tau, and otherwise by the skill of the repaired library (messages +
guidelines, repaired, extra-step pass). Evaluated with the full log (the 200 read messages and the
1,000 repair traces) and with the logs of a seeded half of the request types withheld (the same draw
as the guideline holdout). In the second setting the skills' repair still saw every log, so the
skills side is an upper bound there.

Writes paper/analysis/out/selector.json.
"""

import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from sslcs.adapters.datasets import registry
from sslcs.adapters.embed.caching import CachingEmbedder
from sslcs.application.routing import Router, RoutingUnit
from sslcs.config import Settings
from sslcs.eval.data import tickets
from sslcs.eval.procedure_match import FixedProcedure, GoldTask, match_task
from sslcs.induce import RunConfig, choose_tickets
from sslcs.reroute import load_library
from sslcs.routing_setups import V2_EMBED
from sslcs.trace_repair import load_traces
from sslcs.wiring import build_route_embedder

RUNS = Path("runs/induction")
TAUS = (0.0, 0.3, 0.35, 0.4, 0.45, 0.5, 1.01)


class Union:
    def __init__(self, sequences):
        self.procedures = [FixedProcedure(s) for s in sequences]

    def tools(self):
        return frozenset().union(*(p.tools() for p in self.procedures))

    def reach(self, gold, start=0):
        return max(p.reach(gold, start) for p in self.procedures)

    def ends(self, gold, start=0):
        return frozenset().union(*(p.ends(gold, start) for p in self.procedures))


def unit(vectors):
    v = np.asarray(vectors, dtype=np.float64)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def main() -> None:
    settings = Settings()
    corpus = registry.load("abcd", settings)
    by_id = {i.ticket.ticket_id: i for i in corpus.items}
    emb = CachingEmbedder(build_route_embedder(V2_EMBED))
    dev = [i for i in corpus.splits.dev if i.actions]
    dev_vec = unit(emb.embed_queries([i.ticket.text for i in dev]))
    out: dict[str, list[dict]] = defaultdict(list)
    for seed in (0, 1, 2):
        cfg = RunConfig.model_validate_json(
            (RUNS / f"abcd-guided-n200-s{seed}/config.json").read_text()
        )
        read, _ = choose_tickets(corpus.splits, cfg.n, cfg.gap_pool, cfg.seed)
        logged = [by_id[t.ticket.ticket_id] for t in load_traces(corpus, 1000, cfg.seed)]
        full = [i for i in {i.ticket.ticket_id: i for i in [*read, *logged]}.values() if i.actions]
        withheld = registry.held_out_intents("abcd", settings, 0.5, seed)
        skills = {
            t["task_id"]: t
            for t in json.loads(
                (
                    RUNS / f"abcd-guided-repair-xrepair-n200-s{seed}/procedures-v2-embed.json"
                ).read_text()
            )["tasks"]
        }
        k = len(load_library(RUNS / f"abcd-guided-n200-s{seed}").active())
        for setting, pool in (
            ("full logs", full),
            ("half the request types unlogged", [i for i in full if i.intent not in withheld]),
        ):
            vec = unit(emb.embed_documents([i.ticket.text for i in pool]))
            labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(vec)
            groups = defaultdict(list)
            for item, lab in zip(pool, labels, strict=True):
                groups[f"k{lab}"].append(item)
            units = [
                RoutingUnit(unit_id=g, texts=tuple(i.ticket.text for i in its))
                for g, its in groups.items()
            ]
            routes = [
                r.top.unit_id if r.top else ""
                for r in Router(units, emb, V2_EMBED.router).route(tickets(dev))
            ]
            graphs = {g: Union(sorted({i.actions for i in its})) for g, its in groups.items()}
            mined = {}
            for i, r in zip(dev, routes, strict=True):
                if r in graphs:
                    m = match_task(
                        GoldTask(
                            task_id=i.ticket.ticket_id,
                            requests=(i.ticket.text,),
                            writes=i.actions,
                            reads=(),
                        ),
                        [r],
                        graphs,
                    )
                    mined[i.ticket.ticket_id] = (m.complete, m.exact)
            nearest = (dev_vec @ vec.T).max(axis=1)
            parts = {
                "all": dev,
                "unlogged types": [i for i in dev if i.intent in withheld],
                "logged types": [i for i in dev if i.intent not in withheld],
            }
            for tau in TAUS:
                row = {"setting": setting, "tau": tau}
                for part, items in parts.items():
                    idx = {i.ticket.ticket_id: n for i, n in zip(dev, nearest, strict=True)}
                    c = e = used = 0
                    for i in items:
                        tid = i.ticket.ticket_id
                        if idx[tid] >= tau and tid in mined:
                            c += mined[tid][0]
                            e += mined[tid][1]
                            used += 1
                        else:
                            t = skills[tid]
                            c += t["ordered"] == len(t["writes"])
                            e += t["exact"]
                    row[part] = (c / len(items), e / len(items), used / len(items))
                out[f"{setting}, tau={tau}"].append(row)
    summary = {}
    for key, rows in out.items():
        summary[key] = {
            part: tuple(round(statistics.mean(r[part][j] for r in rows), 3) for j in range(3))
            for part in ("all", "unlogged types", "logged types")
        }
    Path("paper/analysis/out/selector.json").write_text(json.dumps(summary, indent=2))
    for key, v in summary.items():
        print(
            f"{key:45s}",
            "  ".join(f"{p}: {c:.3f}/{e:.3f} (mined {u:.2f})" for p, (c, e, u) in v.items()),
        )


if __name__ == "__main__":
    main()

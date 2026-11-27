"""Mined paths ranked by the skills, at mining's path budget, with every request type logged.

    .venv/bin/python paper/analysis/path_ranking.py

For each seed the log is the 200 conversations a library reads and the 1,000 repair traces. The
mined library (k-means groups of the logged opening messages, as in coverage.py at c = 1) offers a
request every action sequence of the group it is routed to. Path ranking offers the same number of
sequences, chosen among those of the 300 logged conversations most similar to the request: a
sequence scores the sum of sim**p over the neighbours that took it, a neighbour routed to the same
skill as the request weighted by 1 + alpha, plus beta if the routed skill's walks reproduce it
exactly. The skills are the full pipeline's (repair, extra-step pass, mined paths). With
alpha = beta = 0 the ranking uses the log alone. The parameters are chosen on dev (leave one seed
out for the dev estimate, all three seeds for test) and applied unchanged to test.

Writes paper/analysis/out/path_ranking.json.
"""

import json
import statistics
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from sklearn.cluster import KMeans

from sslcs.adapters.datasets import registry
from sslcs.adapters.embed.caching import CachingEmbedder
from sslcs.application.routing import Router, RoutingUnit
from sslcs.application.routing_setup import make_router
from sslcs.config import Settings
from sslcs.eval.data import tickets
from sslcs.eval.procedure_match import FixedProcedure, GoldTask, SkillGraph, match_task
from sslcs.induce import InductionReport, RunConfig, choose_tickets
from sslcs.procedures import HANDOFF, run_texts
from sslcs.reroute import load_library
from sslcs.routing_setups import V2_EMBED
from sslcs.trace_repair import load_traces
from sslcs.wiring import build_route_embedder

RUNS = Path("runs/induction")
NEIGHBOURS = 300
LOG_ONLY = [(p, 0.0, 0.0) for p in (1, 2, 4, 8)]
SKILLS = [
    (p, a, b)
    for p, a, b in product((1, 2, 4, 8), (0, 0.5, 1, 3), (0, 0.5, 1, 2, 5))
    if (a, b) != (0, 0)
]


def unit(vectors):
    v = np.asarray(vectors, dtype=np.float64)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def is_subsequence(gold, path) -> bool:
    it = iter(path)
    return all(action in it for action in gold)


def candidates(corpus, emb, items, seed):
    """Per request: gold actions, mining's outcome and path budget, and the ranked candidates."""
    by_id = {i.ticket.ticket_id: i for i in corpus.items}
    cfg = RunConfig.model_validate_json(
        (RUNS / f"abcd-guided-n200-s{seed}/config.json").read_text()
    )
    read, _ = choose_tickets(corpus.splits, cfg.n, cfg.gap_pool, cfg.seed)
    pool = [
        i
        for i in {
            i.ticket.ticket_id: i
            for i in [
                *read,
                *(by_id[t.ticket.ticket_id] for t in load_traces(corpus, 1000, cfg.seed)),
            ]
        }.values()
        if i.actions
    ]
    # the mined library, as in coverage.py at c = 1
    k = len(load_library(RUNS / f"abcd-guided-n200-s{seed}").active())
    vec = unit(emb.embed_documents([i.ticket.text for i in pool]))
    labels = KMeans(n_clusters=min(k, len(pool)), n_init=10, random_state=seed).fit_predict(vec)
    groups = defaultdict(list)
    for item, lab in zip(pool, labels, strict=True):
        groups[f"k{lab}"].append(item)
    units = [
        RoutingUnit(unit_id=g, texts=tuple(i.ticket.text for i in its)) for g, its in groups.items()
    ]
    mined_router = Router(units, emb, V2_EMBED.router)
    sequences = {g: sorted({i.actions for i in its}) for g, its in groups.items()}
    # the skills
    name = f"abcd-guided-repair-xrepair-mrepair-n200-s{seed}"
    library = load_library(RUNS / name).active()
    report = InductionReport.model_validate_json((RUNS / name / "induction.json").read_text())
    router = make_router(V2_EMBED, library, emb, exemplars=run_texts(report, corpus))
    graphs = {str(s.skill_id): SkillGraph(s, handoff=HANDOFF) for s in library}
    pool_skill = [r.top.unit_id if r.top else "" for r in router.route(tickets(pool))]
    item_skill = [r.top.unit_id if r.top else "" for r in router.route(tickets(items))]
    item_group = [r.top.unit_id if r.top else "" for r in mined_router.route(tickets(items))]
    similarity = unit(emb.embed_queries([i.ticket.text for i in items])) @ vec.T
    reproduced: dict[tuple[str, tuple[str, ...]], bool] = {}

    def reproduces(skill: str, seq: tuple[str, ...]) -> bool:
        if (skill, seq) not in reproduced:
            task = GoldTask(task_id="x", requests=("x",), writes=seq, reads=())
            reproduced[skill, seq] = skill in graphs and match_task(task, [skill], graphs).exact
        return reproduced[skill, seq]

    rows = []
    for j, item in enumerate(items):
        group = sequences.get(item_group[j], [])
        task = GoldTask(
            task_id=item.ticket.ticket_id,
            requests=(item.ticket.text,),
            writes=item.actions,
            reads=(),
        )
        m = match_task(task, [item_group[j]], {item_group[j]: _Union(group)}) if group else None
        neighbours = defaultdict(list)
        for p in np.argsort(-similarity[j])[:NEIGHBOURS]:
            neighbours[pool[p].actions].append(
                (float(similarity[j, p]), pool_skill[p] == item_skill[j])
            )
        rows.append(
            {
                "gold": item.actions,
                "budget": len(group),
                "mined": (int(m.complete), int(m.exact)) if m else (0, 0),
                "candidates": {
                    seq: (votes, reproduces(item_skill[j], seq))
                    for seq, votes in neighbours.items()
                },
            }
        )
    return rows


class _Union:
    def __init__(self, sequences):
        self.procedures = [FixedProcedure(s) for s in sequences]

    def tools(self):
        return frozenset().union(*(p.tools() for p in self.procedures))

    def reach(self, gold, start=0):
        return max(p.reach(gold, start) for p in self.procedures)

    def ends(self, gold, start=0):
        return frozenset().union(*(p.ends(gold, start) for p in self.procedures))


def ranked_scores(rows, p, alpha, beta) -> tuple[float, float]:
    """(complete, exact) when each request is offered its ``budget`` best-scored sequences."""
    complete = exact = 0
    for row in rows:
        if not row["budget"]:
            continue
        score = {
            seq: sum(s**p * (1 + alpha * same) for s, same in votes) + beta * skill
            for seq, (votes, skill) in row["candidates"].items()
        }
        offered = sorted(score, key=lambda q: -score[q])[: row["budget"]]
        exact += row["gold"] in offered
        complete += any(is_subsequence(row["gold"], q) for q in offered)
    return complete / len(rows), exact / len(rows)


def interval(a, b, j) -> dict:
    x = [u[j] - v[j] for u, v in zip(a, b, strict=True)]
    m, sd = statistics.mean(x), statistics.stdev(x)
    half = student_t.ppf(0.975, 2) * sd / len(x) ** 0.5
    return {"per_seed": x, "mean": m, "t_interval": (m - half, m + half)}


def main() -> None:
    settings = Settings()
    corpus = registry.load("abcd", settings)
    emb = CachingEmbedder(build_route_embedder(V2_EMBED))
    split_items = {
        "dev": [i for i in corpus.splits.dev if i.actions],
        "test": [i for i in corpus.splits.test if i.actions],
    }
    rows = {
        s: {seed: candidates(corpus, emb, items, seed) for seed in (0, 1, 2)}
        for s, items in split_items.items()
    }
    cache: dict = {}

    def dev(seed, params):
        if (seed, params) not in cache:
            cache[seed, params] = ranked_scores(rows["dev"][seed], *params)[1]
        return cache[seed, params]

    result: dict = {"neighbours": NEIGHBOURS}
    for name, grid in (("log only", LOG_ONLY), ("skills", LOG_ONLY + SKILLS)):
        held_out = []
        for seed in (0, 1, 2):
            chosen = max(grid, key=lambda g, s=seed: sum(dev(t, g) for t in (0, 1, 2) if t != s))
            held_out.append({"seed": seed, "params": chosen, "exact": dev(seed, chosen)})
        final = max(grid, key=lambda g: sum(dev(t, g) for t in (0, 1, 2)))
        test = [ranked_scores(rows["test"][seed], *final) for seed in (0, 1, 2)]
        result[name] = {"dev_held_out": held_out, "params": final, "test_per_seed": test}
    mined = [
        (
            statistics.mean(r["mined"][0] for r in rows["test"][seed]),
            statistics.mean(r["mined"][1] for r in rows["test"][seed]),
        )
        for seed in (0, 1, 2)
    ]
    result["mined test_per_seed"] = mined
    ours, log_only = result["skills"]["test_per_seed"], result["log only"]["test_per_seed"]
    result["differences"] = {
        "skills - mined, exact": interval(ours, mined, 1),
        "skills - mined, complete": interval(ours, mined, 0),
        "skills - log only, exact": interval(ours, log_only, 1),
        "log only - mined, exact": interval(log_only, mined, 1),
    }
    Path("paper/analysis/out/path_ranking.json").write_text(json.dumps(result, indent=2))
    for name in ("skills", "log only"):
        test = result[name]["test_per_seed"]
        complete = statistics.mean(x[0] for x in test)
        exact = statistics.mean(x[1] for x in test)
        params = result[name]["params"]
        print(f"{name}: params {params}, test complete {complete:.3f} exact {exact:.3f}")
    print(
        f"mined: test complete {statistics.mean(x[0] for x in mined):.3f} "
        f"exact {statistics.mean(x[1] for x in mined):.3f}"
    )
    for k, v in result["differences"].items():
        lo, hi = v["t_interval"]
        print(f"{k}: {v['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()

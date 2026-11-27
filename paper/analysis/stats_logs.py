"""Trace-mining baselines, dev walk precision and seed-level t-intervals over the saved ABCD runs.
No teacher calls. Reads paper/analysis/out/stats_main.json, so run stats_main.py first.

    .venv/bin/python paper/analysis/stats_logs.py

Writes paper/analysis/out/stats_logs.json:

* trace mining on the same data: the 200 messages a library reads plus the 1,000 recorded
  conversations its repair uses, grouped (a) by k-means on the opening messages with k = the
  library's number of skills, (b) by the skill the unrepaired library routes each message to, or
  (c) by gold intent. A group's procedure is the set of action sequences its conversations show;
  dev messages are routed to the groups by the same embedding stage and scored like the libraries.
* walk precision on the dev conversations, which neither induction nor repair saw.
* per comparison, the mean difference over seeds with a t-interval over the seeds (n = 3).
"""

import json
import statistics
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from sklearn.cluster import KMeans

from sslcs.adapters.datasets import registry
from sslcs.adapters.embed.caching import CachingEmbedder
from sslcs.application.routing import Router, RoutingUnit
from sslcs.application.routing_setup import make_router
from sslcs.config import Settings
from sslcs.eval.data import LabeledTicket, tickets
from sslcs.eval.procedure_match import FixedProcedure, GoldTask, SkillGraph, match_task
from sslcs.induce import InductionReport, RunConfig, choose_tickets
from sslcs.procedures import HANDOFF, run_texts
from sslcs.reroute import load_library
from sslcs.routing_setups import V2_EMBED
from sslcs.trace_repair import load_traces
from sslcs.wiring import build_route_embedder

RUNS = Path("runs/induction")
OUT = Path("paper/analysis/out")
SEEDS = (0, 1, 2)
TEACHERS = {"Sonnet": "", "Haiku": "haiku-"}
BASES = {
    "guidelines only": "guidelines",
    "messages + guidelines": "guided",
    "placement": "place-real",
}


class Union:
    """Every action sequence a group's conversations show: reproduces any of them, exactly."""

    def __init__(self, sequences: Sequence[tuple[str, ...]]) -> None:
        self.procedures = [FixedProcedure(s) for s in sorted(set(sequences))]

    def tools(self) -> frozenset[str]:
        return frozenset().union(*(p.tools() for p in self.procedures))

    def reach(self, gold: Sequence[str], start: int = 0) -> int:
        return max(p.reach(gold, start) for p in self.procedures)

    def ends(self, gold: Sequence[str], start: int = 0) -> frozenset[int]:
        return frozenset().union(*(p.ends(gold, start) for p in self.procedures))


def score(groups: dict[str, list[LabeledTicket]], embedder, evaluation) -> tuple[float, float]:
    groups = {g: items for g, items in groups.items() if items}
    units = [
        RoutingUnit(unit_id=g, texts=tuple(i.ticket.text for i in items))
        for g, items in groups.items()
    ]
    router = Router(units, embedder, V2_EMBED.router)
    routes = [r.top.unit_id if r.top else "" for r in router.route(tickets(evaluation))]
    graphs = {g: Union([i.actions for i in items]) for g, items in groups.items()}
    matches = [
        match_task(
            GoldTask(
                task_id=i.ticket.ticket_id, requests=(i.ticket.text,), writes=i.actions, reads=()
            ),
            [route],
            graphs,
        )
        for i, route in zip(evaluation, routes, strict=True)
        if route in graphs
    ]
    n = len(evaluation)
    return sum(m.complete for m in matches) / n, sum(m.exact for m in matches) / n


def trace_mining(settings: Settings) -> dict[str, dict[str, float]]:
    corpus = registry.load("abcd", settings)
    by_id = {i.ticket.ticket_id: i for i in corpus.items}
    embedder = CachingEmbedder(build_route_embedder(V2_EMBED))
    evaluation = [i for i in corpus.splits.dev if i.actions]
    out: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for seed in SEEDS:
        base = RUNS / f"abcd-guided-n200-s{seed}"
        config = RunConfig.model_validate_json((base / "config.json").read_text())
        read, _ = choose_tickets(corpus.splits, config.n, config.gap_pool, config.seed)
        traces = load_traces(corpus, 1000, config.seed)
        pool = list(
            {
                i.ticket.ticket_id: i for i in [*read, *(by_id[t.ticket.ticket_id] for t in traces)]
            }.values()
        )
        pool = [i for i in pool if i.actions]
        library = load_library(base).active()
        k = len(library)
        # (a) k-means on the opening messages, k = number of skills
        vectors = np.asarray(
            embedder.embed_documents([i.ticket.text for i in pool]), dtype=np.float64
        )
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(vectors)
        groups: dict[str, list[LabeledTicket]] = defaultdict(list)
        for item, label in zip(pool, labels, strict=True):
            groups[f"k{label}"].append(item)
        out["k-means on opening messages, k = #skills (no labels, no LLM)"].append(
            score(groups, embedder, evaluation)
        )
        # (b) the teacher's grouping: the skill the unrepaired library routes each message to
        report = InductionReport.model_validate_json((base / "induction.json").read_text())
        router = make_router(V2_EMBED, library, embedder, exemplars=run_texts(report, corpus))
        routed = [r.top.unit_id if r.top else "" for r in router.route(tickets(pool))]
        groups = defaultdict(list)
        for item, skill in zip(pool, routed, strict=True):
            if skill:
                groups[skill].append(item)
        out[
            "teacher's grouping (unrepaired library's routing), no guidelines in procedures"
        ].append(score(groups, embedder, evaluation))
        # (c) gold intents (labeled)
        groups = defaultdict(list)
        for item in pool:
            groups[item.intent].append(item)
        out["gold intents (labeled)"].append(score(groups, embedder, evaluation))
    return {
        name: {
            "complete": statistics.mean(c for c, _ in v),
            "exact": statistics.mean(e for _, e in v),
            "per_seed": [(round(c, 4), round(e, 4)) for c, e in v],
        }
        for name, v in out.items()
    }


def dev_walk_precision(settings: Settings) -> dict[str, dict[str, float]]:
    corpus = registry.load("abcd", settings)
    dev = {i.actions for i in corpus.splits.dev if i.actions}
    build = {i.actions for i in corpus.splits.build if i.actions}
    result = {}
    for teacher, t in TEACHERS.items():
        for label, base in BASES.items():
            for stage, suffix in (
                ("before", ""),
                ("repaired", "-repair"),
                ("extra-step", "-repair-xrepair"),
            ):
                dev_p, build_p, either = [], [], []
                for s in SEEDS:
                    for skill in load_library(RUNS / f"abcd-{t}{base}{suffix}-n200-s{s}").active():
                        walks = SkillGraph(skill, handoff=HANDOFF).walks(limit=1000)
                        if not walks:
                            continue
                        dev_p.append(sum(w in dev for w in walks) / len(walks))
                        build_p.append(sum(w in build for w in walks) / len(walks))
                        either.append(sum(w in dev or w in build for w in walks) / len(walks))
                result[f"{teacher}, {label}, {stage}"] = {
                    "dev": statistics.mean(dev_p),
                    "build": statistics.mean(build_p),
                    "never_taken": 1 - statistics.mean(either),
                }
    return result


def t_intervals() -> dict[str, dict]:
    stats = json.loads((OUT / "stats_main.json").read_text())["statistics"]
    q = student_t.ppf(0.975, df=2)
    out = {}
    for name, v in stats.items():
        d = v["per_seed"]
        m, sd = statistics.mean(d), statistics.stdev(d)
        half = q * sd / len(d) ** 0.5
        t_stat = m / (sd / len(d) ** 0.5) if sd else float("inf")
        p = 2 * student_t.sf(abs(t_stat), df=2) if sd else 0.0
        out[name] = {"delta": m, "t_interval": (m - half, m + half), "p_seed_t": p, "per_seed": d}
    return out


def main() -> None:
    settings = Settings()
    result = {
        "trace_mining": trace_mining(settings),
        "dev_walk_precision": dev_walk_precision(settings),
        "t_intervals": t_intervals(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stats_logs.json").write_text(json.dumps(result, indent=2, default=list))
    print(json.dumps(result["trace_mining"], indent=1))


if __name__ == "__main__":
    main()

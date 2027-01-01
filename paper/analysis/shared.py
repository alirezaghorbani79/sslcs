"""Helpers shared by the analyses of the eighth review: runs, routers, scores, and intervals."""

import json
import statistics
from collections.abc import Mapping, Sequence
from functools import cached_property
from pathlib import Path

from scipy.stats import t as student_t

from sslcs.adapters.datasets import registry
from sslcs.adapters.embed.caching import CachingEmbedder
from sslcs.application.induction.trace_repair import Trace, Verdict, classify, graphs_of
from sslcs.application.routing_setup import make_router
from sslcs.config import Settings
from sslcs.domain.skill import Skill
from sslcs.eval.data import LabeledTicket, tickets
from sslcs.eval.procedure_match import FixedProcedure, GoldTask, Procedure, match_task
from sslcs.induce import InductionReport, RunConfig
from sslcs.procedures import run_texts
from sslcs.reroute import load_library
from sslcs.routing_setups import V2_EMBED
from sslcs.trace_repair import load_traces
from sslcs.wiring import build_route_embedder

RUNS = Path("runs/induction")
OUT = Path("paper/analysis/out")
TEACHERS = {"Sonnet": ("", range(6)), "Haiku": ("haiku-", range(3))}
LIBRARIES = {
    "guidelines only": "guidelines",
    "messages + guidelines": "guided",
    "placement": "place-real",
}
MEASURES = ("complete", "exact")
type Score = tuple[float, float]


class Union:
    """Every sequence a unit holds, as one procedure."""

    def __init__(self, sequences: Sequence[tuple[str, ...]]) -> None:
        self.procedures = [FixedProcedure(s) for s in sequences]

    def tools(self) -> frozenset[str]:
        return frozenset().union(*(p.tools() for p in self.procedures))

    def reach(self, gold: Sequence[str], start: int = 0) -> int:
        return max(p.reach(gold, start) for p in self.procedures)

    def ends(self, gold: Sequence[str], start: int = 0) -> frozenset[int]:
        return frozenset().union(*(p.ends(gold, start) for p in self.procedures))


def interval(x: Sequence[float]) -> dict:
    """Mean over seeds with its 95 % t-interval and the two-sided p-value of a zero mean."""
    m, sd = statistics.mean(x), statistics.stdev(x)
    se = sd / len(x) ** 0.5
    half = student_t.ppf(0.975, len(x) - 1) * se
    p = 2 * student_t.sf(abs(m / se), df=len(x) - 1) if se else 0.0
    return {"n": len(x), "mean": m, "t_interval": (m - half, m + half), "p": p, "per_seed": [*x]}


def show(name: str, d: dict) -> str:
    lo, hi = (100 * v for v in d["t_interval"])
    star = "*" if lo > 0 or hi < 0 else " "
    return f"  {name:78s} {100 * d['mean']:+5.1f} ({lo:+.1f}, {hi:+.1f}){star} p={d['p']:.4f}"


def saved(run: str, split: str = "dev") -> Score:
    suffix = "" if split == "dev" else "@test"
    path = RUNS / run / f"procedures-v2-embed{suffix}.json"
    tasks = json.loads(path.read_text())["tasks"]
    n = len(tasks)
    complete = sum(t["ordered"] == len(t["writes"]) for t in tasks)
    return complete / n, sum(t["exact"] for t in tasks) / n


def score(
    routes: Sequence[str], graphs: Mapping[str, Procedure], items: Sequence[LabeledTicket]
) -> Score:
    complete = exact = 0
    for item, routed in zip(items, routes, strict=True):
        if routed in graphs:
            task = GoldTask(
                task_id=item.ticket.ticket_id,
                requests=(item.ticket.text,),
                writes=item.actions,
                reads=(),
            )
            m = match_task(task, [routed], graphs)
            complete += m.complete
            exact += m.exact
    return complete / len(items), exact / len(items)


class Bench:
    """The corpus, its splits, and one cached embedder."""

    def __init__(self) -> None:
        self.settings = Settings()
        self.corpus = registry.load("abcd", self.settings)
        self.embedder = CachingEmbedder(build_route_embedder(V2_EMBED))
        self.splits = {
            "dev": [i for i in self.corpus.splits.dev if i.actions],
            "test": [i for i in self.corpus.splits.test if i.actions],
        }
        self.by_id = {i.ticket.ticket_id: i for i in self.corpus.items}


class Run:
    """An unrepaired library with its traces, their routes and their verdicts."""

    def __init__(self, bench: Bench, name: str) -> None:
        self.bench, self.name = bench, name
        directory = RUNS / name
        self.config = RunConfig.model_validate_json((directory / "config.json").read_text())
        report = InductionReport.model_validate_json((directory / "induction.json").read_text())
        self.skills: dict[str, Skill] = {
            str(s.skill_id): s for s in load_library(directory).active()
        }
        self.texts = dict(run_texts(report, bench.corpus))
        self.traces: list[Trace] = load_traces(bench.corpus, 1000, self.config.seed)
        self.texts |= {t.ticket.ticket_id: t.ticket.text for t in self.traces}

    def routes(self, skills: Mapping[str, Skill], items) -> list[str]:
        router = make_router(
            V2_EMBED, list(skills.values()), self.bench.embedder, exemplars=self.texts
        )
        return [r.top.unit_id if r.top else "" for r in router.route(items)]

    @cached_property
    def verdicts(self) -> list[Verdict]:
        router = make_router(
            V2_EMBED, list(self.skills.values()), self.bench.embedder, exemplars=self.texts
        )
        routed = router.route([t.ticket for t in self.traces])
        return classify(self.traces, routed, graphs_of(list(self.skills.values())))

    def score(self, skills: Mapping[str, Skill], graphs, split: str) -> Score:
        items = self.bench.splits[split]
        return score(self.routes(skills, tickets(items)), graphs, items)

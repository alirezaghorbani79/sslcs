"""A classical process-model repair baseline, without a language model (placed libraries).

    .venv/bin/python paper/analysis/model_repair.py

The same traces, verdicts and supported deviation groups as the trace-verified repair (support of
3 traces and 20 % of a skill's). For each group, after action a the agents used b, which the skill
cannot produce there; the classical repair inserts b after a, as process-model repair inserts a
sub-process where the log does not fit, with no language model and no policy gate. A skill's
repair is kept only if it reproduces more of the group's traces and loses none it reproduced, the
acceptance rule of the trace-verified repair. Libraries are scored on dev (complete and exact),
without and with the routing fix, against the saved runs of the trace-verified repair; walks per
skill measure how permissive each becomes. Sonnet seeds 0-5, Haiku seeds 0-2.

Writes paper/analysis/out/model_repair.json.
"""

import json
import statistics
from pathlib import Path

from scipy.stats import t as student_t

from sslcs.adapters.datasets import registry
from sslcs.adapters.embed.caching import CachingEmbedder
from sslcs.application.induction.trace_repair import START, classify, graphs_of, supported_groups
from sslcs.application.routing_setup import make_router
from sslcs.config import Settings
from sslcs.eval.data import tickets
from sslcs.eval.procedure_match import FixedProcedure, GoldTask, SkillGraph, match_task
from sslcs.induce import InductionReport
from sslcs.procedures import HANDOFF, run_texts
from sslcs.reroute import load_library
from sslcs.routing_setups import V2_EMBED
from sslcs.trace_repair import Kind, load_traces, move_evidence
from sslcs.wiring import build_route_embedder

RUNS = Path("runs/induction")
TEACHERS = {"Sonnet": ("", range(6)), "Haiku": ("haiku-", range(3))}


class Union:
    def __init__(self, procedures):
        self.procedures = list(procedures)

    def tools(self):
        return frozenset().union(*(p.tools() for p in self.procedures))

    def reach(self, gold, start=0):
        return max(p.reach(gold, start) for p in self.procedures)

    def ends(self, gold, start=0):
        return frozenset().union(*(p.ends(gold, start) for p in self.procedures))


def inserted(walk: tuple[str, ...], after: str, missing: str) -> tuple[str, ...] | None:
    if after == START:
        return (missing, *walk)
    if after not in walk:
        return None
    i = walk.index(after) + 1
    return (*walk[:i], missing, *walk[i:])


def reproduces(procedure, actions) -> tuple[bool, bool]:
    task = GoldTask(task_id="x", requests=("x",), writes=actions, reads=())
    m = match_task(task, ["s"], {"s": procedure})
    return m.complete, m.exact


def repaired(skill, groups, traces):
    """The classical repair of one skill: walks with each missing action inserted after its
    predecessor, kept if the group's traces gain and none of the skill's are lost."""
    graph = SkillGraph(skill, handoff=HANDOFF)
    walks = graph.walks(limit=1000)
    extra = {
        w2
        for g in groups
        for w in walks
        if (w2 := inserted(w, g.after, g.missing)) is not None and w2 not in walks
    }
    if not extra:
        return graph, 0
    candidate = Union([graph, *(FixedProcedure(w) for w in sorted(extra))])
    supporting = [t for g in groups for t in g.traces]
    before = [reproduces(graph, traces[t])[0] for t in supporting]
    after = [reproduces(candidate, traces[t])[0] for t in supporting]
    lost = any(b and not a for b, a in zip(before, after, strict=True))
    if sum(after) > sum(before) and not lost:
        return candidate, len(extra)
    return graph, 0


def score(router, graphs, items) -> tuple[float, float]:
    routed = [r.top.unit_id if r.top else "" for r in router.route(tickets(items))]
    complete = exact = 0
    for item, skill in zip(items, routed, strict=True):
        if skill in graphs:
            task = GoldTask(
                task_id=item.ticket.ticket_id,
                requests=(item.ticket.text,),
                writes=item.actions,
                reads=(),
            )
            m = match_task(task, [skill], graphs)
            complete += m.complete
            exact += m.exact
    return complete / len(items), exact / len(items)


def saved(run: str) -> tuple[float, float]:
    library = json.loads((RUNS / run / "procedures-v2-embed.json").read_text())["library"]
    return library["complete"], library["exact"]


def interval(x: list[float]) -> dict:
    m = statistics.mean(x)
    half = student_t.ppf(0.975, len(x) - 1) * statistics.stdev(x) / len(x) ** 0.5
    return {"mean": m, "t_interval": (m - half, m + half), "per_seed": x}


def main() -> None:
    settings = Settings()
    corpus = registry.load("abcd", settings)
    dev = [i for i in corpus.splits.dev if i.actions]
    emb = CachingEmbedder(build_route_embedder(V2_EMBED))
    result: dict = {}
    for teacher, (prefix, seeds) in TEACHERS.items():
        rows = []
        for s in seeds:
            run = f"abcd-{prefix}place-real-n200-s{s}"
            skills = {str(k.skill_id): k for k in load_library(RUNS / run).active()}
            config = json.loads((RUNS / run / "config.json").read_text())
            traces = load_traces(corpus, 1000, config["seed"])
            by_id = {t.ticket.ticket_id: t.actions for t in traces}
            report = InductionReport.model_validate_json(
                (RUNS / run / "induction.json").read_text()
            )
            own = run_texts(report, corpus)
            router = make_router(V2_EMBED, list(skills.values()), emb, exemplars=own)
            routes = router.route([t.ticket for t in traces])
            verdicts = classify(traces, routes, graphs_of(list(skills.values())))
            groups = supported_groups(verdicts, min_traces=3, min_share=0.2)
            graphs = {sid: SkillGraph(k, handoff=HANDOFF) for sid, k in skills.items()}
            fixed = dict(graphs)
            added = 0
            for sid, gs in groups.items():
                fixed[sid], n = repaired(skills[sid], gs, by_id)
                added += n
            moved = dict(skills)
            for v in verdicts:
                if v.kind is Kind.ROUTING:
                    move_evidence(moved, v.trace_id, v.target)
            logged = {t.ticket.ticket_id: t.ticket.text for t in traces}
            moved_router = make_router(
                V2_EMBED, list(moved.values()), emb, exemplars={**own, **logged}
            )
            rows.append(
                {
                    "seed": s,
                    "none (recomputed)": score(router, graphs, dev),
                    "none (saved)": saved(run),
                    "classical insertion": score(router, fixed, dev),
                    "classical insertion + routing fix": score(moved_router, fixed, dev),
                    "LLM revision (saved)": saved(f"abcd-{prefix}place-real-prepair-n200-s{s}"),
                    "LLM revision + routing fix (saved)": saved(
                        f"abcd-{prefix}place-real-repair-n200-s{s}"
                    ),
                    "walks added by the classical repair": added,
                    "skills with groups": len(groups),
                }
            )
            print(teacher, s, {k: v for k, v in rows[-1].items() if k != "seed"}, flush=True)
        keys = [k for k in rows[0] if isinstance(rows[0][k], tuple)]
        means = {k: tuple(statistics.mean(r[k][j] for r in rows) for j in (0, 1)) for k in keys}
        contrasts = {
            f"{a} - {b}, {m}": interval([r[a][j] - r[b][j] for r in rows])
            for a, b in (
                ("LLM revision (saved)", "classical insertion"),
                ("LLM revision + routing fix (saved)", "classical insertion + routing fix"),
            )
            for j, m in ((0, "complete"), (1, "exact"))
        }
        result[teacher] = {
            "seeds": list(seeds),
            "means": means,
            "contrasts": contrasts,
            "rows": rows,
        }
    Path("paper/analysis/out/model_repair.json").write_text(json.dumps(result, indent=2))
    for teacher, r in result.items():
        print(f"== {teacher}")
        for k, (c, e) in r["means"].items():
            print(f"  {k:38s} {c:.3f} / {e:.3f}")
        for k, v in r["contrasts"].items():
            lo, hi = v["t_interval"]
            print(f"  {k:70s} {v['mean'] * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]")


if __name__ == "__main__":
    main()

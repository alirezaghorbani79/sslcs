"""Repair against attaching the logged paths to the unrepaired skills without a model.

    .venv/bin/python paper/analysis/attach_or_repair.py

*Attached*: each logged sequence joins the skill its conversation is routed to. *Equal size*: only
the most frequent sequences of each skill, as many as keep the mean number of paths per skill at
most 0.25 above the repaired library's, so that neither side gains from offering more paths.
*Both*: all logged sequences attached to the repaired skills (routed by them) against all of them
attached to the unrepaired ones, at any size.

Cases, dev and test: the full log (Sonnet seeds 0-5, Haiku 0-2; also after the extra-step pass,
seeds 0-2), half of the request types logged (after all three passes), and half of the guidelines
missing or wrong, on the requests of those procedures. Holm correction over the
equal-size comparisons of a split, and over the others.

Writes paper/analysis/out/attach_or_repair.json.
"""

import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping

import numpy as np
from repair_effects import holm
from shared import MEASURES, OUT, Bench, Run, interval, score, show
from source_worth import hits, mean, offered

from sslcs.adapters.datasets import registry
from sslcs.application.induction.trace_repair import graphs_of
from sslcs.eval.data import tickets
from sslcs.trace_repair import load_traces

FULL, HALF = "all types logged", "half the types logged"
MISSING, WRONG = "half the guidelines missing", "half the guidelines wrong"
TOPS = (*range(9), 10**6)
SLACK = 0.25


def cases() -> list[tuple[str, str, str, str, int]]:
    """Case, library, unrepaired run, repaired run, number of seeds."""
    found = []
    names = {"guidelines only": "guidelines", "messages + guidelines": "guided"}
    placed = names | {"placement": "place-real"}
    for teacher, prefix, seeds in (("Sonnet", "", 6), ("Haiku", "haiku-", 3)):
        for label, run in placed.items():
            base = f"abcd-{prefix}{run}"
            found.append(
                (FULL, f"{teacher}, {label}", f"{base}-n200-s", f"{base}-repair-n200-s", seeds)
            )
            found.append(
                (
                    FULL,
                    f"{teacher}, {label}, with extra-step pass",
                    f"{base}-n200-s",
                    f"{base}-repair-xrepair-n200-s",
                    3,
                )
            )
    found.append(
        (
            HALF,
            "Sonnet, messages + guidelines, all passes",
            "abcd-guided-n200-s",
            "abcd-guided-u50-repair-xrepair-mrepair-n200-s",
            3,
        )
    )
    for label, run in names.items():
        base = f"abcd-{run}-h50"
        found.append((MISSING, f"Sonnet, {label}", f"{base}-n200-s", f"{base}-repair-n200-s", 3))
    found.append(
        (
            WRONG,
            "Sonnet, messages + guidelines, with extra-step pass",
            "abcd-guided-c50-n200-s",
            "abcd-guided-c50-repair-xrepair-n200-s",
            3,
        )
    )
    return found


class Skills:
    """A saved library: its paths, routes, and the logged sequences of each skill."""

    def __init__(self, bench: Bench, name: str, log) -> None:
        run = Run(bench, name)
        graphs = graphs_of(list(run.skills.values()))
        self.walks = {k: set(g.walks(limit=1000)) for k, g in graphs.items()}
        self.routes = {s: run.routes(run.skills, tickets(i)) for s, i in bench.splits.items()}
        self.own = {  # by the check itself, which also follows loops
            s: np.array(
                [score([r], graphs, [i]) for r, i in zip(self.routes[s], items, strict=True)]
            )
            for s, items in bench.splits.items()
        }
        self.seen: dict[str, Counter] = defaultdict(Counter)
        routes = run.routes(run.skills, [t.ticket for t in log])
        for trace, skill in zip(log, routes, strict=True):
            self.seen[skill][trace.actions] += 1

    def paths(self, top: int) -> Mapping[str, set]:
        return {k: v | {a for a, _ in self.seen[k].most_common(top)} for k, v in self.walks.items()}

    def size(self, top: int = 0) -> float:
        return statistics.mean(len(v) for v in self.paths(top).values())


def main() -> None:
    bench = Bench()
    result: dict = {
        s: {"means": {}, "paths": {}, "equal size": {}, "both": {}} for s in bench.splits
    }
    for case, label, plain, fixed, seeds in cases():
        rows = {s: defaultdict(list) for s in bench.splits}
        size = {s: defaultdict(list) for s in bench.splits}
        for seed in range(seeds):
            log = [t for t in load_traces(bench.corpus, 1000, seed) if t.actions]
            keep = {s: np.ones(len(i), dtype=bool) for s, i in bench.splits.items()}
            if case == HALF:
                order, half = registry.logging_order("abcd", bench.settings, seed)
                logged = set(order[:half])
                log = [t for t in log if bench.by_id[t.ticket.ticket_id].intent in logged]
            if case in (MISSING, WRONG):
                removed = registry.held_out_intents("abcd", bench.settings, 0.5, seed)
                keep = {
                    s: np.array([i.intent in removed for i in items])
                    for s, items in bench.splits.items()
                }
            before, after = (Skills(bench, f"{run}{seed}", log) for run in (plain, fixed))
            top = max(m for m in TOPS if before.size(m) <= after.size() + SLACK)
            versions = {
                "unrepaired": (before, 0),
                "repaired": (after, 0),
                "attached, equal size": (before, top),
                "attached": (before, TOPS[-1]),
                "repaired and attached": (after, TOPS[-1]),
            }
            for split, items in bench.splits.items():
                for name, (skills, m) in versions.items():
                    paths = skills.paths(m)
                    found = hits(skills.routes[split], paths, items)
                    row = np.maximum(skills.own[split], found)[keep[split]]
                    rows[split][name].append(tuple(row.mean(axis=0)))
                    size[split][name].append(offered(skills.routes[split], paths))
        for split in bench.splits:
            out = result[split]
            for name, values in rows[split].items():
                out["means"][f"{case}: {label}: {name}"] = mean(values)
                out["paths"][f"{case}: {label}: {name}"] = statistics.mean(size[split][name])
            for target, a, b in (
                ("equal size", "repaired", "attached, equal size"),
                ("both", "repaired and attached", "attached"),
            ):
                for j, m in enumerate(MEASURES):
                    out[target][f"{case}: {label}, {m}"] = interval(
                        [x[j] - y[j] for x, y in zip(rows[split][a], rows[split][b], strict=True)]
                    )
        print(case, label, flush=True)
    for split, out in result.items():
        print(f"\n===== {split}")
        for target in ("equal size", "both"):
            adjusted = holm({k: d["p"] for k, d in out[target].items()})
            for k, d in out[target].items():
                d["p_holm"] = adjusted[k]
        for name, (a, b) in out["means"].items():
            print(f"  {name:95s} {100 * a:5.1f} / {100 * b:5.1f}  {out['paths'][name]:5.1f} paths")
        for target in ("equal size", "both"):
            print(f" -- {target}")
            for name, d in out[target].items():
                print(show(name, d), f"holm={d['p_holm']:.3f}")
    (OUT / "attach_or_repair.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

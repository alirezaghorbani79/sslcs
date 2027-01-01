"""Checks of the worth of the guidelines: routing, sampling of the conversations, damaged
guidelines against the methods without guidelines, and what the self-check is good for.

    .venv/bin/python paper/analysis/worth_checks.py

Same logs, methods, and libraries as ``source_worth.py`` (Sonnet; dev and test).

*Type given*: every request goes to the unit that most logged conversations of its request type
reach (labels used), for the skills and the mined groups; ABCD's documented sequence of the right
type. *Two-way interval*: seeds and evaluation conversations resampled together (10,000 draws).
*Damaged*: the requests of the missing or wrong procedures only, with mining and retrieval beside
the skills. *Self-check*: against the lead of the same log on the evaluation split; the mean error
of assuming no lead; how often its sign is right; and the points lost by using the option it picks,
beside always using the skills or always the log alone. Also without the conversations whose message
the teacher read, and for the lead over retrieval.

Writes paper/analysis/out/worth_checks.json.
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from documented_log_baseline import routed
from shared import MEASURES, OUT, Bench, interval
from source_worth import (
    CROSS_VALIDATED,
    DRAWS,
    FOLDS,
    MAX_RETRIEVED,
    Library,
    Vectors,
    hits,
    mined,
    offered,
    retrieved,
)

from sslcs.adapters.datasets import registry
from sslcs.eval.data import tickets
from sslcs.induce import RunConfig, choose_tickets
from sslcs.trace_repair import load_traces

LIBRARIES = {"messages + guidelines": "guided", "guidelines only": "guidelines"}
DAMAGED = {
    "missing, messages + guidelines": "guided-h50",
    "missing, guidelines only": "guidelines-h50",
    "wrong, messages + guidelines": "guided-c50",
}
KEYS = (0, 100, 200, 300, 500, 1000, "half")
BOOT = 10_000


def majority(routes, items) -> dict[str, str]:
    """Request type -> the unit most of its conversations are routed to."""
    seen = defaultdict(Counter)
    for unit, item in zip(routes, items, strict=True):
        seen[item.intent][unit] += 1
    return {k: v.most_common(1)[0][0] for k, v in seen.items()}


def matched(vectors, split, log, items, size: float) -> np.ndarray:
    p = min(MAX_RETRIEVED, max(1, round(size)))
    return retrieved(vectors.requests[split], vectors, log, items)[:, p - 1]


def two_way(diffs: np.ndarray) -> dict:
    """``diffs``: seeds x conversations. Percentile interval, both resampled."""
    rng = np.random.default_rng(0)
    s, n = diffs.shape
    means = [diffs[rng.integers(s, size=s)][:, rng.integers(n, size=n)].mean() for _ in range(BOOT)]
    return {
        "mean": float(diffs.mean()),
        "interval": [float(x) for x in np.percentile(means, (2.5, 97.5))],
    }


def main() -> None:  # noqa: PLR0915
    bench = Bench()
    vectors = Vectors(bench)
    kb = {k: tuple(v) for k, v in json.loads(Path("data/abcd/kb.json").read_text()).items()}
    rows = {s: defaultdict(list) for s in bench.splits}  # name -> per seed, per conversation
    given = {s: defaultdict(list) for s in bench.splits}
    damaged = {s: defaultdict(list) for s in bench.splits}
    checks = {s: defaultdict(list) for s in bench.splits}
    overlap = []
    for seed in range(6):
        traces = [t for t in load_traces(bench.corpus, 1000, seed) if t.actions]
        full = [bench.by_id[t.ticket.ticket_id] for t in traces]
        libraries = {
            n: Library(bench, f"abcd-{r}-n200-s{seed}", traces) for n, r in LIBRARIES.items()
        }
        hurt = (
            {n: Library(bench, f"abcd-{r}-n200-s{seed}", traces) for n, r in DAMAGED.items()}
            if seed < 3
            else {}
        )
        removed = registry.held_out_intents("abcd", bench.settings, 0.5, seed)
        k = libraries["messages + guidelines"].size
        order, _ = registry.logging_order("abcd", bench.settings, seed)
        half = set(order[: round(0.5 * len(order))])  # as in source_worth.py
        shuffles = []
        for draw in range(DRAWS):
            shuffled = [*full]
            random.Random(1000 * seed + draw).shuffle(shuffled)
            shuffles.append(shuffled)
        logs = {0: [[]], 1000: [full], "half": [[i for i in full if i.intent in half]]}
        logs |= {n: [s[:n] for s in shuffles] for n in KEYS if n not in logs}

        for key in KEYS:
            cells = {s: defaultdict(list) for s in bench.splits}
            typed = {s: defaultdict(list) for s in bench.splits}
            broken = {s: defaultdict(list) for s in bench.splits}
            for log in logs[key]:
                groups = mined(bench, vectors, log, k, seed) if log else None
                for split, items in bench.splits.items():
                    for name, lib in libraries.items():
                        extra = lib.attached(log)
                        routes = lib.routes[split]
                        row = np.maximum(lib.own[split], hits(routes, extra, items))
                        cells[split][name].append(row)
                        if log:
                            size = offered(routes, lib.paths(log))
                            near = matched(vectors, split, log, items, size)
                            cells[split][f"retrieved as {name}"].append(near)
                        # by every logged conversation of the type, also at smaller logs
                        best = majority([lib.route_of[i.ticket.ticket_id] for i in full], full)
                        paths = lib.paths(log)
                        to = [best.get(i.intent, r) for i, r in zip(items, routes, strict=True)]
                        typed[split][name].append(hits(to, paths, items))
                    seqs = {t: {v} for t, v in kb.items()}
                    typed[split]["documented"].append(hits([i.intent for i in items], seqs, items))
                    if groups:
                        router, paths = groups
                        routes = routed(router, tickets(items))
                        cells[split]["mined"].append(hits(routes, paths, items))
                        best = majority(routed(router, tickets(log)), log)
                        to = [best.get(i.intent, r) for i, r in zip(items, routes, strict=True)]
                        typed[split]["mined"].append(hits(to, paths, items))
                    keep = np.array([i.intent in removed for i in items])
                    for name, lib in hurt.items():
                        routes = lib.routes[split]
                        row = np.maximum(lib.own[split], hits(routes, lib.attached(log), items))
                        broken[split][name].append(row[keep])
                        if log:
                            size = offered(routes, lib.paths(log))
                            near = matched(vectors, split, log, items, size)
                            broken[split][f"retrieved as {name}"].append(near[keep])
                    if hurt:
                        intact = cells[split]["messages + guidelines"][-1][keep]
                        broken[split]["intact, messages + guidelines"].append(intact)
                        if log:
                            broken[split]["mined"].append(cells[split]["mined"][-1][keep])
            for split in bench.splits:
                for source, target in ((cells, rows), (typed, given), (broken, damaged)):
                    for name, found in source[split].items():
                        target[split][f"{key}: {name}"].append(np.mean(found, axis=0))
        # the self-check, per log
        lib = libraries["messages + guidelines"]
        cfg = RunConfig.model_validate_json(
            Path(f"runs/induction/abcd-guided-n200-s{seed}/config.json").read_text()
        )
        chosen, _ = choose_tickets(bench.corpus.splits, cfg.n, cfg.gap_pool, cfg.seed)
        read = {i.ticket.ticket_id for i in chosen}
        overlap.append(sum(i.ticket.ticket_id in read for i in full))
        for n in CROSS_VALIDATED:
            for log in [full] if n == 1000 else [s[:n] for s in shuffles]:
                ours, theirs, near = [], [], []
                size = offered([lib.route_of[i.ticket.ticket_id] for i in log], lib.paths(log))
                for f in range(FOLDS):
                    held = log[f::FOLDS]
                    rest = [i for j, i in enumerate(log) if j % FOLDS != f]
                    routes = [lib.route_of[i.ticket.ticket_id] for i in held]
                    own = np.array([lib.own_log[i.ticket.ticket_id] for i in held])
                    ours.extend(np.maximum(own, hits(routes, lib.attached(rest), held)))
                    router, paths = mined(bench, vectors, rest, lib.size, seed)
                    theirs.extend(hits(routed(router, tickets(held)), paths, held))
                    p = min(MAX_RETRIEVED, max(1, round(size)))
                    near.extend(retrieved(vectors.log(held), vectors, rest, held)[:, p - 1])
                asked = [i for f in range(FOLDS) for i in log[f::FOLDS]]
                new = np.array([i.ticket.ticket_id not in read for i in asked])
                ours, theirs, near = map(np.array, (ours, theirs, near))
                router, paths = mined(bench, vectors, log, lib.size, seed)
                for split, items in bench.splits.items():
                    routes = lib.routes[split]
                    row = np.maximum(lib.own[split], hits(routes, lib.attached(log), items))
                    base = hits(routed(router, tickets(items)), paths, items)
                    other = matched(vectors, split, log, items, offered(routes, lib.paths(log)))
                    checks[split][n].append(
                        {
                            "mined": (
                                (ours - theirs).mean(axis=0),
                                (row - base).mean(axis=0),
                            ),
                            "mined, unread": (
                                (ours - theirs)[new].mean(axis=0),
                                (row - base).mean(axis=0),
                            ),
                            "retrieved": (
                                (ours - near).mean(axis=0),
                                (row - other).mean(axis=0),
                            ),
                        }
                    )
        print("seed", seed, flush=True)

    result: dict = {"read messages in the log": overlap}
    for split in bench.splits:
        out: dict = {"type given": {}, "type given, leads": {}, "two-way": {}, "damaged": {}}
        out |= {"damaged, leads": {}, "self-check": {}}
        for name, found in given[split].items():
            out["type given"][name] = list(np.mean([f.mean(axis=0) for f in found], axis=0))
        for name, found in damaged[split].items():
            out["damaged"][name] = list(np.mean([f.mean(axis=0) for f in found], axis=0))
        for key in KEYS[1:]:
            for name in LIBRARIES:
                for j, m in enumerate(MEASURES):
                    a, b = given[split][f"{key}: {name}"], given[split][f"{key}: mined"]
                    out["type given, leads"][f"{key}: {name} - mined, {m}"] = interval(
                        [float((x - y)[:, j].mean()) for x, y in zip(a, b, strict=True)]
                    )
                    for other in ("mined", f"retrieved as {name}"):
                        a, b = rows[split][f"{key}: {name}"], rows[split][f"{key}: {other}"]
                        out["two-way"][f"{key}: {name} - {other}, {m}"] = two_way(
                            np.array([(x - y)[:, j] for x, y in zip(a, b, strict=True)])
                        )
            for name in DAMAGED:
                for other in ("mined", f"retrieved as {name}"):
                    a, b = damaged[split][f"{key}: {name}"], damaged[split][f"{key}: {other}"]
                    for j, m in enumerate(MEASURES):
                        out["damaged, leads"][f"{key}: {name} - {other}, {m}"] = interval(
                            [float((x - y)[:, j].mean()) for x, y in zip(a, b, strict=True)]
                        )
        for n, found in checks[split].items():
            for other in ("mined", "mined, unread", "retrieved"):
                for j, m in enumerate(MEASURES):
                    est = np.array([f[other][0][j] for f in found])
                    act = np.array([f[other][1][j] for f in found])
                    out["self-check"][f"{n}: {other}, {m}"] = {
                        "logs": len(found),
                        "estimate": float(est.mean()),
                        "actual": float(act.mean()),
                        "mean error": float(np.abs(est - act).mean()),
                        "largest error": float(np.abs(est - act).max()),
                        "error of assuming no lead": float(np.abs(act).mean()),
                        "sign right": float(((est > 0) == (act > 0)).mean()),
                        # points lost against the better option of each log
                        "lost, by the check": float(
                            np.where(est > 0, np.maximum(-act, 0), np.maximum(act, 0)).mean()
                        ),
                        "lost, always the skills": float(np.maximum(-act, 0).mean()),
                        "lost, always the log alone": float(np.maximum(act, 0).mean()),
                    }
        result[split] = out
    (OUT / "worth_checks.json").write_text(json.dumps(result, indent=2))
    print(result["read messages in the log"])
    for split in bench.splits:
        print(f"\n===== {split}")
        for part in ("type given", "damaged"):
            for name, (a, b) in result[split][part].items():
                print(f"  {part}, {name:60s} {100 * a:5.1f} / {100 * b:5.1f}")
        for part in ("type given, leads", "damaged, leads", "two-way"):
            for name, d in result[split][part].items():
                lo, hi = d.get("t_interval") or d["interval"]
                values = f"{100 * d['mean']:+.1f} ({100 * lo:+.1f}, {100 * hi:+.1f})"
                print(f"  {part}, {name:75s} {values}")
        for name, d in result[split]["self-check"].items():
            print(f"  {name:32s} " + ", ".join(f"{k} {100 * v:.1f}" for k, v in d.items()))


if __name__ == "__main__":
    main()

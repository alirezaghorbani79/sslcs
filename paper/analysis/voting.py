"""Retrieval that votes, and one path chosen without a model.

    .venv/bin/python paper/analysis/voting.py

``source_worth.py`` ranks the logged sequences by the most similar request that had them. Here the
``NEAREST`` most similar conversations vote for their sequence, each with its similarity to the
power ``POWER``; the other sequences follow by similarity. Both were chosen on dev, over 5, 10, 20
and 50 conversations and powers 1, 4, 10 and 20 (mean exact over the log sizes, first path only).

Two parts: (1) the worth and the leads of ``source_worth.py`` against this ranking, any offered
path counting; (2) one path per request without a model, exact: the sequence logged most often for
the routed skill (its first written path if there is none), the one mined most often in its group,
that of the most similar conversation, and the winner of the vote. Skills from messages +
guidelines and from guidelines only, seeds 0-5, dev and test, logs as in ``source_worth.py``.

Writes paper/analysis/out/voting.json.
"""

import json
import random
import statistics
from collections import Counter, defaultdict

import numpy as np
from attached_reader import mined
from shared import MEASURES, OUT, Bench, Run, interval, show
from source_worth import (
    DRAWS,
    MAX_RETRIEVED,
    SIZES,
    Library,
    Vectors,
    contains,
    crossing,
    hits,
    offered,
    retrieved,
)

from sslcs.adapters.datasets import registry
from sslcs.application.induction.trace_repair import graphs_of
from sslcs.trace_repair import load_traces

NEAREST, POWER = 20, 4
GRID = [(k, p) for k in (5, 10, 20, 50) for p in (1, 4, 10, 20)]
LIBRARIES = {
    "messages + guidelines": "abcd-guided-n200-s{}",
    "guidelines only": "abcd-guidelines-n200-s{}",
}
RULES = ("skills + log, most frequent", "mined, most frequent", "nearest", "vote")


def voted(queries: np.ndarray, vectors: Vectors, log, k: int = NEAREST, power: float = POWER):
    """Per request the logged sequences by votes, then by similarity; and the first one's."""
    similar = queries @ vectors.log(log).T
    order = np.argsort(-similar, axis=1, kind="stable")
    found = []
    for row, near in zip(similar, order, strict=True):
        votes: dict = defaultdict(float)
        for j in near[:k]:
            votes[log[j].actions] += max(row[j], 0) ** power
        first = [a for a, _ in sorted(votes.items(), key=lambda x: -x[1])]
        found.append(list(dict.fromkeys([*first, *(log[j].actions for j in near)])))
    return found, similar.max(axis=1)


def reached(ranked: list, items) -> np.ndarray:
    """As ``source_worth.retrieved``, for any ranking."""
    found = np.zeros((len(items), MAX_RETRIEVED, 2))
    for row, (item, paths) in enumerate(zip(items, ranked, strict=True)):
        for n, path in enumerate(paths[:MAX_RETRIEVED]):
            if contains(path, item.actions):
                found[row, n:, 0] = 1
            if path == item.actions:
                found[row, n:, 1] = 1
                break  # equal also contains
    return found


def exact(chosen: list, items) -> np.ndarray:
    return np.array([a == i.actions for a, i in zip(chosen, items, strict=True)], dtype=float)


def the_logs(bench: Bench, full: list, seed: int) -> tuple[dict[str, list[list]], set[str]]:
    """The logs of ``source_worth.py`` for every size and for half of the types."""
    logs: dict[str, list[list]] = defaultdict(list)
    for draw in range(DRAWS):
        shuffled = [*full]
        random.Random(1000 * seed + draw).shuffle(shuffled)
        for n in SIZES[:-1]:
            logs[str(n)].append(shuffled[:n])
    logs[str(SIZES[-1])] = [full]
    order, _ = registry.logging_order("abcd", bench.settings, seed)
    half = set(order[: round(0.5 * len(order))])
    logs["half"] = [[i for i in full if i.intent in half]]
    return logs, half


def main() -> None:  # noqa: PLR0915
    bench = Bench()
    vectors = Vectors(bench)
    one = defaultdict(list)  # (split, cell, rule) -> per seed, exact with one path
    leads = defaultdict(list)  # (split, cell, library, ranking) -> per seed, (complete, exact)
    worth = defaultdict(list)
    grid = defaultdict(list)
    for seed in range(6):
        traces = [t for t in load_traces(bench.corpus, 1000, seed) if t.actions]
        full = [bench.by_id[t.ticket.ticket_id] for t in traces]
        logs, half = the_logs(bench, full, seed)
        libraries = {n: Library(bench, r.format(seed), traces) for n, r in LIBRARIES.items()}
        main_lib = libraries["messages + guidelines"]
        skills = Run(bench, LIBRARIES["messages + guidelines"].format(seed)).skills
        written = {  # in the order of the graph, which is not a ranking
            k: next(iter(g.walks(limit=1000)), ())
            for k, g in graphs_of(list(skills.values())).items()
        }
        for split, items in bench.splits.items():
            queries = vectors.requests[split]
            inside = np.array([i.intent in half for i in items])
            curves = defaultdict(list)
            for cell, draws in logs.items():
                rows, ahead = defaultdict(list), defaultdict(list)
                for log in draws:
                    ranked, _ = voted(queries, vectors, log)
                    counts: dict = defaultdict(Counter)
                    for i in log:
                        counts[main_lib.route_of[i.ticket.ticket_id]][i.actions] += 1
                    chosen = {
                        RULES[0]: [
                            counts[r].most_common(1)[0][0] if counts[r] else written.get(r)
                            for r in main_lib.routes[split]
                        ],
                        RULES[1]: [
                            paths[0] if paths else None
                            for _, paths in mined(
                                bench, vectors, log, items, k=main_lib.size, seed=seed
                            )
                        ],
                        RULES[2]: [
                            log[j].actions for j in (queries @ vectors.log(log).T).argmax(1)
                        ],
                        RULES[3]: [r[0] for r in ranked],
                    }
                    for rule, paths in chosen.items():
                        rows[rule].append(exact(paths, items))
                    if split == "dev" and cell != "half":
                        for k, p in GRID:
                            first = [r[0] for r in voted(queries, vectors, log, k, p)[0]]
                            grid[k, p].append(exact(first, items).mean())
                    ways = {
                        "vote": reached(ranked, items),
                        "similarity": retrieved(queries, vectors, log, items),
                    }
                    for name, lib in libraries.items():
                        routes = lib.routes[split]
                        ours = np.maximum(
                            lib.own[split], hits(routes, lib.attached(log), items)
                        ).mean(axis=0)
                        p = min(MAX_RETRIEVED, max(1, round(offered(routes, lib.paths(log)))))
                        alone = max(1, round(offered(routes, lib.walks)))
                        for way, found in ways.items():
                            scores = found.mean(axis=0)
                            ahead[name, way].append(ours - scores[p - 1])
                            ahead[name, way, "alone"].append(scores[alone - 1])
                for rule, found in rows.items():
                    row = np.mean(found, axis=0)
                    one[split, cell, rule].append(float(row.mean()))
                    if cell == "half":
                        one[split, "half, logged types", rule].append(float(row[inside].mean()))
                        one[split, "half, unlogged types", rule].append(float(row[~inside].mean()))
                for key, found in ahead.items():
                    if key[-1] == "alone":
                        if cell != "half":
                            curves[key[:2]].append(np.mean(found, axis=0))
                    else:
                        leads[split, cell, *key].append(np.mean(found, axis=0))
            for (name, way), values in curves.items():
                own = libraries[name].own[split].mean(axis=0)
                worth[split, name, way].append(
                    [crossing(SIZES, [v[j] for v in values], own[j]) for j in (0, 1)]
                )
        print("seed", seed, flush=True)

    out: dict = {"one path": {}, "one path, leads": {}, "leads": {}, "worth": {}}
    out["dev choice"] = max(grid, key=lambda g: statistics.mean(grid[g]))
    for (split, cell, rule), found in one.items():
        out["one path"][f"{split}, {cell}: {rule}"] = statistics.mean(found)
        for other in RULES:
            if rule == RULES[0] != other:
                out["one path, leads"][f"{split}, {cell}: skills + log - {other}"] = interval(
                    [a - b for a, b in zip(found, one[split, cell, other], strict=True)]
                )
    for (split, cell, name, way), found in leads.items():
        for j, m in enumerate(MEASURES):
            out["leads"][f"{split}, {cell}: {name} - retrieved by {way}, {m}"] = interval(
                [float(f[j]) for f in found]
            )
    for (split, name, way), found in worth.items():
        for j, m in enumerate(MEASURES):
            sizes = [f[j] for f in found]
            known = [x for x in sizes if x is not None]
            out["worth"][f"{split}: {name}, against retrieval by {way}, {m}"] = (
                interval(known) if known == sizes else {"reached": len(known)}
            )
    (OUT / "voting.json").write_text(json.dumps(out, indent=2))
    print("chosen on dev:", out["dev choice"])
    for name, x in out["one path"].items():
        print(f"  {name:55s} {100 * x:.1f}")
    for name, d in (out["one path, leads"] | out["leads"]).items():
        print(show(name, d))
    for name, d in out["worth"].items():
        print(f"  {name:70s}", *([d["mean"], *d["t_interval"]] if "mean" in d else [d]))


if __name__ == "__main__":
    main()

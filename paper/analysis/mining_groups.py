"""Does the worth depend on the number of groups the mining baseline uses?

    .venv/bin/python paper/analysis/mining_groups.py

``source_worth.py`` gives mining as many groups as the messages + guidelines library has skills.
Here the same baseline runs with a fixed number instead (20 to 110; ABCD has 55 request types), on
test, seeds 0-5, over the same logs.

Writes paper/analysis/out/mining_groups.json.
"""

import json
import random
import statistics

from attached_reader import the_log
from shared import OUT, Bench, interval, show
from source_worth import (
    DRAWS,
    LIBRARIES,
    SIZES,
    Library,
    Vectors,
    crossing,
    hits,
    mean,
    mined,
    offered,
    routed,
)

from sslcs.eval.data import tickets
from sslcs.trace_repair import load_traces

GROUPS = ("as the skills", 20, 55, 80, 110)
WRITTEN = {n: LIBRARIES[n][0] for n in ("messages + guidelines", "guidelines only")}
MEASURES = ("complete", "exact")


def main() -> None:
    bench = Bench()
    vectors = Vectors(bench)
    items = bench.splits["test"]
    curves: dict = {}
    for seed in range(6):
        traces = load_traces(bench.corpus, 1000, seed)
        libraries = {n: Library(bench, t.format(seed), traces) for n, t in WRITTEN.items()}
        full = the_log(bench, "1000", seed)
        logs = {("half", 0): the_log(bench, "half", seed)}
        for draw in range(DRAWS):
            order = list(full)
            random.Random(1000 * seed + draw).shuffle(order)
            logs |= {(n, draw): order[:n] for n in SIZES if n}
        logs = {k: v for k, v in logs.items() if k[0] != SIZES[-1]}
        logs[SIZES[-1], 0] = full  # one order, as in source_worth.py
        for (size, _), log in logs.items():
            for name, library in libraries.items():
                routes = library.routes["test"]
                row = hits(routes, library.attached(log), items)
                row[library.own["test"] > row] = 1
                curves.setdefault((name, size), {}).setdefault(seed, []).append(mean(row))
            for g in GROUPS:
                k = libraries["messages + guidelines"].size if isinstance(g, str) else g
                router, paths = mined(bench, vectors, log, k, seed)
                routes = routed(router, tickets(items))
                curves.setdefault((g, size), {}).setdefault(seed, []).append(
                    (*mean(hits(routes, paths, items)), offered(routes, paths))
                )
        for name, library in libraries.items():
            curves.setdefault((name, 0), {})[seed] = [mean(library.own["test"])]
        print(f"seed {seed} done", flush=True)

    def score(name, size, seed, j) -> float:
        return statistics.mean(row[j] for row in curves[name, size][seed])

    out: dict = {"worth": {}, "leads": {}, "paths": {}, "scores": {}}
    sizes = [n for n in SIZES if n]
    for g in GROUPS:
        for size in (200, "half", 1000):
            where = f"{g} groups, {size}"
            out["paths"][where] = statistics.mean(score(g, size, s, 2) for s in range(6))
            out["scores"][where] = [
                statistics.mean(score(g, size, s, j) for s in range(6)) for j in (0, 1)
            ]
        for name in WRITTEN:
            for j, m in enumerate(MEASURES):
                worth = [
                    crossing(sizes, [score(g, n, s, j) for n in sizes], score(name, 0, s, j))
                    for s in range(6)
                ]
                out["worth"][f"{g} groups: {name}, {m}"] = (
                    interval(worth) if None not in worth else {"per_seed": worth}
                )
                for size in (200, "half", 1000):
                    out["leads"][f"{g} groups, {size}: {name} - mined, {m}"] = interval(
                        [score(name, size, s, j) - score(g, size, s, j) for s in range(6)]
                    )
    for part in ("worth", "leads"):
        for name, d in out[part].items():
            if part == "worth" and "mean" in d:
                print(f"  {name:60s} {d['mean']:.0f}", [round(x) for x in d["t_interval"]])
            else:
                print(show(name, d) if "mean" in d else f"{name}: {d}")
    (OUT / "mining_groups.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

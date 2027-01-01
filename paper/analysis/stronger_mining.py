"""Do the worth and the leads hold against stronger ways to use the log alone?

    uv run --with pm4py python paper/analysis/stronger_mining.py

Two baselines over the logs of ``source_worth.py`` (every size and share of types, seeds 0-5, dev
and test):

*Tuned mining*: the number of k-means groups (``GROUPS``) is chosen on dev for each log size, by
complete + exact over the seeds. *Free*: any number. *As many paths*: only numbers that offer, on
dev, no more paths per request than the skills they are compared with (alone for the worth, with
the log attached for the leads), since fewer groups offer more paths and both scores rise with them.

*Process discovery*: one model per mined group (as many groups as the messages + guidelines library
has skills), as in ``process_discovery.py``. These models allow unboundedly many paths, so they are
reported with their precision.

Writes paper/analysis/out/stronger_mining.json.
"""

# ruff: noqa: PLC0415
# Imported in the functions, after the thread limits below are set.

import json
import os
import random
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

SEEDS = range(6)
GROUPS = (5, 10, 15, 20, 30, "skills", 55)
FREE, MATCHED = "tuned mining, free", "tuned mining, as many paths"


def run_seed(seed: int) -> dict:
    """(split, method, cell) -> mean over draws of complete, exact, paths, precision."""
    from attached_reader import the_log
    from automata import Dfg, Trie, evaluate
    from process_discovery import Tree
    from shared import Bench
    from sklearn.cluster import KMeans
    from source_worth import (
        DRAWS,
        LIBRARIES,
        SHARES,
        SIZES,
        Library,
        Vectors,
        hits,
        offered,
        registry,
        routed,
        tickets,
    )
    from source_worth import mean as pair_mean

    from sslcs.application.routing import Router, RoutingUnit
    from sslcs.routing_setups import V2_EMBED
    from sslcs.trace_repair import load_traces

    bench = Bench()
    vectors = Vectors(bench)
    traces = [t for t in load_traces(bench.corpus, 1000, seed) if t.actions]
    libraries = {
        n: Library(bench, LIBRARIES[n][0].format(seed), traces)
        for n in ("messages + guidelines", "guidelines only")
    }
    full = the_log(bench, "1000", seed)
    order, _ = registry.logging_order("abcd", bench.settings, seed)
    logs: dict = defaultdict(list)
    for draw in range(DRAWS):
        shuffled = list(full)
        random.Random(1000 * seed + draw).shuffle(shuffled)
        for n in SIZES[:-1]:
            logs[n].append(shuffled[:n])
    logs[SIZES[-1]] = [full]
    for share in SHARES:
        kept = set(order[: round(share * len(order))])
        logs[f"{share:.0%}"] = [[i for i in full if i.intent in kept]]

    models = {
        "DFG, all arcs": lambda log: Dfg(log, 0.0),
        "DFG, arcs in 5%": lambda log: Dfg(log, 0.05),
        "Inductive Miner, no filter": lambda log: Tree(log, 0.0),
        "Inductive Miner, noise 0.2": lambda log: Tree(log, 0.2),
    }
    rows: dict = defaultdict(list)
    for split in bench.splits:
        for name, library in libraries.items():
            size = offered(library.routes[split], library.walks)
            rows[split, name, 0].append((*pair_mean(library.own[split]), size, 0.0))
    for cell, draws in logs.items():
        for log in draws:
            for split, items in bench.splits.items():
                for name, library in libraries.items():
                    routes = library.routes[split]
                    row = hits(routes, library.attached(log), items)
                    row[library.own[split] > row] = 1
                    paths = library.paths(log)
                    precision = evaluate({u: Trie(v) for u, v in paths.items()}, routes, items)
                    rows[split, name, cell].append(
                        (*pair_mean(row), offered(routes, paths), precision["precision"])
                    )
            for g in GROUPS:
                k = libraries["messages + guidelines"].size if g == "skills" else g
                labels = KMeans(
                    n_clusters=min(k, len(log)), n_init=10, random_state=seed
                ).fit_predict(vectors.log(log))
                groups = defaultdict(list)
                for item, label in zip(log, labels, strict=True):
                    groups[f"k{label}"].append(item)
                router = Router(
                    [
                        RoutingUnit(unit_id=u, texts=tuple(i.ticket.text for i in v))
                        for u, v in groups.items()
                    ],
                    bench.embedder,
                    V2_EMBED.router,
                )
                paths = {u: {i.actions for i in v} for u, v in groups.items()}
                built = {f"{g} groups": {u: Trie(v) for u, v in paths.items()}}
                if g == "skills":
                    for name, build in models.items():
                        built[name] = {u: build([i.actions for i in v]) for u, v in groups.items()}
                for split, items in bench.splits.items():
                    routes = routed(router, tickets(items))
                    for name, units in built.items():
                        found = evaluate(units, routes, items)
                        size = offered(routes, paths) if name.endswith("groups") else float("nan")
                        rows[split, name, cell].append(
                            (found["complete"], found["exact"], size, found["precision"])
                        )
        print(f"seed {seed}: {cell}", flush=True)
    return {k: tuple(statistics.mean(r[j] for r in v) for j in range(4)) for k, v in rows.items()}


def main() -> None:
    from shared import MEASURES, OUT, interval
    from source_worth import SIZES, crossing

    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        table = list(pool.map(run_seed, SEEDS))  # seed -> (split, method, cell) -> row
    cells = [*SIZES, "25%", "50%", "75%"]
    written = ("guidelines only", "messages + guidelines")
    discovered = sorted({m for _, m, _ in table[0]} - {*written} - {f"{g} groups" for g in GROUPS})

    def average(split, method, cell, j) -> float:
        return statistics.mean(t[split, method, cell][j] for t in table)

    def choose(cell, budget: float) -> str:
        """The groups with the highest complete + exact on dev that offer at most ``budget`` paths
        (the most groups if none does)."""
        fit = [f"{g} groups" for g in GROUPS if average("dev", f"{g} groups", cell, 2) <= budget]
        return max(
            fit or ["55 groups"], key=lambda m: sum(average("dev", m, cell, j) for j in (0, 1))
        )

    out: dict = {"chosen": {}}
    for split in ("dev", "test"):
        part: dict = {"worth": {}, "leads": {}, "scores": {}}
        for cell in cells:
            for m in sorted({m for _, m, c in table[0] if c == cell}):
                part["scores"][f"{cell}: {m}"] = [average(split, m, cell, j) for j in range(4)]
        for name in written:
            # the worth: against the skills alone; the leads: against skills + log
            alone = {
                FREE: {c: choose(c, float("inf")) for c in SIZES},
                MATCHED: {c: choose(c, average("dev", name, 0, 2)) for c in SIZES},
            }
            attached = {
                FREE: {c: choose(c, float("inf")) for c in cells},
                MATCHED: {c: choose(c, average("dev", name, c, 2)) for c in cells},
            }
            out["chosen"][name] = {
                "worth": {k: {str(c): m for c, m in v.items()} for k, v in alone.items()},
                "leads": {k: {str(c): m for c, m in v.items()} for k, v in attached.items()},
            }
            for m in discovered:
                alone[m] = attached[m] = dict.fromkeys(cells, m)
            for g in GROUPS:
                alone[f"{g} groups"] = attached[f"{g} groups"] = dict.fromkeys(cells, f"{g} groups")
            for j, measure in enumerate(MEASURES):
                for other, by_cell in alone.items():
                    worth = [
                        crossing(
                            SIZES,
                            [t[split, by_cell[n], n][j] for n in SIZES],
                            t[split, name, 0][j],
                        )
                        for t in table
                    ]
                    part["worth"][f"{name}, against {other}, {measure}"] = (
                        interval(worth) if None not in worth else {"per_seed": worth}
                    )
                for other, by_cell in attached.items():
                    for c in cells:
                        part["leads"][f"{c}: {name} + log - {other}, {measure}"] = interval(
                            [t[split, name, c][j] - t[split, by_cell[c], c][j] for t in table]
                        )
        out[split] = part
    (OUT / "stronger_mining.json").write_text(json.dumps(out, indent=2))
    for split in ("dev", "test"):
        print(split)
        for name, d in out[split]["worth"].items():
            print(
                f"  {name:75s}",
                round(d["mean"]) if "mean" in d else d["per_seed"],
                [round(x) for x in d.get("t_interval", ())],
            )


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()

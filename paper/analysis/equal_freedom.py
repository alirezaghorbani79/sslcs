"""Skills + log against the strongest log-only method that leaves an agent as much freedom.

    uv run --with pm4py python paper/analysis/equal_freedom.py

Complete and exact credit any path a method allows, so they reward a method for allowing more: one
mined group for all requests offers every logged sequence to every request and beats any method that
commits to a procedure. Precision does not charge for this, because the conversations routed to one
large group take many of the steps it allows. ``process_discovery.py`` therefore also records
*allowed*, the mean number of next steps a method allows along the conversations it can replay.
Here it sets the budget.

*Methods*: mining, two directly-follows graphs and two Inductive Miners (those of
``stronger_mining.py``), each with ``GROUPS`` groups. *Equal freedom*: for each method, log and
library, the number of groups with the highest complete + exact on dev among those that allow, on
dev, no more next steps than the skills compared with (the most groups if none does).
*Strongest*: of the five tuned methods, the one with the highest complete + exact on dev.
*Any freedom*: the best number of groups on dev without the budget.

*Plan*, fixed before the new conversations were scored (test had been seen): everything is chosen on
dev. Primary on the 1,517 conversations of ``confirm.py``: skills + log - strongest at equal
freedom, for both libraries and both scores, with 100 and 200 conversations of all types and with
half of the types logged (12 comparisons, Holm's correction, two-sided t-test over six seeds).
Secondary, uncorrected: every method, the other logs, logged and unlogged types, the worth at equal
freedom (budget: the skills without a log), and the new conversations outside ABCD's official dev
and test parts.

Writes paper/analysis/out/equal_freedom.json.
"""

# ruff: noqa: PLC0415, PLR0915
# Imported in the functions, after the thread limits below are set.

import json
import os
import random
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

SEEDS = range(6)
GROUPS = (1, 2, 3, 5, 10, 15, 20, 30, "skills", 55, 80, 120)
METHODS = ("mined", "DFG", "DFG 5%", "IM", "IM 0.2")
WRITTEN = ("guidelines only", "messages + guidelines")
PRIMARY = ("100", "200", "50%")


def run_seed(seed: int) -> dict:
    """split|method|log|part -> mean over draws of complete, exact, allowed, precision, paths."""
    import numpy as np
    from attached_reader import the_log
    from automata import Dfg, Trie, evaluate
    from confirm import unused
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
        routed,
        tickets,
    )

    from sslcs.adapters.datasets import abcd, registry
    from sslcs.application.routing import Router, RoutingUnit
    from sslcs.routing_setups import V2_EMBED
    from sslcs.trace_repair import load_traces

    bench = Bench()
    bench.splits = {**bench.splits, "new": unused(bench, first=False)}
    official = abcd.official_parts(registry.data_dir("abcd", bench.settings))
    vectors = Vectors(bench)
    traces = [t for t in load_traces(bench.corpus, 1000, seed) if t.actions]
    libraries = {n: Library(bench, LIBRARIES[n][0].format(seed), traces) for n in WRITTEN}
    full = the_log(bench, "1000", seed)
    order, _ = registry.logging_order("abcd", bench.settings, seed)
    logs: dict = defaultdict(list)
    for draw in range(DRAWS):
        shuffled = list(full)
        random.Random(1000 * seed + draw).shuffle(shuffled)
        for n in SIZES[:-1]:
            logs[str(n)].append(shuffled[:n])
    logs[str(SIZES[-1])] = [full]
    kept = {f"{s:.0%}": set(order[: round(s * len(order))]) for s in SHARES}
    for share, types in kept.items():
        logs[share] = [[i for i in full if i.intent in types]]

    models = {
        "mined": lambda log: Trie(set(log)),
        "DFG": lambda log: Dfg(log, 0.0),
        "DFG 5%": lambda log: Dfg(log, 0.05),
        "IM": lambda log: Tree(log, 0.0),
        "IM 0.2": lambda log: Tree(log, 0.2),
    }
    rows: dict = defaultdict(list)

    def parts(split: str, cell: str) -> dict[str, list[int]]:
        items = bench.splits[split]
        found = {"all": list(range(len(items)))}
        if cell in kept:
            found["logged"] = [j for j, i in enumerate(items) if i.intent in kept[cell]]
            found["unlogged"] = [j for j, i in enumerate(items) if i.intent not in kept[cell]]
        if split == "new":
            found["outside official"] = [
                j for j, i in enumerate(items) if official[i.ticket.ticket_id] == "train"
            ]
        return found

    def add(split, name, cell, units, routes, paths, row=None) -> None:  # noqa: PLR0917
        items = bench.splits[split]
        for part, keep in parts(split, cell).items():
            there, chosen = [routes[j] for j in keep], [items[j] for j in keep]
            found = evaluate(units, there, chosen)
            pair = (found["complete"], found["exact"]) if row is None else row[keep].mean(axis=0)
            rows[f"{split}|{name}|{cell}|{part}"].append(
                (*map(float, pair), found["allowed"], found["precision"], offered(there, paths))
            )

    for cell, draws in {"0": [[]], **logs}.items():
        for log in draws:
            for name, library in libraries.items():
                paths = library.paths(log)
                units = {u: Trie(v) for u, v in paths.items()}
                for split, items in bench.splits.items():
                    routes = library.routes[split]
                    row = np.maximum(library.own[split], hits(routes, library.attached(log), items))
                    add(split, name, cell, units, routes, paths, row)
            for g in GROUPS if log else ():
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
                routes = {s: routed(router, tickets(v)) for s, v in bench.splits.items()}
                for name, build in models.items():
                    units = {u: build([i.actions for i in v]) for u, v in groups.items()}
                    for split in bench.splits:
                        add(split, f"{name}, {g}", cell, units, routes[split], paths)
        print(f"seed {seed}: {cell}", flush=True)
    return {k: [statistics.mean(r[j] for r in v) for j in range(5)] for k, v in rows.items()}


def main() -> None:
    from repair_effects import holm
    from shared import MEASURES, OUT, interval, show
    from source_worth import SIZES, crossing

    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        table = list(pool.map(run_seed, SEEDS))
    cells = [*map(str, SIZES), "25%", "50%", "75%"]

    def average(key: str, j: int) -> float:
        return statistics.mean(t[key][j] for t in table)

    def quality(name: str, cell: str) -> float:
        return average(f"dev|{name}|{cell}|all", 0) + average(f"dev|{name}|{cell}|all", 1)

    def tuned(method: str, cell: str, budget: float) -> str:
        names = [f"{method}, {g}" for g in GROUPS]
        fit = [n for n in names if average(f"dev|{n}|{cell}|all", 2) <= budget]
        return max(fit or names[-1:], key=lambda n: quality(n, cell))

    chosen: dict = {"lead": {}, "worth": {}, "any freedom": {}}
    for cell in cells:
        for method in METHODS:
            chosen["any freedom"][f"{cell}: {method}"] = tuned(method, cell, float("inf"))
        for name in WRITTEN:
            for use, log in (("lead", cell), ("worth", "0")):
                budget = average(f"dev|{name}|{log}|all", 2)
                found = {m: tuned(m, cell, budget) for m in METHODS}
                found["strongest"] = max(found.values(), key=lambda n: quality(n, cell))
                for m, n in found.items():
                    chosen[use][f"{cell}: {name}: {m}"] = n

    out: dict = {"chosen": chosen, "scores": {}, "leads": {}, "worth": {}}
    for key in table[0]:
        out["scores"][key] = [average(key, j) for j in range(5)]
    for split in ("dev", "test", "new"):
        for name in WRITTEN:
            for cell in cells:
                opponents = {
                    m: chosen["lead"][f"{cell}: {name}: {m}"] for m in (*METHODS, "strongest")
                } | {f"{m}, any freedom": chosen["any freedom"][f"{cell}: {m}"] for m in METHODS}
                for part in ("all", "logged", "unlogged", "outside official"):
                    if f"{split}|{name}|{cell}|{part}" not in table[0]:
                        continue
                    for m, other in opponents.items():
                        for j, measure in enumerate(MEASURES):
                            out["leads"][f"{split}|{cell}|{part}|{name} + log - {m}|{measure}"] = (
                                interval(
                                    [
                                        t[f"{split}|{name}|{cell}|{part}"][j]
                                        - t[f"{split}|{other}|{cell}|{part}"][j]
                                        for t in table
                                    ]
                                )
                            )
            for m in (*METHODS, "strongest", *(f"{m}, any freedom" for m in METHODS)):
                by_size = {
                    n: chosen["any freedom"][f"{n}: {m.split(',')[0]}"]
                    if m.endswith("any freedom")
                    else chosen["worth"][f"{n}: {name}: {m}"]
                    for n in SIZES
                }
                for j, measure in enumerate(MEASURES):
                    sizes = [
                        crossing(
                            SIZES,
                            [t[f"{split}|{by_size[n]}|{n}|all"][j] for n in SIZES],
                            t[f"{split}|{name}|0|all"][j],
                        )
                        for t in table
                    ]
                    out["worth"][f"{split}|{name}, against {m}|{measure}"] = (
                        interval(sizes) if None not in sizes else {"per_seed": sizes}
                    )
        for part in ("all", "outside official"):
            primary = {
                k: d["p"]
                for k, d in out["leads"].items()
                if k.startswith(f"{split}|")
                and k.split("|")[1] in PRIMARY
                and k.split("|")[2] == part
                and "- strongest|" in k
            }
            for k, p in holm(primary).items():
                out["leads"][k]["p_holm"] = p
    (OUT / "equal_freedom.json").write_text(json.dumps(out, indent=2))
    for k, d in out["leads"].items():
        if "- strongest|" in k:
            print(show(k, d), f"holm={d['p_holm']:.4f}" if "p_holm" in d else "")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()

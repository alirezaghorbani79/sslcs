"""How many logged conversations the written sources are worth, and when they still add to a log.

    .venv/bin/python paper/analysis/source_worth.py

Every method gets the same ``n`` conversations of the repair's log (their opening message and action
sequence; ``DRAWS`` nested random orders per seed). *Skills + log*: an unrepaired library, each
logged sequence attached as a path to the skill the conversation is routed to; no model call.
*Documented + log*: the same with ABCD's documented sequence of each request type. *Mined*: k-means
groups of the logged messages with their sequences (as in ``coverage.py``). *Retrieved*: the
distinct sequences of the most similar logged messages, as many per request as the method it is
compared with offers.

Four parts: log size; share of request types logged; the *worth* of a written source, the log size
at which a method without written sources reaches it (linear interpolation); and the lead of skills
+ log over mining estimated by cross-validation inside the log alone. Libraries written from the
full guidelines, and from guidelines with half of the procedures missing or wrong. Seeds 0-5
(Haiku and the damaged guidelines 0-2), dev and test. Holm correction over the leads
of the Sonnet libraries and the documented sequences over mining, per split.

Writes paper/analysis/out/source_worth.json.
"""

import json
import random
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path

import numpy as np
from automata import Trie, evaluate
from documented_log_baseline import Documented, guideline_texts, routed, unit
from repair_effects import holm
from shared import OUT, Bench, Run, interval, score, show
from sklearn.cluster import KMeans

from sslcs.adapters.datasets import registry
from sslcs.application.induction.trace_repair import Trace, graphs_of
from sslcs.application.routing import Router, RoutingUnit
from sslcs.eval.data import tickets
from sslcs.routing_setups import V2_EMBED
from sslcs.trace_repair import load_traces

SIZES = (25, 50, 75, 100, 150, 200, 300, 400, 500, 700, 1000)
SHARES = (0.25, 0.5, 0.75)
CROSS_VALIDATED = (100, 200, 400, 700, 1000)
DRAWS, FOLDS, MAX_RETRIEVED = 3, 10, 40
MEASURES = ("complete", "exact")
LIBRARIES = {
    "messages + guidelines": ("abcd-guided-n200-s{}", 6),
    "guidelines only": ("abcd-guidelines-n200-s{}", 6),
    "Haiku, messages + guidelines": ("abcd-haiku-guided-n200-s{}", 3),
    "Haiku, guidelines only": ("abcd-haiku-guidelines-n200-s{}", 3),
    "half missing, messages + guidelines": ("abcd-guided-h50-n200-s{}", 3),
    "half missing, guidelines only": ("abcd-guidelines-h50-n200-s{}", 3),
    "half wrong, messages + guidelines": ("abcd-guided-c50-n200-s{}", 3),
}
type Path_ = tuple[str, ...]
type Paths = Mapping[str, set[Path_]]
type Pair = tuple[float, float]


@cache
def contains(path: Path_, actions: Path_) -> bool:
    rest = iter(path)
    return all(a in rest for a in actions)


def mean(rows: Sequence[Pair]) -> Pair:
    return tuple(statistics.mean(r[j] for r in rows) for j in (0, 1))


def hits(routes: Sequence[str], paths: Paths, items) -> np.ndarray:
    """Per conversation: some path of its unit contains / equals the agent's actions."""
    return np.array(
        [
            (any(contains(p, i.actions) for p in paths.get(u, ())), i.actions in paths.get(u, ()))
            for u, i in zip(routes, items, strict=True)
        ],
        dtype=float,
    )


def offered(routes: Sequence[str], paths: Paths) -> float:
    return statistics.mean(len(paths.get(u, ())) for u in routes)


class Vectors:
    """Unit embeddings of logged messages and of requests, each computed once."""

    def __init__(self, bench: Bench) -> None:
        self.embedder = bench.embedder
        self.logged: dict[str, np.ndarray] = {}
        self.requests = {
            s: unit(bench.embedder.embed_queries([i.ticket.text for i in items]))
            for s, items in bench.splits.items()
        }

    def log(self, items) -> np.ndarray:
        new = [i for i in items if i.ticket.ticket_id not in self.logged]
        if new:
            found = unit(self.embedder.embed_documents([i.ticket.text for i in new]))
            self.logged |= {i.ticket.ticket_id: v for i, v in zip(new, found, strict=True)}
        return np.array([self.logged[i.ticket.ticket_id] for i in items])


def mined(bench: Bench, vectors: Vectors, items, k: int, seed: int) -> tuple[Router, Paths]:
    labels = KMeans(n_clusters=min(k, len(items)), n_init=10, random_state=seed).fit_predict(
        vectors.log(items)
    )
    groups = defaultdict(list)
    for item, label in zip(items, labels, strict=True):
        groups[f"k{label}"].append(item)
    units = [
        RoutingUnit(unit_id=g, texts=tuple(i.ticket.text for i in v)) for g, v in groups.items()
    ]
    return Router(units, bench.embedder, V2_EMBED.router), {
        g: {i.actions for i in v} for g, v in groups.items()
    }


def retrieved(queries: np.ndarray, vectors: Vectors, log, items) -> np.ndarray:
    """Per request and number of paths p = 1..MAX: complete / exact with the p nearest sequences."""
    order = np.argsort(-(queries @ vectors.log(log).T), axis=1, kind="stable")
    found = np.zeros((len(items), MAX_RETRIEVED, 2))
    for row, (item, near) in enumerate(zip(items, order, strict=True)):
        seen: list[Path_] = []
        for j in near:
            path = log[j].actions
            if path in seen:
                continue
            seen.append(path)
            if contains(path, item.actions):
                found[row, len(seen) - 1 :, 0] = 1
            if path == item.actions:
                found[row, len(seen) - 1 :, 1] = 1
            if len(seen) == MAX_RETRIEVED:
                break
    return found


class Library:
    """An unrepaired library: its own scores and paths, and the logged paths attached to it."""

    def __init__(self, bench: Bench, name: str, log: Sequence[Trace]) -> None:
        run = Run(bench, name)
        graphs = graphs_of(list(run.skills.values()))
        self.size = len(run.skills)
        self.walks = {k: set(g.walks(limit=1000)) for k, g in graphs.items()}
        ids = [t.ticket.ticket_id for t in log]
        self.route_of = dict(zip(ids, run.routes(run.skills, [t.ticket for t in log]), strict=True))
        logged = [bench.by_id[i] for i in ids]
        self.own_log = {
            i.ticket.ticket_id: np.array(score([self.route_of[i.ticket.ticket_id]], graphs, [i]))
            for i in logged
        }
        self.routes, self.own = {}, {}
        for split, items in bench.splits.items():
            self.routes[split] = run.routes(run.skills, tickets(items))
            self.own[split] = np.array(
                [score([r], graphs, [i]) for r, i in zip(self.routes[split], items, strict=True)]
            )

    def attached(self, log) -> Paths:
        found = defaultdict(set)
        for item in log:
            found[self.route_of[item.ticket.ticket_id]].add(item.actions)
        return found

    def paths(self, log) -> Paths:
        extra = self.attached(log)
        return {k: v | extra.get(k, set()) for k, v in self.walks.items()}


def cell(bench, vectors, libraries, documented, log, seed: int) -> dict:  # noqa: PLR0917
    """Scores (all requests), paths offered per request, and precision of every method."""
    found: dict = {}
    k = libraries["messages + guidelines"].size
    groups = mined(bench, vectors, log, k, seed) if log else None
    baseline = documented(log)
    documented_paths = baseline.paths(1, 0)
    for split, items in bench.splits.items():
        rows: dict[str, np.ndarray] = {}
        size: dict[str, float] = {}
        precision: dict[str, float] = {}

        def add(  # noqa: PLR0917
            name, row, routes, paths, rows=rows, size=size, precision=precision, items=items
        ):
            rows[name], size[name] = row, offered(routes, paths)
            tries = {u: Trie(v) for u, v in paths.items()}
            precision[name] = evaluate(tries, routes, items)["precision"]

        for name, library in libraries.items():
            routes = library.routes[split]
            row = np.maximum(library.own[split], hits(routes, library.attached(log), items))
            add(name, row, routes, library.paths(log))
        routes = routed(baseline.router, tickets(items))
        add("documented", hits(routes, documented_paths, items), routes, documented_paths)
        if groups:
            router, paths = groups
            routes = routed(router, tickets(items))
            add("mined", hits(routes, paths, items), routes, paths)
            near = retrieved(vectors.requests[split], vectors, log, items)
            for name in (*libraries, "documented"):
                p = min(MAX_RETRIEVED, max(1, round(size[name])))
                rows[f"retrieved, as many paths as {name}"] = near[:, p - 1]
            rows["retrieved, by number of paths"] = near
        found[split] = {"rows": rows, "size": size, "precision": precision}
    return found


def cross_validated(bench, vectors, library, log, seed: int) -> Pair:
    """The lead of skills + log over mining, estimated inside the log."""
    ours, theirs = [], []
    for f in range(FOLDS):
        held = log[f::FOLDS]
        rest = [i for j, i in enumerate(log) if j % FOLDS != f]
        routes = [library.route_of[i.ticket.ticket_id] for i in held]
        own = np.array([library.own_log[i.ticket.ticket_id] for i in held])
        ours.extend(np.maximum(own, hits(routes, library.attached(rest), held)))
        router, paths = mined(bench, vectors, rest, library.size, seed)
        theirs.extend(hits(routed(router, tickets(held)), paths, held))
    return tuple(np.mean(ours, axis=0) - np.mean(theirs, axis=0))


def crossing(sizes: Sequence[int], values: Sequence[float], level: float) -> float | None:
    """The log size at which the curve first reaches ``level`` (linear interpolation from 0, 0), or
    None if the whole log does not."""
    x0, y0 = 0.0, 0.0
    for x, y in zip(sizes, values, strict=True):
        if y >= level:
            return x0 + (x - x0) * (level - y0) / (y - y0)
        x0, y0 = x, y
    return None


def main() -> None:  # noqa: PLR0915
    bench = Bench()
    vectors = Vectors(bench)
    kb = {k: tuple(v) for k, v in json.loads(Path("data/abcd/kb.json").read_text()).items()}
    guide = guideline_texts()["guideline"]
    scores = {s: defaultdict(dict) for s in bench.splits}  # name -> cell -> seed -> pair
    shape = {s: defaultdict(dict) for s in bench.splits}
    parts = {s: defaultdict(dict) for s in bench.splits}  # logged / unlogged types
    worth = {s: defaultdict(dict) for s in bench.splits}
    estimates: dict[int, dict[int, list[Pair]]] = defaultdict(dict)
    for seed in range(6):
        traces = [t for t in load_traces(bench.corpus, 1000, seed) if t.actions]
        full = [bench.by_id[t.ticket.ticket_id] for t in traces]
        libraries = {
            name: Library(bench, run.format(seed), traces)
            for name, (run, seeds) in LIBRARIES.items()
            if seed < seeds
        }
        by_id = {t.ticket.ticket_id: t for t in traces}

        def documented(log, by_id=by_id):
            chosen = [by_id[i.ticket.ticket_id] for i in log]
            return Documented(bench, kb, chosen, fix="none", guide=guide)

        order, _ = registry.logging_order("abcd", bench.settings, seed)
        cells: dict[tuple, list[list]] = {("size", 0): [[]]}
        for draw in range(DRAWS):
            shuffled = [*full]
            random.Random(1000 * seed + draw).shuffle(shuffled)
            for n in SIZES:
                cells.setdefault(("size", n), []).append(shuffled[:n])
        cells[("size", SIZES[-1])] = [full]  # the whole log: every order holds the same set
        for share in SHARES:
            logged = set(order[: round(share * len(order))])
            cells[("types", share)] = [[i for i in full if i.intent in logged]]
        curves = {s: defaultdict(list) for s in bench.splits}
        for key, logs in cells.items():
            found = [cell(bench, vectors, libraries, documented, log, seed) for log in logs]
            for split, items in bench.splits.items():
                for name in found[0][split]["rows"]:
                    row = np.mean([f[split]["rows"][name] for f in found], axis=0)
                    if name == "retrieved, by number of paths":
                        if key[0] == "size":
                            curves[split][key[1]] = row.mean(axis=0)
                        continue
                    scores[split][name].setdefault(key, {})[seed] = tuple(row.mean(axis=0))
                    if key[0] == "types":
                        logged = set(order[: round(key[1] * len(order))])
                        inside = np.array([i.intent in logged for i in items])
                        for label, part in (("logged", inside), ("unlogged", ~inside)):
                            parts[split][f"{name}, {label} types"].setdefault(key, {})[seed] = (
                                tuple(row[part].mean(axis=0))
                            )
                for name in found[0][split]["size"]:
                    shape[split][name].setdefault(key, {})[seed] = (
                        statistics.mean(f[split]["size"][name] for f in found),
                        statistics.mean(f[split]["precision"][name] for f in found),
                    )
        for split in bench.splits:
            for name in (*libraries, "documented"):
                own = scores[split][name][("size", 0)][seed]
                p = max(1, round(shape[split][name][("size", 0)][seed][0]))
                against = {
                    "mined": [scores[split]["mined"][("size", n)][seed] for n in SIZES],
                    "retrieved, as many paths": [curves[split][n][p - 1] for n in SIZES],
                }
                for other, values in against.items():
                    worth[split][f"{name}, against {other}"][seed] = tuple(
                        crossing(SIZES, [v[j] for v in values], own[j]) for j in (0, 1)
                    )
        library = libraries["messages + guidelines"]
        for n in CROSS_VALIDATED:
            estimates[n][seed] = [
                cross_validated(bench, vectors, library, log, seed) for log in cells[("size", n)]
            ]
        print("seed", seed, flush=True)

    def label(key: tuple) -> str:
        return f"{key[1]} conversations" if key[0] == "size" else f"{key[1]:.0%} of types"

    result: dict = {}
    for split in bench.splits:
        out: dict = {"scores": {}, "paths and precision": {}, "leads": {}, "worth": {}}
        for source, target in (
            (scores, "scores"),
            (parts, "scores"),
            (shape, "paths and precision"),
        ):
            for name, by_key in source[split].items():
                for key, by_seed in by_key.items():
                    out[target][f"{label(key)}: {name}"] = mean([*by_seed.values()])
        # the same mean over the first three seeds, for comparison with runs that have three
        for name in ("messages + guidelines", "guidelines only", "mined", "documented"):
            by_seed = scores[split][name][("size", 1000)]
            out["scores"][f"1000 conversations: {name}, seeds 0-2"] = mean(
                [by_seed[s] for s in range(3)]
            )

        def leads(ours: str, other: str, table, keys, out=out) -> None:
            for key in keys:
                a, b = table[ours].get(key), table[other].get(key)
                if a and b:
                    for j, m in enumerate(MEASURES):
                        out["leads"][f"{label(key)}: {ours} - {other}, {m}"] = interval(
                            [a[s][j] - b[s][j] for s in sorted(a.keys() & b.keys())]
                        )

        keys = [k for k in scores[split]["mined"]]
        for name in (*LIBRARIES, "documented"):
            for other in ("mined", f"retrieved, as many paths as {name}", "documented"):
                if name != other:
                    leads(name, other, scores[split], keys)
        leads("messages + guidelines", "guidelines only", scores[split], keys)
        ours = "messages + guidelines"
        for part in ("logged", "unlogged"):
            for other in ("mined", f"retrieved, as many paths as {ours}", "documented"):
                leads(
                    f"{ours}, {part} types",
                    f"{other}, {part} types",
                    parts[split],
                    keys,
                )
        for name, by_seed in worth[split].items():
            for j, m in enumerate(MEASURES):
                sizes = [v[j] for v in by_seed.values()]
                reached = [x for x in sizes if x is not None]
                out["worth"][f"{name}, {m}"] = (
                    interval(reached) if reached == sizes else {"n": len(reached)}
                ) | {"per_seed": sizes}
        family = {
            k: d["p"]
            for k, d in out["leads"].items()
            if " - mined, " in k and "Haiku" not in k and ": half " not in k
        }
        for k, p in holm(family).items():
            out["leads"][k]["p_holm"] = p
        out["estimated inside the log"] = {}
        for n, by_seed in estimates.items():
            actual = {
                s: tuple(
                    a - b
                    for a, b in zip(
                        scores[split]["messages + guidelines"][("size", n)][s],
                        scores[split]["mined"][("size", n)][s],
                        strict=True,
                    )
                )
                for s in by_seed
            }
            for j, m in enumerate(MEASURES):
                single = [abs(e[j] - actual[s][j]) for s, v in by_seed.items() for e in v]
                out["estimated inside the log"][f"{n} conversations, {m}"] = {
                    "estimate": statistics.mean(e[j] for v in by_seed.values() for e in v),
                    "actual": statistics.mean(a[j] for a in actual.values()),
                    "mean absolute error of one log": statistics.mean(single),
                    "largest error of one log": max(single),
                }
        result[split] = out
    (OUT / "source_worth.json").write_text(json.dumps(result, indent=2))
    for split, out in result.items():
        print(f"\n===== {split}")
        for name, (a, b) in out["scores"].items():
            print(f"  {name:90s} {100 * a:5.1f} / {100 * b:5.1f}")
        for name, (a, b) in out["paths and precision"].items():
            print(f"  {name:90s} {a:5.1f} paths, precision {b:.2f}")
        for name, d in out["leads"].items():
            print(show(name, d) + (f" holm={d['p_holm']:.4f}" if "p_holm" in d else ""))
        for name, d in out["worth"].items():
            if "mean" not in d:
                print(f"  worth of {name}: reached in {d['n']} seeds: {d['per_seed']}")
                continue
            low, high = d["t_interval"]
            print(f"  worth of {name:80s} {d['mean']:5.0f} ({low:.0f}, {high:.0f})")
        for name, d in out["estimated inside the log"].items():
            print(f"  {name:40s} " + ", ".join(f"{k} {100 * v:+.1f}" for k, v in d.items()))


if __name__ == "__main__":
    main()

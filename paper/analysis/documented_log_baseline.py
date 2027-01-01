"""The documented sequences together with the log, without a language model and without labels.

    .venv/bin/python paper/analysis/documented_log_baseline.py

One unit per request type with its documented button sequence (``kb.json``), routed by its *text*:
the type's name (``title``), the name and the guidelines' instructions for it (``instructions``), or
the name and all the guidelines say about it (``guideline``). The log is the repair's 1,000
conversations. Steps: a *routing fix*, a conversation that a documented sequence reproduces becomes
an example message of that type (``moved``: as in our repair, only if its own type's sequence does
not reproduce it; ``all``: every such conversation; ``none``), then the *frequent logged paths*, the
action sequences of at least ``MIN_TRACES`` conversations and 5 % of those routed to the type, at
most 8 (the settings of our mined-paths pass). In every case below the text and the routing fix are
the pair with the highest complete + exact on dev.

Compared with the repaired libraries, dev and test: the full log (seeds 0-5; thresholds varied);
half of the request types logged, alone and behind the selector with the mined groups of
``coverage.py`` (seeds 0-2; the threshold also chosen on dev, by exact as for our libraries); half
of the guidelines missing, on the requests of the removed procedures (seeds 0-2; the types' names
known or not).

Writes paper/analysis/out/documented_log_baseline.json.
"""

import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from automata import Trie, evaluate
from headline import on_removed
from shared import LIBRARIES, MEASURES, OUT, RUNS, Bench, Union, interval, saved, score, show
from sklearn.cluster import KMeans

from sslcs.adapters.datasets import abcd, registry
from sslcs.application.induction.trace_repair import Kind, Trace, classify, graphs_of
from sslcs.application.routing import Router, RoutingUnit
from sslcs.eval.data import tickets
from sslcs.eval.procedure_match import FixedProcedure
from sslcs.induce import RunConfig, choose_tickets
from sslcs.reroute import load_library
from sslcs.routing_setups import V2_EMBED
from sslcs.trace_repair import load_traces

MIN_TRACES, MIN_SHARE, MAX_PATHS = 3, 0.05, 8
TAUS = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55)
TEXTS = ("title", "instructions", "guideline")
FIXES = ("none", "moved", "all")
type Paths = dict[str, set[tuple[str, ...]]]
type Texts = dict[str, list[str]]


def guideline_texts() -> dict[str, Texts]:
    """What the guidelines say about each request type besides its name, per choice of ``TEXTS``."""
    guide = json.loads(Path("data/abcd/guidelines.json").read_text())
    ontology = json.loads(Path("data/abcd/ontology.json").read_text())
    found: dict[str, Texts] = {name: {} for name in TEXTS}
    for (flow, subflow), intent in abcd.guideline_intents(guide, ontology).items():
        entry = guide[flow]["subflows"][subflow]
        instructions = list(entry.get("instructions", []))
        steps = [
            line for a in entry.get("actions", []) for line in (a["text"], *a.get("subtext", []))
        ]
        found["instructions"][intent] = [x for x in instructions if x.strip()]
        found["guideline"][intent] = [x for x in (*instructions, *steps) if x.strip()]
    return found


def variant(text: str, fix: str) -> str:
    return f"text {text}, routing fix {fix}"


VARIANTS = [(text, fix) for text in TEXTS for fix in FIXES]


def best(rows: Mapping[str, Sequence[Sequence[float]]], names: Sequence[str]) -> str:
    """The variant with the highest complete + exact (on dev)."""
    return max(names, key=lambda k: sum(mean(rows[k])))


def routed(router: Router, items) -> list[str]:
    return [r.top.unit_id if r.top else "" for r in router.route(items)]


class Documented:
    """The baseline built from ``kb`` (request type -> sequence) and a log of traces."""

    def __init__(
        self,
        bench: Bench,
        kb: Mapping[str, tuple[str, ...]],
        log: Sequence[Trace],
        *,
        fix: str = "all",
        guide: Mapping[str, Sequence[str]] | None = None,
        names: Sequence[str] = (),
    ) -> None:
        """``guide``: more routing texts of the documented types. ``names``: types whose name is
        known although nothing else is documented."""
        self.kb, self.log = kb, [t for t in log if t.actions]
        texts = {k: [k.replace("_", " ")] for k in (*kb, *names)}
        for k in kb:
            texts[k] += (guide or {}).get(k, [])
        self.moved = 0

        def router() -> Router:
            units = [
                RoutingUnit(unit_id=k, texts=tuple(dict.fromkeys(v))) for k, v in texts.items()
            ]
            return Router(units, bench.embedder, V2_EMBED.router)

        if fix != "none":
            graphs = {k: FixedProcedure(v) for k, v in kb.items()}
            routes = router().route([t.ticket for t in self.log])
            for trace, v in zip(self.log, classify(self.log, routes, graphs), strict=True):
                if v.kind is Kind.ROUTING or (fix == "all" and v.kind is Kind.CONFORMS):
                    texts[v.target].append(trace.ticket.text)
                    self.moved += 1
        self.router = router()
        self.seen: dict[str, Counter] = defaultdict(Counter)
        for trace, unit in zip(
            self.log, routed(self.router, [t.ticket for t in self.log]), strict=True
        ):
            self.seen[unit][trace.actions] += 1

    def paths(self, min_traces: int = MIN_TRACES, min_share: float = MIN_SHARE) -> Paths:
        """Documented sequences and the frequent logged paths."""
        found: Paths = defaultdict(set)
        for unit, seen in self.seen.items():
            total = sum(seen.values())
            found[unit] |= {
                a
                for a, n in seen.most_common(MAX_PATHS)
                if n >= min_traces and n / total >= min_share
            }
        for unit, sequence in self.kb.items():
            found[unit].add(sequence)
        return {k: v for k, v in found.items() if v}


def mean(rows: Sequence[Sequence[float]]) -> tuple[float, ...]:
    return tuple(statistics.mean(r[j] for r in rows) for j in range(len(rows[0])))


def flags(routes: Sequence[str], paths: Paths, items) -> list[tuple[float, float]]:
    graphs = {k: Union(sorted(v)) for k, v in paths.items()}
    return [score([r], graphs, [i]) for r, i in zip(routes, items, strict=True)]


def library_flags(run: str, split: str, items) -> list[tuple[float, float]]:
    suffix = "" if split == "dev" else "@test"
    tasks = json.loads((RUNS / run / f"procedures-v2-embed{suffix}.json").read_text())["tasks"]
    found = {t["task_id"]: (t["ordered"] == len(t["writes"]), t["exact"]) for t in tasks}
    return [found[i.ticket.ticket_id] for i in items]


def unit(vectors) -> np.ndarray:
    v = np.asarray(vectors, dtype=np.float64)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class Mined:
    """The k-means groups of the logged opening messages with every path they show (coverage.py)."""

    def __init__(self, bench: Bench, seed: int, logged: set[str]) -> None:
        run = RUNS / f"abcd-guided-n200-s{seed}"
        config = RunConfig.model_validate_json((run / "config.json").read_text())
        read, _ = choose_tickets(bench.corpus.splits, config.n, config.gap_pool, config.seed)
        traces = load_traces(bench.corpus, 1000, config.seed)
        full = [*read, *(bench.by_id[t.ticket.ticket_id] for t in traces)]
        pool = [
            i
            for i in {i.ticket.ticket_id: i for i in full}.values()
            if i.actions and i.intent in logged
        ]
        self.embedder = bench.embedder
        self.vectors = unit(bench.embedder.embed_documents([i.ticket.text for i in pool]))
        k = min(len(load_library(run).active()), len(pool))
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(self.vectors)
        groups = defaultdict(list)
        for item, label in zip(pool, labels, strict=True):
            groups[f"k{label}"].append(item)
        self.paths = {g: {i.actions for i in v} for g, v in groups.items()}
        units = [
            RoutingUnit(unit_id=g, texts=tuple(i.ticket.text for i in v)) for g, v in groups.items()
        ]
        self.router = Router(units, bench.embedder, V2_EMBED.router)

    def read(self, items) -> tuple[list[tuple[float, float]], np.ndarray]:
        """The scores of the mined paths and each request's nearest logged message."""
        queries = unit(self.embedder.embed_queries([i.ticket.text for i in items]))
        nearest = (queries @ self.vectors.T).max(axis=1)
        return flags(routed(self.router, tickets(items)), self.paths, items), nearest


def contrasts(ours: Mapping[str, list], theirs: Mapping[str, list]) -> dict[str, dict]:
    """Ours minus the baseline over the seeds both have."""
    return {
        f"{a} - {b}, {m}": interval([x[j] - y[j] for x, y in zip(ours[a], theirs[b], strict=False)])
        for a in ours
        for b in theirs
        for j, m in enumerate(MEASURES)
    }


def no_log(bench: Bench, kb: Mapping[str, tuple[str, ...]], guide: Mapping[str, Texts]) -> dict:
    """The documented sequences alone, routed by each text, and the repaired placement's lead."""
    result: dict = {split: {} for split in bench.splits}
    for text in TEXTS:
        found = Documented(bench, kb, (), fix="none", guide=guide[text])
        for split, items in bench.splits.items():
            routes = routed(found.router, tickets(items))
            result[split][f"documented, text {text}"] = mean(
                flags(routes, {k: {v} for k, v in kb.items()}, items)
            )
    for split in bench.splits:
        ours = {
            "placement, repaired": [
                saved(f"abcd-place-real-repair-n200-s{s}", split) for s in range(6)
            ]
        }
        same = {k: [v] * 6 for k, v in result[split].items()}
        result[split] = {"means": result[split], "contrasts": contrasts(ours, same)}
    return result


def full_log(bench: Bench, kb: Mapping[str, tuple[str, ...]], guide: Mapping[str, Texts]) -> dict:
    rows: dict[str, dict[str, list]] = {s: defaultdict(list) for s in bench.splits}
    shape: dict[str, list[float]] = defaultdict(list)
    settings = {
        "": (MIN_TRACES, MIN_SHARE),
        ", at least 2 conversations": (2, MIN_SHARE),
        ", at least 5 conversations": (5, MIN_SHARE),
        ", at least 20% of the type": (MIN_TRACES, 0.2),
    }
    for seed in range(6):
        log = load_traces(bench.corpus, 1000, seed)
        for text, fix in VARIANTS:
            found = Documented(bench, kb, log, fix=fix, guide=guide[text])
            shape[f"conversations given to a type, {variant(text, fix)}"].append(found.moved)
            variants = {f"documented, {variant(text, fix)}": {k: {v} for k, v in kb.items()}}
            for label, setting in settings.items():
                variants[f"documented + frequent paths, {variant(text, fix)}{label}"] = found.paths(
                    *setting
                )
            for split, items in bench.splits.items():
                routes = routed(found.router, tickets(items))
                for name, paths in variants.items():
                    graphs = {k: Union(sorted(v)) for k, v in paths.items()}
                    rows[split][name].append(score(routes, graphs, items))
                    tries = {k: Trie(v) for k, v in paths.items()}
                    shape[f"{split}, precision, {name}"].append(
                        evaluate(tries, routes, items)["precision"]
                    )
            for name, paths in variants.items():
                shape[f"paths per unit, {name}"].append(statistics.mean(map(len, paths.values())))
    result: dict = {"shape": {k: statistics.mean(v) for k, v in shape.items()}}
    pair = best(rows["dev"], [f"documented + frequent paths, {variant(*v)}" for v in VARIANTS])
    result["chosen on dev"] = pair
    main_rows = (pair.replace(" + frequent paths", ""), pair)
    for split in bench.splits:
        ours = {}
        for label, base in LIBRARIES.items():
            for name, suffix in (
                ("repaired", "-repair"),
                ("+ extra-step", "-repair-xrepair"),
                ("+ all passes", "-repair-xrepair-mrepair"),
            ):
                found = [f"abcd-{base}{suffix}-n200-s{s}" for s in range(6)]
                suffix_file = "" if split == "dev" else "@test"
                have = [
                    r
                    for r in found
                    if (RUNS / r / f"procedures-v2-embed{suffix_file}.json").exists()
                ]
                if have:
                    assert have == found[: len(have)]
                    ours[f"{label}, {name}"] = [saved(r, split) for r in have]
                    if split == "test" and name != "+ all passes" and len(have) >= 3:
                        shape[f"test, precision, {label}, {name}"] = [
                            library_precision(bench, r, split) for r in have
                        ]
        result[split] = {
            "means": {k: mean(v) for k, v in {**rows[split], **ours}.items()},
            "contrasts": contrasts(ours, {k: rows[split][k] for k in main_rows}),
            "seeds 0-2": {k: mean(rows[split][k][:3]) for k in main_rows},
        }
    result["shape"] = {k: statistics.mean(v) for k, v in shape.items()}
    return result


def library_precision(bench: Bench, run: str, split: str) -> float:
    suffix = "" if split == "dev" else "@test"
    items = bench.splits[split]
    skills = list(load_library(RUNS / run).active())
    tasks = json.loads((RUNS / run / f"procedures-v2-embed{suffix}.json").read_text())["tasks"]
    routes = {t["task_id"]: (t["routed"] or [""])[0] for t in tasks}
    models = {sid: Trie(g.walks(limit=1000)) for sid, g in graphs_of(skills).items()}
    return evaluate(models, [routes[i.ticket.ticket_id] for i in items], items)["precision"]


def half_logged(
    bench: Bench, kb: Mapping[str, tuple[str, ...]], guide: Mapping[str, Texts]
) -> dict:
    alone, chosen = ({s: defaultdict(list) for s in bench.splits} for _ in range(2))
    to_mining: dict[str, list[float]] = defaultdict(list)
    libraries = {
        "ours": "abcd-guided-u50-repair-xrepair-mrepair-n200-s{}",
        "unrepaired skills": "abcd-guided-n200-s{}",
    }
    for seed in range(3):
        order, half = registry.logging_order("abcd", bench.settings, seed)
        logged = set(order[:half])
        log = [
            t
            for t in load_traces(bench.corpus, 1000, seed)
            if bench.by_id[t.ticket.ticket_id].intent in logged
        ]
        mined = Mined(bench, seed, logged)
        built = {v: Documented(bench, kb, log, fix=v[1], guide=guide[v[0]]) for v in VARIANTS}
        for split, items in bench.splits.items():
            rows = {
                f"documented + frequent paths, {variant(*v)}": flags(
                    routed(found.router, tickets(items)), found.paths(), items
                )
                for v, found in built.items()
            }
            for name, run in libraries.items():
                rows[name] = library_flags(run.format(seed), split, items)
            practice, nearest = mined.read(items)
            alone[split]["mined paths"].append(mean(practice))
            for tau in TAUS:
                to_mining[f"{split}, tau {tau}"].append(float((nearest >= tau).mean()))
            for name, row in rows.items():
                alone[split][name].append(mean(row))
                for tau in TAUS:
                    pick = [
                        p if near >= tau else r
                        for p, r, near in zip(practice, row, nearest, strict=True)
                    ]
                    chosen[split][f"{name}, tau {tau}"].append(mean(pick))
    result: dict = {
        "tau": {},
        "share sent to mining": {k: statistics.mean(v) for k, v in to_mining.items()},
    }
    documented = [k for k in alone["dev"] if k.startswith("documented")]
    baseline = best(alone["dev"], documented)
    for name in (*documented, *libraries):
        result["tau"][name] = max(TAUS, key=lambda t: mean(chosen["dev"][f"{name}, tau {t}"])[1])
    tuned = {k: chosen["dev"][f"{k}, tau {t}"] for k, t in result["tau"].items()}
    beside = best(tuned, documented)
    result["chosen on dev"] = {"alone": baseline, "with mined paths": beside}
    for split in bench.splits:
        behind = {k: chosen[split][f"{k}, tau {t}"] for k, t in result["tau"].items()}
        result[split] = {
            "alone": {k: mean(v) for k, v in alone[split].items()},
            "with mined paths": {k: mean(v) for k, v in behind.items()},
            "alone, contrasts": contrasts(
                {k: v for k, v in alone[split].items() if k not in documented},
                {k: alone[split][k] for k in documented},
            ),
            "with mined paths, contrasts": contrasts(
                {k: v for k, v in behind.items() if k not in documented},
                {k: behind[k] for k in documented},
            ),
        }
    return result


def half_missing(
    bench: Bench, kb: Mapping[str, tuple[str, ...]], guide: Mapping[str, Texts]
) -> dict:
    result: dict = {"chosen on dev": {}}
    mined = [Mined(bench, seed, set(kb)) for seed in range(3)]
    for split in bench.splits:
        rows: dict[str, list] = defaultdict(list)
        ours: dict[str, list] = defaultdict(list)
        for seed in range(3):
            removed = registry.held_out_intents("abcd", bench.settings, 0.5, seed)
            items = [i for i in bench.splits[split] if i.intent in removed]
            kept = {k: v for k, v in kb.items() if k not in removed}
            log = load_traces(bench.corpus, 1000, seed)
            for name, names in (("names known", sorted(removed)), ("names unknown", ())):
                for v in VARIANTS:
                    found = Documented(bench, kept, log, fix=v[1], guide=guide[v[0]], names=names)
                    routes = routed(found.router, tickets(items))
                    rows[f"documented + frequent paths, {name}, {variant(*v)}"].append(
                        mean(flags(routes, found.paths(), items))
                    )
            practice, _ = mined[seed].read(items)
            rows["mined paths"].append(mean(practice))
            for label, base in LIBRARIES.items():
                run = f"abcd-{base}-h50-repair-n200-s{seed}"
                ours[f"{label}, repaired"].append(on_removed(bench, run, seed, split))
        for name in ("names known", "names unknown"):
            if split == "dev":
                result["chosen on dev"][name] = best(rows, [k for k in rows if f", {name}," in k])
        picked = [*result["chosen on dev"].values(), "mined paths"]
        result[split] = {
            "means": {k: mean(v) for k, v in {**rows, **ours}.items()},
            "contrasts": contrasts(ours, {k: rows[k] for k in picked}),
        }
    return result


def main() -> None:
    bench = Bench()
    kb = {k: tuple(v) for k, v in json.loads(Path("data/abcd/kb.json").read_text()).items()}
    guide = guideline_texts()
    result = {
        "no log": no_log(bench, kb, guide),
        "full log": full_log(bench, kb, guide),
        "half of the types logged": half_logged(bench, kb, guide),
        "half of the guidelines missing": half_missing(bench, kb, guide),
    }
    (OUT / "documented_log_baseline.json").write_text(json.dumps(result, indent=2))

    def walk(name: str, node) -> None:
        if isinstance(node, dict) and "t_interval" in node:
            print(show(name, node))
        elif isinstance(node, dict):
            print(f"\n== {name}")
            for k, v in node.items():
                walk(k, v)
        elif isinstance(node, tuple):
            print(f"  {name:78s} {100 * node[0]:5.1f} / {100 * node[1]:5.1f}")
        else:
            print(f"  {name:78s} {node if isinstance(node, str) else f'{node:.3f}'}")

    walk("documented sequences + log", result)


if __name__ == "__main__":
    main()

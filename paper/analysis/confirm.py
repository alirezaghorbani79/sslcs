"""One confirmatory run of the main comparisons, on conversations not scored with these libraries.

    .venv/bin/python paper/analysis/confirm.py [--first | --outside-official]

The worth and skills + log were designed after dev and test had been scored. The plan below was
fixed before this script was first run.

*Conversations*: the build conversations with agent actions that are in no log of source_worth.py
(seeds 0-5) and whose message the teacher of these libraries did not read. Libraries, logs, routers
and the code of the methods are those of source_worth.py, unchanged; only the conversations scored
are new. The run thus tests whether the leads hold on new conversations, not on new libraries or
another corpus.

*Two runs*: the plan first also left out the pool of 2,000 messages that a seed reserves for the
gap search, which kept only 142 conversations (``--first``, confirm_first.json). None of these runs
searches for gaps, so the teacher of these libraries never saw that pool. The same plan was then
run once on the 1,517 conversations left out for that reason, none of them among the 142
(confirm.json). Nothing else changed between the two.

*Overlap with other runs* (found after the run): some of the 1,517 are in ABCD's official dev and
test parts, on which the runs of the official split (runs/induction/abcdo-*) were scored, and some
were in the samples the teacher of those runs read. The counts are written to the output, and
``--outside-official`` repeats the comparisons without the official dev and test conversations
(confirm_outside.json).

*Primary comparisons* (16, Holm's correction over them, two-sided t-test over six seeds, 0.05):
skills + log over mining and over retrieval with as many paths, on complete and exact, for the two
Sonnet libraries (messages + guidelines; guidelines only), with 200 conversations of all types and
with half of the types logged. Expected from test: the skills lead in all of them except complete
over retrieval with 200 conversations.

*Secondary*, without correction: the same with 1,000 and (added after the run) 100 conversations,
the logged and unlogged halves, and the worth. Every lead also gets an interval that resamples
seeds and conversations together.

Writes paper/analysis/out/confirm.json (or confirm_first.json, confirm_outside.json).
"""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from repair_effects import holm
from shared import MEASURES, OUT, Bench, interval, show
from source_worth import (
    DRAWS,
    MAX_RETRIEVED,
    SIZES,
    Library,
    Vectors,
    crossing,
    hits,
    mined,
    offered,
    retrieved,
)
from worth_checks import LIBRARIES, two_way

from sslcs.adapters.datasets import abcd, registry
from sslcs.eval.data import tickets
from sslcs.induce import RunConfig, choose_tickets
from sslcs.trace_repair import load_traces

SEEDS = range(6)
PRIMARY = ("200", "half")


def unused(bench: Bench, first: bool) -> list:
    """Build conversations with actions in no log and in no sample a teacher read: those in no
    reserved pool either (``first``), or the others."""
    used: set = set()
    pool: set = set()
    for seed in SEEDS:
        used |= {t.ticket.ticket_id for t in load_traces(bench.corpus, 1000, seed)}
        for run in LIBRARIES.values():
            path = Path(f"runs/induction/abcd-{run}-n200-s{seed}/config.json")
            cfg = RunConfig.model_validate_json(path.read_text())
            assert cfg.induction.gap_rounds == 0
            read, spare = choose_tickets(bench.corpus.splits, cfg.n, cfg.gap_pool, cfg.seed)
            used |= {i.ticket.ticket_id for i in read}
            pool |= {i.ticket.ticket_id for i in spare}
    left = [i for i in bench.corpus.splits.build if i.actions and i.ticket.ticket_id not in used]
    return [i for i in left if (i.ticket.ticket_id not in pool) == first]


def overlap(bench: Bench, items: list, parts: dict) -> dict[str, int]:
    """How many conversations are in each official part, and read by the teacher of its runs."""
    corpus = registry.load("abcd-official", bench.settings)
    read: set = set()
    for path in Path("runs/induction").glob("abcdo-*/config.json"):
        cfg = RunConfig.model_validate_json(path.read_text())
        sample, _ = choose_tickets(corpus.splits, cfg.n, cfg.gap_pool, cfg.seed)
        read |= {i.ticket.ticket_id for i in sample}
    ids = [i.ticket.ticket_id for i in items]
    return Counter(parts[i] for i in ids) | {"read, official-split runs": len(read & set(ids))}


def main() -> None:  # noqa: PLR0915
    first, outside = "--first" in sys.argv, "--outside-official" in sys.argv
    bench = Bench()
    items = unused(bench, first)
    parts = abcd.official_parts(registry.data_dir("abcd", bench.settings))
    if outside:
        items = [i for i in items if parts[i.ticket.ticket_id] == "train"]
    bench.splits = {"fresh": items}
    print(len(items), "conversations,", len({i.intent for i in items}), "request types", flush=True)
    vectors = Vectors(bench)
    queries = vectors.requests["fresh"]
    rows = defaultdict(list)  # name -> per seed, per conversation (complete, exact)
    worth = defaultdict(list)
    masks = []
    for seed in SEEDS:
        traces = [t for t in load_traces(bench.corpus, 1000, seed) if t.actions]
        full = [bench.by_id[t.ticket.ticket_id] for t in traces]
        libraries = {
            n: Library(bench, f"abcd-{r}-n200-s{seed}", traces) for n, r in LIBRARIES.items()
        }
        k = libraries["messages + guidelines"].size
        order, _ = registry.logging_order("abcd", bench.settings, seed)
        half = set(order[: round(0.5 * len(order))])
        masks.append(np.array([i.intent in half for i in items]))
        logs = defaultdict(list)
        for draw in range(DRAWS):
            shuffled = [*full]
            random.Random(1000 * seed + draw).shuffle(shuffled)
            for n in SIZES[:-1]:
                logs[str(n)].append(shuffled[:n])
        logs["1000"] = [full]
        logs["half"] = [[i for i in full if i.intent in half]]
        curves = defaultdict(list)
        for key, draws in logs.items():
            found = defaultdict(list)
            for log in draws:
                router, paths = mined(bench, vectors, log, k, seed)
                routes = [r.top.unit_id if r.top else "" for r in router.route(tickets(items))]
                found["mined"].append(hits(routes, paths, items))
                near = retrieved(queries, vectors, log, items)
                for name, lib in libraries.items():
                    own, routes = lib.own["fresh"], lib.routes["fresh"]
                    p = max(1, round(offered(routes, lib.walks)))
                    found[f"retrieved, as {name} alone"].append(near[:, p - 1])
                    p = min(MAX_RETRIEVED, max(1, round(offered(routes, lib.paths(log)))))
                    found[f"retrieved, as {name}"].append(near[:, p - 1])
                    found[name].append(np.maximum(own, hits(routes, lib.attached(log), items)))
            for name, draws_found in found.items():
                row = np.mean(draws_found, axis=0)
                rows[f"{key}: {name}"].append(row)
                if key != "half":
                    curves[name].append(row.mean(axis=0))
        for name, lib in libraries.items():
            own = lib.own["fresh"]
            rows[f"0: {name}"].append(own)
            for other in ("mined", f"retrieved, as {name} alone"):
                worth[f"{name}, against {other.split(',')[0]}"].append(
                    [
                        crossing(SIZES, [c[j] for c in curves[other]], own.mean(axis=0)[j])
                        for j in (0, 1)
                    ]
                )
        print("seed", seed, flush=True)

    out: dict = {
        "conversations": len(items),
        "overlap": overlap(bench, items, parts),
        "scores": {},
        "leads": {},
        "worth": {},
    }
    for name, found in rows.items():
        out["scores"][name] = [float(x) for x in np.mean([r.mean(axis=0) for r in found], axis=0)]
    for key in ("100", "200", "half", "1000"):
        for name in LIBRARIES:
            for other in ("mined", f"retrieved, as {name}"):
                diffs = np.array(
                    [
                        a - b
                        for a, b in zip(
                            rows[f"{key}: {name}"], rows[f"{key}: {other}"], strict=True
                        )
                    ]
                )
                for j, m in enumerate(MEASURES):
                    label = f"{key}: {name} - {other.split(',')[0]}, {m}"
                    out["leads"][label] = interval([float(d.mean()) for d in diffs[:, :, j]]) | {
                        "two_way": two_way(diffs[:, :, j])["interval"]
                    }
                    if key == "half":
                        for part, keep in (("logged", True), ("unlogged", False)):
                            out["leads"][f"{label}, {part} types"] = interval(
                                [
                                    float(d[mask == keep].mean())
                                    for d, mask in zip(diffs[:, :, j], masks, strict=True)
                                ]
                            )
    primary = {
        k: d["p"]
        for k, d in out["leads"].items()
        if k.split(":")[0] in PRIMARY and not k.endswith("types")
    }
    for k, p in holm(primary).items():
        out["leads"][k]["p_holm"] = p
    for name, pairs in worth.items():
        for j, m in enumerate(MEASURES):
            sizes = [v[j] for v in pairs]
            reached = [x for x in sizes if x is not None]
            out["worth"][f"{name}, {m}"] = (
                interval(reached) if reached == sizes else {"reached": len(reached)}
            )
    name = "confirm_first" if first else "confirm_outside" if outside else "confirm"
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=2))
    for name, (a, b) in out["scores"].items():
        if name.split(":")[0] in ("0", "100", "200", "half", "1000"):
            print(f"  {name:60s} {100 * a:5.1f} / {100 * b:5.1f}")
    for name, d in out["leads"].items():
        extra = ""
        if "two_way" in d:
            extra += " two-way ({:+.1f}, {:+.1f})".format(*(100 * x for x in d["two_way"]))
        if "p_holm" in d:
            extra += f" holm={d['p_holm']:.4f}"
        print(show(name, d) + extra)
    for name, d in out["worth"].items():
        print(f"  {name:55s}", *([d["mean"], *d["t_interval"]] if "mean" in d else [d]))


if __name__ == "__main__":
    main()

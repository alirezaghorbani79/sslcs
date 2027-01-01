"""What lies behind the one-path reader's choices (attached_reader.py), from its saved answers.

    .venv/bin/python paper/analysis/reader_checks.py

- *rule*: the share a rule without a reader gets right: the most frequent logged path of the routed
  skill (its first written path if none is attached) or mined group, the most similar conversation's
  path for retrieval.
- *written*, *attached*: for skills + log, how often the reader picks the right path when the skill
  wrote it, and when it is only attached; and the share of written paths among those shown and among
  the wrong choices.
- *paired*: skills + log against another method where both show the agent's path.
- *bootstrap*: leads when seeds and conversations are resampled together (10,000 draws).
- *selector*: the post hoc rule on logged and unlogged types.
- *logged only*: the reader shown the skills' logged paths without the written ones (--logged-only),
  against the three methods.
- *repair alone*: the repaired skills, and the unrepaired ones with as many logged paths, against
  the unrepaired skills without a log.
- *random order*: the picks and the paired leads again, from the answers of --shuffled; its means
  and leads are in attached_reader_shuffled.json.

Writes paper/analysis/out/reader_checks.json.
"""

import json
import statistics
from pathlib import Path

import numpy as np
from attached_reader import (
    CELLS,
    LOGGED_ONLY,
    RUNS,
    SHUFFLED,
    TAU,
    Skills,
    logged_similarity,
    methods,
    the_log,
)
from shared import OUT, Bench, interval, show
from source_worth import Vectors

from sslcs.adapters.datasets import registry

SPLIT, LIMIT, SEEDS, DRAWS = "test", 500, range(6), 10_000
BOTH = "skills + log"
ONLY = "logged paths of the skills"


def rows_of(
    bench: Bench, vectors: Vectors, cell: str, seed: int, runs: Path = RUNS
) -> dict[str, list[dict]]:
    """The saved answers of one cell and seed, with the paths shown rebuilt and checked."""
    items = bench.splits[SPLIT][:LIMIT]
    saved = json.loads((runs / f"{SPLIT}-{cell}-s{seed}.json").read_text())
    log = the_log(bench, cell, seed)
    skills = Skills(bench, f"abcd-guided-n200-s{seed}", log, items)
    order, _ = registry.logging_order("abcd", bench.settings, seed)
    logged = set(order[: round(0.5 * len(order))])
    near = logged_similarity(bench, vectors, cell=cell, seed=seed, split=SPLIT)
    found = {}
    for name, offers in methods(bench, vectors, items, cell=cell, seed=seed, split=SPLIT).items():
        found[name] = []
        answers = zip(items, offers, saved[name], strict=True)
        for i, (item, (_, paths), answer) in enumerate(answers):
            assert (len(paths), item.actions in paths) == (answer["offered"], answer["listed"])
            route = skills.routes[i]
            written = skills.walks.get(route, [])
            rule = paths[0] if paths else None
            if name == BOTH and skills.seen[route]:
                rule = skills.seen[route].most_common(1)[0][0]
            found[name].append(
                {
                    "exact": answer["exact"],
                    "listed": answer["listed"],
                    "rule": rule == item.actions,
                    "first": bool(paths) and paths[0] == item.actions,
                    "logged": item.intent in logged,
                    "near": bool(near[i] >= TAU),
                    "written": item.actions in written,
                    "chose_written": tuple(answer.get("chosen") or ()) in written,
                    "written_share": len(set(written)) / max(len(paths), 1),
                }
            )
    return found


def mean(rows, key) -> float:
    return statistics.mean(r[key] for r in rows)


def bootstrap(a: list[list[dict]], b: list[list[dict]]) -> list[float]:
    """Interval of the mean lead; a conversation outside the part has weight zero."""
    rng = np.random.default_rng(0)
    pairs = zip(a, b, strict=True)
    d = np.array([[x["exact"] - y["exact"] for x, y in zip(*z, strict=True)] for z in pairs])
    w = np.array([[x["in"] for x in rows] for rows in a], float)
    draws = []
    for _ in range(DRAWS):
        s, i = rng.integers(0, len(d), len(d)), rng.integers(0, d.shape[1], d.shape[1])
        dd, ww = d[s][:, i], w[s][:, i]
        draws.append(float(((dd * ww).sum(1) / ww.sum(1)).mean()))
    return [float(x) for x in np.percentile(draws, [2.5, 97.5])]


def picks(cut: list[dict[str, list[dict]]]) -> dict:
    """For skills + log: how often a written and an attached path is picked where it is right."""
    shown = [r for s in cut for r in s[BOTH] if r["listed"]]
    wrong = [r for r in shown if not r["exact"]]
    return {
        "written": mean([r for r in shown if r["written"]], "exact"),
        "attached": mean([r for r in shown if not r["written"]], "exact"),
        "written among shown": mean(shown, "written_share"),
        "written among wrong": mean(wrong, "chose_written"),
    }


def paired(cut: list[dict[str, list[dict]]], other: str) -> dict:
    """Skills + log against another method where both show the agent's path."""
    gaps = [
        statistics.mean(
            x["exact"] - y["exact"]
            for x, y in zip(s[BOTH], s[other], strict=True)
            if x["listed"] and y["listed"]
        )
        for s in cut
    ]
    return interval(gaps)


def repair_alone() -> dict:
    """The gain over the skills without a log; not part of the correction in attached_reader.py."""
    gains: dict[str, list[float]] = {"repaired": [], "attached, equal size": []}
    for s in SEEDS:
        alone = mean(json.loads((RUNS / f"{SPLIT}-none-s{s}.json").read_text())["skills"], "exact")
        answers = json.loads((RUNS / f"{SPLIT}-1000-s{s}.json").read_text())
        for name, found in gains.items():
            found.append(mean(answers[name], "exact") - alone)
    out = {f"{name} - skills": interval(found) for name, found in gains.items()}
    for name, d in out.items():
        print(show(name, d))
    return out


def random_order(bench: Bench, vectors: Vectors) -> dict:
    out: dict = {}
    for cell in ("200", "half"):
        seeds = [rows_of(bench, vectors, cell, s, SHUFFLED) for s in SEEDS]
        parts = {cell: (True, False)}
        if cell == "half":
            parts |= {"half, logged": (True,), "half, unlogged": (False,)}
        for part, sides in parts.items():
            cut = [{n: [r for r in s[n] if r["logged"] in sides] for n in s} for s in seeds]
            d = out[part] = picks(cut)
            print("random order,", part, {k: round(v, 3) for k, v in d.items()})
            for other in ("mined", "retrieved"):
                d[f"both shown, over {other}"] = paired(cut, other)
                print(show(f"both shown, over {other}", d[f"both shown, over {other}"]))
    return out


def without_written(bench: Bench) -> dict:
    """The reader without the written paths, per cell with all six seeds answered."""
    out: dict = {}
    for cell in CELLS[1:]:
        if not all((LOGGED_ONLY / f"{SPLIT}-{cell}-s{s}.json").exists() for s in SEEDS):
            continue
        rows = []
        for s in SEEDS:
            name = f"{SPLIT}-{cell}-s{s}.json"
            answers = json.loads((RUNS / name).read_text())
            rows.append(answers | json.loads((LOGGED_ONLY / name).read_text()))
        kept = [registry.logging_order("abcd", bench.settings, s)[0] for s in SEEDS]
        logged = [set(order[: round(0.5 * len(order))]) for order in kept]
        parts = {cell: (True, False)}
        if cell == "half":
            parts |= {"half, logged": (True,), "half, unlogged": (False,)}
        for part, sides in parts.items():
            cut = [
                {n: [r for r in a[n] if (r["intent"] in known) in sides] for n in a}
                for a, known in zip(rows, logged, strict=True)
            ]
            d = out[part] = {
                key: statistics.mean(mean(a[ONLY], key) for a in cut)
                for key in ("exact", "listed", "offered")
            }
            print(part, {k: round(v, 3) for k, v in d.items()})
            for other in (BOTH, "mined", "retrieved"):
                gaps = [mean(a[other], "exact") - mean(a[ONLY], "exact") for a in cut]
                d[f"{other} - logged only"] = interval(gaps)
                print(show(f"{other} - logged only", d[f"{other} - logged only"]))
            pairs = [
                [
                    x["exact"] - y["exact"]
                    for x, y in zip(a[BOTH], a[ONLY], strict=True)
                    if y["listed"]
                ]
                for a in cut
            ]
            if all(pairs):
                d["both shown"] = interval([statistics.mean(p) for p in pairs])
                print(show("skills + log - logged only, both shown", d["both shown"]))
    return out


def main() -> None:
    bench = Bench()
    vectors = Vectors(bench)
    out: dict = {}
    for cell in CELLS[1:]:
        seeds = [rows_of(bench, vectors, cell, s) for s in SEEDS]
        parts = {cell: lambda r: True}
        if cell == "half":
            parts |= {
                "half, logged": lambda r: r["logged"],
                "half, unlogged": lambda r: not r["logged"],
            }
        for part, inside in parts.items():
            print(part)
            d = out[part] = {"rule": {}, "leads": {}, "bootstrap": {}}
            cut = {n: [[r for r in s[n] if inside(r)] for s in seeds] for n in seeds[0]}
            for name in (BOTH, "mined", "retrieved"):
                by_seed = cut[name]
                rule = [mean(rows, "rule") for rows in by_seed]
                read = [mean(rows, "exact") for rows in by_seed]
                shown = [r for rows in by_seed for r in rows if r["listed"]]
                d["rule"][name] = {
                    "reader": statistics.mean(read),
                    "rule": statistics.mean(rule),
                    "first when shown": mean(shown, "first"),
                    "gain": interval([x - y for x, y in zip(read, rule, strict=True)]),
                }
                three = ("reader", "rule", "first when shown")
                print(f"  {name:12s}", {k: round(d["rule"][name][k], 3) for k in three})
                print(show("  reader - rule", d["rule"][name]["gain"]))
            shown = [r for rows in cut[BOTH] for r in rows if r["listed"]]
            wrong = [r for r in shown if not r["exact"]]
            d["pick"] = {
                "written": mean([r for r in shown if r["written"]], "exact"),
                "attached": mean([r for r in shown if not r["written"]], "exact"),
                "share attached only": 1 - mean(shown, "written"),
                "written among shown": mean(shown, "written_share"),
                "written among wrong": mean(wrong, "chose_written"),
            }
            print("  ", {k: round(v, 3) for k, v in d["pick"].items()})
            for other in ("mined", "retrieved"):
                pairs = [
                    [
                        x["exact"] - y["exact"]
                        for x, y in zip(a, b, strict=True)
                        if x["listed"] and y["listed"]
                    ]
                    for a, b in zip(cut[BOTH], cut[other], strict=True)
                ]
                d["leads"][f"both shown, over {other}"] = interval(
                    [statistics.mean(p) for p in pairs]
                )
                print(show(f"both shown, over {other}", d["leads"][f"both shown, over {other}"]))
            pairs = [(BOTH, "mined"), (BOTH, "retrieved")]
            if cell == "1000":
                pairs += [("repaired", "attached, equal size"), ("repaired", BOTH)]
            for a, b in pairs:
                marked = [[r | {"in": inside(r)} for r in s[a]] for s in seeds]
                d["bootstrap"][f"{a} - {b}"] = bootstrap(marked, [s[b] for s in seeds])
                print(
                    "   bootstrap",
                    a,
                    "-",
                    b,
                    [round(100 * x, 1) for x in d["bootstrap"][f"{a} - {b}"]],
                )
            chosen = [
                statistics.mean((m if m["near"] else x)["exact"] for m, x in zip(a, b, strict=True))
                for a, b in zip(cut["mined"], cut[BOTH], strict=True)
            ]
            d["leads"]["selector over skills + log"] = interval(
                [x - mean(rows, "exact") for x, rows in zip(chosen, cut[BOTH], strict=True)]
            )
            d["near"] = statistics.mean(mean(rows, "near") for rows in cut[BOTH])
            print(
                show("selector over skills + log", d["leads"]["selector over skills + log"]),
                d["near"],
            )
    out["repair alone"] = repair_alone()
    out["random order"] = random_order(bench, vectors)
    out["logged only"] = without_written(bench)
    (OUT / "reader_checks.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

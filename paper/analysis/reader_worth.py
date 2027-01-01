"""The one-path reader on guidelines alone, on smaller logs, and on retrieval ranked by a vote.

    SSLCS_EXECUTOR_REASONING_EFFORT=low .venv/bin/python paper/analysis/reader_worth.py
    .venv/bin/python paper/analysis/reader_worth.py --report

``attached_reader.py`` reads the skills written from messages and guidelines, with 200 conversations
or more. A review asked for the skills from the guidelines alone, which need no other text, and for
the worth of the written sources when one path must be chosen. Reader, prompt, conversations (500 of
test) and logs are those of ``attached_reader.py``: the logs of fewer than 200 conversations are the
first ones of the same random order. Five parts, in the order they are run:

- ``guidelines``: skills from the guidelines alone, without a log, with 200 conversations and with
  half of the types logged, and retrieval with as many paths as each offers with its log;
- ``small``: mined paths from 50 and 100 conversations, and retrieval with as many paths as the
  skills (messages + guidelines) offer without a log, from 50, 100 and 200;
- ``vote``: retrieval as in ``attached_reader.py``, its paths ranked by the vote of ``voting.py``;
- ``small-guidelines``: retrieval with as many paths as the skills from the guidelines alone offer;
- ``hundred``: both libraries + log with 100 conversations, and retrieval with as many paths as each
  offers (the mined paths of that log are in ``small``). Added on 1 January 2027, after the other
  parts were read; its four leads and their correction were fixed before it was run.

The report corrects the eight leads over mining and retrieval of ``guidelines`` on their own, the
four of ``hundred`` on their own, and all twelve together with the 21 comparisons of
``attached_reader.py``, whose report has to be there.

Writes runs/reader-worth/<part>-s<seed>.json, and with --report
paper/analysis/out/reader_worth.json.
"""

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from attached_reader import READER, RUNS, TOPS, Offer, Skills, ask, mined, retrieved, the_log
from reader_checks import bootstrap
from repair_effects import holm
from shared import OUT, Bench, interval, show
from source_worth import MAX_RETRIEVED, Vectors, crossing
from voting import voted

from sslcs.adapters.datasets import registry
from sslcs.config import Settings
from sslcs.wiring import build_teacher
from sslcs.workflow import _parallel

WORTH_RUNS = Path("runs/reader-worth")
SPLIT, LIMIT, SEEDS = "test", 500, range(6)
PARTS = ("guidelines", "small", "vote", "small-guidelines", "hundred")
SMALL = (50, 100, 200)


def mean_paths(offers: list[Offer]) -> int:
    return min(MAX_RETRIEVED, max(1, round(statistics.mean(len(p) for _, p in offers))))


def methods(bench: Bench, vectors: Vectors, items, part: str, seed: int) -> dict[str, list[Offer]]:
    queries = vectors.requests[SPLIT][: len(items)]
    both, alone = f"abcd-guided-n200-s{seed}", f"abcd-guidelines-n200-s{seed}"
    order = the_log(bench, "200", seed)
    found: dict[str, list[Offer]] = {}
    if part == "guidelines":
        found["none: guidelines only"] = Skills(bench, alone, [], items).offers(0)
        for cell in ("200", "half"):
            log = the_log(bench, cell, seed)
            offers = Skills(bench, alone, log, items).offers(TOPS[-1])
            found[f"{cell}: guidelines only + log"] = offers
            found[f"{cell}: retrieved, as guidelines only"] = retrieved(
                queries, vectors, log, mean_paths(offers)
            )
    elif part == "hundred":
        for name, library in (("messages + guidelines", both), ("guidelines only", alone)):
            offers = Skills(bench, library, order[:100], items).offers(TOPS[-1])
            found[f"100: {name} + log"] = offers
            found[f"100: retrieved, as {name}"] = retrieved(
                queries, vectors, order[:100], mean_paths(offers)
            )
    elif part == "vote":
        for cell in ("200", "half"):
            log = the_log(bench, cell, seed)
            p = mean_paths(Skills(bench, both, log, items).offers(TOPS[-1]))
            title = "What agents did in the recorded conversations with the most similar requests"
            paths, _ = voted(queries, vectors, log)
            found[f"{cell}: retrieved by vote"] = [(title, ranked[:p]) for ranked in paths]
    else:
        skills = Skills(bench, both if part == "small" else alone, [], items)
        p = mean_paths(skills.offers(0))
        for n in SMALL:
            if part == "small" and n < SMALL[-1]:
                k = len(skills.walks)
                found[f"{n}: mined"] = mined(bench, vectors, order[:n], items, k=k, seed=seed)
            found[f"{n}: retrieved"] = retrieved(queries, vectors, order[:n], p)
    return found


def run(parts: list[str], workers: int) -> None:
    bench = Bench()
    vectors = Vectors(bench)
    items = bench.splits[SPLIT][:LIMIT]
    teacher = build_teacher(Settings().model_copy(update={"teacher_model": READER}))
    WORTH_RUNS.mkdir(parents=True, exist_ok=True)
    for part in parts:
        for seed in SEEDS:
            out = WORTH_RUNS / f"{part}-s{seed}.json"
            result = json.loads(out.read_text()) if out.exists() else {}
            for name, offers in methods(bench, vectors, items, part, seed).items():
                if name in result:
                    continue
                start = time.time()
                jobs = [
                    lambda i=i, o=o: ask(teacher, i, o) for i, o in zip(items, offers, strict=True)
                ]
                rows = _parallel(jobs, workers)
                result[name] = [
                    r | {"id": i.ticket.ticket_id, "intent": i.intent}
                    for r, i in zip(rows, items, strict=True)
                ]
                out.write_text(json.dumps(result))
                asked = sum(r["listed"] for r in rows)
                print(
                    f"{part} s{seed} {name}: {sum(r['exact'] for r in rows) / len(rows):.3f} of "
                    f"{asked / len(rows):.3f} listed, "
                    f"{statistics.mean(r['offered'] for r in rows):.1f} paths, "
                    f"{(time.time() - start) / max(asked, 1):.2f} s per call",
                    flush=True,
                )


def report() -> None:  # noqa: PLR0915
    """Means per method, the leads of the skills, and the worth when one path must be chosen."""
    settings = Settings()
    rates: dict = defaultdict(lambda: defaultdict(dict))  # method -> measure -> seed -> rate
    kept: dict = defaultdict(dict)  # method -> seed -> rows, "in" where the part holds the request
    for seed in SEEDS:
        order, _ = registry.logging_order("abcd", settings, seed)
        logged = set(order[: round(0.5 * len(order))])
        answers = {}
        for cell in ("none", "200", "half", "1000"):
            saved = json.loads((RUNS / f"{SPLIT}-{cell}-s{seed}.json").read_text())
            both = {f"{cell}: messages + guidelines, {k}": v for k, v in saved.items()}
            answers |= both
        for part in PARTS:
            path = WORTH_RUNS / f"{part}-s{seed}.json"
            saved = json.loads(path.read_text()) if path.exists() else {}
            mark = " (as guidelines only alone)" if part == "small-guidelines" else ""
            mark = " (as messages + guidelines alone)" if part == "small" else mark
            answers |= {k + (mark if "retrieved" in k else ""): v for k, v in saved.items()}
        for name, rows in answers.items():
            parts = {"": rows}
            if name.startswith("half"):
                parts[", logged types"] = [r for r in rows if r["intent"] in logged]
                parts[", unlogged types"] = [r for r in rows if r["intent"] not in logged]
            for part, rs in parts.items():
                for key in ("exact", "listed", "offered"):
                    rates[name + part][key][seed] = statistics.mean(r[key] for r in rs)
                inside = {r["id"] for r in rs}
                kept[name + part][seed] = [r | {"in": r["id"] in inside} for r in rows]

    out: dict = {"means": {}, "leads": {}, "worth": {}}
    for name, d in rates.items():
        out["means"][name] = {k: statistics.mean(v.values()) for k, v in d.items()} | {
            "seeds": len(d["exact"])
        }

    def lead(a: str, b: str) -> None:
        x, y = rates[a]["exact"], rates[b]["exact"]
        seeds = sorted(x.keys() & y.keys())
        if len(seeds) > 1:
            assert all(
                [r["id"] for r in kept[a][s]] == [r["id"] for r in kept[b][s]] for s in seeds
            )
            out["leads"][f"{a} - {b}"] = interval([x[s] - y[s] for s in seeds]) | {
                "two_way": bootstrap([kept[a][s] for s in seeds], [kept[b][s] for s in seeds])
            }

    both, alone = "messages + guidelines, ", "guidelines only + log"
    for cell in ("200", "half"):
        for part in ("", ", logged types", ", unlogged types") if cell == "half" else ("",):
            lead(f"{cell}: {alone}{part}", f"{cell}: {both}mined{part}")
            lead(f"{cell}: {alone}{part}", f"{cell}: retrieved, as guidelines only{part}")
    primary = list(out["leads"])
    for name in ("guidelines only", "messages + guidelines"):
        for other in ("100: mined", f"100: retrieved, as {name}"):
            lead(f"100: {name} + log", other)
    hundred = [k for k in out["leads"] if k not in primary]
    lead(f"200: {alone}", "none: guidelines only")
    lead("100: guidelines only + log", "none: guidelines only")
    lead("100: messages + guidelines + log", f"none: {both}skills")
    for cell in ("200", "half"):
        for part in ("", ", logged types", ", unlogged types") if cell == "half" else ("",):
            vote = f"{cell}: retrieved by vote{part}"
            lead(f"{cell}: {both}skills + log{part}", vote)
            lead(vote, f"{cell}: {both}retrieved{part}")
    for family in (primary, hundred):
        for name, p in holm({k: out["leads"][k]["p"] for k in family}).items():
            out["leads"][name]["p_holm"] = p
    # the same leads together with the 21 comparisons that attached_reader.py corrects
    earlier = json.loads((OUT / "attached_reader.json").read_text())["leads"]
    family = {f"attached_reader: {k}": d["p"] for k, d in earlier.items() if "p_holm" in d}
    together = holm(family | {k: out["leads"][k]["p"] for k in primary + hundred})
    out["together"] = {"comparisons": len(together), "p_holm": together}

    curves = {
        "mined": ("50: mined", "100: mined", f"200: {both}mined", f"1000: {both}mined"),
        "retrieved": tuple(f"{n}: retrieved (as {{}} alone)" for n in SMALL),
    }
    sources = {
        "messages + guidelines": f"none: {both}skills",
        "guidelines only": "none: guidelines only",
    }
    for source, own in sources.items():
        for method, templates in curves.items():
            names = [n.format(source) for n in templates]
            sizes = (*SMALL, 1000)[: len(names)]
            seeds = [s for s in SEEDS if all(s in rates[n]["exact"] for n in [own, *names])]
            if not seeds:
                continue
            found = [
                crossing(sizes, [rates[n]["exact"][s] for n in names], rates[own]["exact"][s])
                for s in seeds
            ]
            mean = [statistics.mean(rates[n]["exact"][s] for s in seeds) for n in names]
            level = statistics.mean(rates[own]["exact"][s] for s in seeds)
            out["worth"][f"{source}, against {method}"] = {
                "per_seed": found,
                "of the mean curves": crossing(sizes, mean, level),
            } | (interval(found) if None not in found and len(found) > 1 else {})
    (OUT / "reader_worth.json").write_text(json.dumps(out, indent=2))
    for name, d in out["means"].items():
        print(
            f"  {name:75s} {100 * d['exact']:5.1f} ({100 * d['listed']:.1f} / "
            f"{d['offered']:.1f}) {d['seeds']} seeds"
        )
    for name, d in out["leads"].items():
        both_ways = " two-way ({:+.1f}, {:+.1f})".format(*(100 * x for x in d["two_way"]))
        holm_p = f" holm={d['p_holm']:.4f}" if "p_holm" in d else ""
        print(show(name, d) + both_ways + holm_p)
    print(f"  corrected over all {len(together)} comparisons:")
    for name, p in together.items():
        print(f"    {name}: {p:.4f}")
    for name, d in out["worth"].items():
        print(f"  {name}: {d}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", default=",".join(PARTS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report()
    else:
        run(args.parts.split(","), args.workers)


if __name__ == "__main__":
    main()

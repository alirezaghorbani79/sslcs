"""The one-path reader on skills with attached logged paths, and on the methods without guidelines.

    SSLCS_EXECUTOR_REASONING_EFFORT=low .venv/bin/python paper/analysis/attached_reader.py \
        --split test --limit 500 [--cells none,200,half,1000] [--seeds 0,1,2,3,4,5] [--workers 3]
    .venv/bin/python paper/analysis/attached_reader.py --report

The scores of ``source_worth.py`` credit any path the routed procedure offers. Here gpt-oss-20b (a
local model) reads the finished conversation without the agent's actions, is shown exactly the paths
the method offers for its opening request, and must choose one; the choice counts if it equals the
agent's sequence. If that sequence is not among the paths the choice cannot count, so the reader is
only asked when it is. Every method therefore pays for the paths it offers.

Cells: no log (``none``), 200 logged conversations (first random order of ``source_worth.py``), logs
for half of the request types (``half``), and the whole log (``1000``). Methods: skills (messages +
guidelines) + log; mined; retrieved with as many paths as skills + log offer on average; with the
whole log also the repaired skills and the unrepaired ones with as many logged paths. Each method's
paths come in its own order: written paths and then attached ones by frequency, mined ones by
frequency, retrieved ones by similarity.

The report adds a *selector*, from the same answers: the mined paths where the log holds a similar
request (cosine of at least 0.4, the threshold that coverage.py had chosen on dev), skills + log
elsewhere. It was added after the answers were read, so Holm's correction leaves it out.

``--shuffled`` is a control added after a review of the first results: the paths of every method in
random order under the same heading, with its own answers in runs/attached-reader-shuffled/ and its
own report. Written paths otherwise come first, and the headings differ between the methods.

``--logged-only`` is a second one: the skills' logged paths without the written ones, by frequency
and under the heading of skills + log, so that only the written paths differ
(runs/attached-reader-logged-only/, read by reader_checks.py).

Writes runs/attached-reader/<split>-<cell>-s<seed>.json, and with --report
paper/analysis/out/attached_reader.json.
"""

import argparse
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from repair_effects import holm
from shared import OUT, Bench, Run, interval, show
from sklearn.cluster import KMeans
from source_worth import MAX_RETRIEVED, Vectors

from sslcs.adapters.datasets import registry
from sslcs.application.induction.trace_repair import graphs_of
from sslcs.application.routing import Router, RoutingUnit
from sslcs.application.teacher import Teacher, TeacherOutputError
from sslcs.config import Settings
from sslcs.eval.data import tickets
from sslcs.ports.llm import TeacherCallError, TeacherRequest
from sslcs.routing_setups import V2_EMBED
from sslcs.trace_repair import load_traces
from sslcs.wiring import build_teacher
from sslcs.workflow import RETRIES, RETRY_WAIT, PathChoice, _parallel, without_actions

RUNS = Path("runs/attached-reader")
SHUFFLED = Path("runs/attached-reader-shuffled")
LOGGED_ONLY = Path("runs/attached-reader-logged-only")
NEUTRAL = "The company's recorded ways of handling a request like this one"
READER = "local:gpt-oss-20b-16k"
CELLS = ("none", "200", "half", "1000")
TOPS = (*range(9), 10**6)
SLACK = 0.25  # as in attach_or_repair.py
TAU = 0.4  # chosen on dev for the selector with unrepaired skills (coverage.py)
SYSTEM = """\
You read a finished customer-service conversation between a customer and an agent of an online \
clothing store. The agent clicked buttons in the company's system during the conversation \
(looking up accounts, verifying identity, issuing refunds, and so on); those clicks were removed \
from the transcript. You also get the company's procedure for this kind of request, with \
numbered paths: a path is the exact sequence of buttons an agent clicks when the procedure goes \
that way. Choose the one path whose buttons the agent clicked in this conversation, in order, \
with no button missing or added. Answer with its id."""
type Path_ = tuple[str, ...]
type Offer = tuple[str, list[Path_]]  # title, paths in the order shown


class Skills:
    """A library's routes and, per skill, its written paths and the logged ones by frequency."""

    def __init__(self, bench: Bench, name: str, log, items) -> None:
        run = Run(bench, name)
        graphs = graphs_of(list(run.skills.values()))
        self.title = {k: f"{s.name}. {s.scheduling.goal}" for k, s in run.skills.items()}
        self.walks = {k: list(dict.fromkeys(g.walks(limit=1000))) for k, g in graphs.items()}
        self.routes = run.routes(run.skills, tickets(items))
        self.seen: dict[str, Counter] = defaultdict(Counter)
        if log:
            for item, skill in zip(log, run.routes(run.skills, tickets(log)), strict=True):
                self.seen[skill][item.actions] += 1

    def paths(self, skill: str, top: int) -> list[Path_]:
        attached = [a for a, _ in self.seen[skill].most_common(top)]
        return list(dict.fromkeys([*self.walks.get(skill, []), *attached]))

    def size(self, top: int = 0) -> float:
        return statistics.mean(len(self.paths(k, top)) for k in self.walks)

    def logged_only(self) -> list[Offer]:
        """The logged paths of each request's skill; some of them equal a written one."""
        paths = {k: [a for a, _ in c.most_common()] for k, c in self.seen.items()}
        return [(self.title.get(r, ""), paths.get(r, [])) for r in self.routes]

    def offers(self, top: int) -> list[Offer]:
        return [(self.title.get(r, ""), self.paths(r, top)) for r in self.routes]


def mined(bench: Bench, vectors: Vectors, log, items, *, k: int, seed: int) -> list[Offer]:
    """As ``source_worth.mined``; a group is described by its three most central requests."""
    vec = vectors.log(log)
    km = KMeans(n_clusters=min(k, len(log)), n_init=10, random_state=seed).fit(vec)
    groups = defaultdict(list)
    for i, label in enumerate(km.labels_):
        groups[f"k{label}"].append(i)
    units = [
        RoutingUnit(unit_id=g, texts=tuple(log[i].ticket.text for i in v))
        for g, v in groups.items()
    ]
    found: dict[str, Offer] = {}
    for g, members in groups.items():
        centre = km.cluster_centers_[int(g[1:])]
        typical = sorted(members, key=lambda i, c=centre: -float(vec[i] @ c))[:3]
        title = "Requests like " + " / ".join(f'"{log[i].ticket.text}"' for i in typical)
        found[g] = (title, [a for a, _ in Counter(log[i].actions for i in members).most_common()])
    routes = Router(units, bench.embedder, V2_EMBED.router).route(tickets(items))
    return [found[r.top.unit_id] if r.top else ("", []) for r in routes]


def retrieved(queries: np.ndarray, vectors: Vectors, log, p: int) -> list[Offer]:
    order = np.argsort(-(queries @ vectors.log(log).T), axis=1, kind="stable")
    title = "What agents did in the recorded conversations with the most similar requests"
    return [(title, list(dict.fromkeys(log[j].actions for j in near))[:p]) for near in order]


def ask(teacher: Teacher, item, offer: Offer) -> dict:
    title, paths = offer
    row = {"offered": len(paths), "listed": item.actions in paths, "exact": False}
    if not row["listed"]:
        return row
    table = {f"P{j}": p for j, p in enumerate(paths, 1)}
    lines = [f"{i}: {' -> '.join(p) if p else '(no button)'}" for i, p in table.items()]
    shown = f"Procedure: {title}\n" + "\n".join(lines)
    prompt = f"{shown}\n\nConversation:\n{without_actions(item.dialogue)}"
    request = TeacherRequest(task="attached_reader", system=SYSTEM, prompt=prompt)
    chosen = table.get(choose(teacher, request).strip(), ())
    return row | {"exact": chosen == item.actions, "chosen": chosen}


def choose(teacher: Teacher, request: TeacherRequest) -> str:
    for attempt in range(RETRIES):
        try:
            return teacher.generate(request, PathChoice).value.path
        except TeacherOutputError:
            return ""
        except TeacherCallError:  # a busy service: wait and retry
            if attempt == RETRIES - 1:
                raise
            time.sleep(RETRY_WAIT * (attempt + 1))
    raise AssertionError("unreachable")


def the_log(bench: Bench, cell: str, seed: int) -> list:
    if cell == "none":
        return []
    full = [bench.by_id[t.ticket.ticket_id] for t in load_traces(bench.corpus, 1000, seed)]
    full = [i for i in full if i.actions]
    if cell == "200":  # draw 0 of source_worth.py
        random.Random(1000 * seed).shuffle(full)
        return full[:200]
    if cell == "half":
        order, _ = registry.logging_order("abcd", bench.settings, seed)
        logged = set(order[: round(0.5 * len(order))])
        return [i for i in full if i.intent in logged]
    return full


def methods(bench, vectors, items, *, cell: str, seed: int, split: str) -> dict[str, list[Offer]]:
    base = f"abcd-guided-n200-s{seed}"
    log = the_log(bench, cell, seed)
    skills = Skills(bench, base, log, items)
    if not log:
        return {"skills": skills.offers(0)}
    found = {"skills + log": skills.offers(TOPS[-1])}
    found["mined"] = mined(bench, vectors, log, items, k=len(skills.walks), seed=seed)
    p = round(statistics.mean(len(paths) for _, paths in found["skills + log"]))
    queries = vectors.requests[split][: len(items)]
    found["retrieved"] = retrieved(queries, vectors, log, min(MAX_RETRIEVED, p))
    if cell == "1000":
        after = Skills(bench, f"abcd-guided-repair-n200-s{seed}", log, items)
        top = max(m for m in TOPS if skills.size(m) <= after.size() + SLACK)
        found["repaired"] = after.offers(0)
        found["attached, equal size"] = skills.offers(top)
    return found


def logged_only(bench, items, *, cell: str, seed: int) -> dict[str, list[Offer]]:
    skills = Skills(bench, f"abcd-guided-n200-s{seed}", the_log(bench, cell, seed), items)
    return {"logged paths of the skills": skills.logged_only()}


def shuffled(offers: list[Offer], items, seed: int) -> list[Offer]:
    """The same paths in random order, under one heading for every method."""
    found = []
    for item, (_, paths) in zip(items, offers, strict=True):
        order = list(paths)
        random.Random(f"{seed}-{item.ticket.ticket_id}").shuffle(order)
        found.append((NEUTRAL, order))
    return found


def run(args) -> None:
    runs = SHUFFLED if args.shuffled else LOGGED_ONLY if args.logged_only else RUNS
    bench = Bench()
    vectors = Vectors(bench)
    items = bench.splits[args.split][: args.limit]
    teacher = build_teacher(Settings().model_copy(update={"teacher_model": READER}))
    runs.mkdir(parents=True, exist_ok=True)
    for cell in args.cells.split(","):
        for seed in map(int, args.seeds.split(",")):
            out = runs / f"{args.split}-{cell}-s{seed}.json"
            if out.exists():
                continue
            result = {}
            where = {"cell": cell, "seed": seed}
            if args.logged_only:
                found = logged_only(bench, items, **where)
            else:
                found = methods(bench, vectors, items, split=args.split, **where)
            for name, offers in found.items():
                shown = shuffled(offers, items, seed) if args.shuffled else offers
                start = time.time()
                jobs = [
                    lambda i=i, o=o: ask(teacher, i, o) for i, o in zip(items, shown, strict=True)
                ]
                rows = _parallel(jobs, args.workers)
                result[name] = [
                    r | {"id": i.ticket.ticket_id, "intent": i.intent}
                    for r, i in zip(rows, items, strict=True)
                ]
                asked = sum(r["listed"] for r in rows)
                print(
                    f"{cell} s{seed} {name}: {sum(r['exact'] for r in rows) / len(rows):.3f} of "
                    f"{asked / len(rows):.3f} listed, "
                    f"{statistics.mean(r['offered'] for r in rows):.1f} paths, "
                    f"{(time.time() - start) / max(asked, 1):.2f} s per call",
                    flush=True,
                )
            out.write_text(json.dumps(result))


def logged_similarity(bench: Bench, vectors: Vectors, *, cell: str, seed: int, split: str):
    """The cosine of each evaluation request to its nearest logged one."""
    log = the_log(bench, cell, seed)
    return (vectors.requests[split] @ vectors.log(log).T).max(axis=1)


def report(split: str, runs: Path = RUNS) -> None:
    """Per cell and method: mean over the seeds of exact, listed (the any-path score) and paths;
    and the lead of skills + log over each other method, on the same conversations."""
    out: dict = {"means": {}, "leads": {}}
    settings = Settings()
    bench = Bench()
    vectors = Vectors(bench)
    for cell in CELLS:
        rows = defaultdict(lambda: defaultdict(list))
        for path in sorted(runs.glob(f"{split}-{cell}-s*.json")):
            seed = int(path.stem.rsplit("s", 1)[1])
            order, _ = registry.logging_order("abcd", settings, seed)
            logged = set(order[: round(0.5 * len(order))])
            answers = json.loads(path.read_text())
            if cell != "none":
                near = logged_similarity(bench, vectors, cell=cell, seed=seed, split=split)
                both = zip(answers["mined"], answers["skills + log"], near, strict=False)
                answers["selector"] = [m if x >= TAU else a for m, a, x in both]
            for name, found in answers.items():
                parts = {"": found}
                if cell == "half":
                    parts[", logged types"] = [r for r in found if r["intent"] in logged]
                    parts[", unlogged types"] = [r for r in found if r["intent"] not in logged]
                for part, rs in parts.items():
                    for key in ("exact", "listed", "offered"):
                        rows[f"{name}{part}"][key].append(statistics.mean(r[key] for r in rs))
        for name, d in rows.items():
            out["means"][f"{cell}: {name}"] = {k: statistics.mean(v) for k, v in d.items()} | {
                "seeds": len(d["exact"]),
                "picked when listed": statistics.mean(d["exact"]) / statistics.mean(d["listed"]),
            }
        pairs = [
            ("skills + log" + part, other + part)
            for other in ("mined", "retrieved")
            for part in ("", ", logged types", ", unlogged types")
        ] + [
            ("repaired", "attached, equal size"),
            ("repaired", "skills + log"),
            ("selector", "mined"),
            ("selector", "retrieved"),
            ("selector", "skills + log"),
        ]
        for a, b in pairs:
            if a in rows and b in rows and len(rows[a]["exact"]) > 1:
                for key in ("exact", "listed"):
                    out["leads"][f"{cell}: {a} - {b}, {key}"] = interval(
                        [x - y for x, y in zip(rows[a][key], rows[b][key], strict=True)]
                    )
    none = {
        int(p.stem.rsplit("s", 1)[1]): statistics.mean(
            r["exact"] for r in json.loads(p.read_text())["skills"]
        )
        for p in runs.glob(f"{split}-none-s*.json")
    }
    for cell in CELLS[1:]:
        gains = [
            statistics.mean(r["exact"] for r in json.loads(p.read_text())["skills + log"])
            - none[int(p.stem.rsplit("s", 1)[1])]
            for p in sorted(runs.glob(f"{split}-{cell}-s*.json"))
            if int(p.stem.rsplit("s", 1)[1]) in none
        ]
        if len(gains) > 1:
            out["leads"][f"{cell}: skills + log - skills, exact"] = interval(gains)
        for name in ("mined", "retrieved"):
            lags = [
                none[int(p.stem.rsplit("s", 1)[1])]
                - statistics.mean(r["exact"] for r in json.loads(p.read_text())[name])
                for p in sorted(runs.glob(f"{split}-{cell}-s*.json"))
                if int(p.stem.rsplit("s", 1)[1]) in none
            ]
            if len(lags) > 1:
                out["leads"][f"{cell}: skills without a log - {name}, exact"] = interval(lags)
    family = {
        k: d["p"] for k, d in out["leads"].items() if k.endswith("exact") and "selector" not in k
    }
    for k, p in holm(family).items():
        out["leads"][k]["p_holm"] = p
    for name, d in out["means"].items():
        print(f"  {name:45s}" + "  ".join(f"{k} {v:.3f}" for k, v in d.items()))
    for name, d in out["leads"].items():
        print(show(name, d) + (f" holm={d['p_holm']:.4f}" if "p_holm" in d else ""))
    (OUT / f"{runs.name.replace('-', '_')}.json").write_text(json.dumps(out, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--cells", default=",".join(CELLS))
    parser.add_argument("--seeds", default="0,1,2,3,4,5")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--shuffled", action="store_true")
    parser.add_argument("--logged-only", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report(args.split, SHUFFLED if args.shuffled else RUNS)
    else:
        run(args)


if __name__ == "__main__":
    main()

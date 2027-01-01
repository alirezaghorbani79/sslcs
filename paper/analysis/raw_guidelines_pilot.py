"""Pilot, dev only: a reader of the raw guidelines against the reader of the skills.

    SSLCS_EXECUTOR_REASONING_EFFORT=low .venv/bin/python paper/analysis/raw_guidelines_pilot.py
    .venv/bin/python paper/analysis/raw_guidelines_pilot.py --report

The reader of ``attached_reader.py`` (gpt-oss-20b) on the first 100 dev conversations, with the
library abcd-guided-n200-s0 and its log of 200 conversations. It writes the action sequence freely
from the guideline of the routed (or the true) request type, from five similar logged
conversations, or from both; or it chooses a path of the skills, without and with the log. The
report compares the methods with exact McNemar tests, which are not corrected.

Writes runs/raw-guidelines-pilot/raw-<method>.json, and with --report
paper/analysis/out/raw_guidelines_pilot.json.
"""

import argparse
import json
import statistics
import time
from functools import partial
from pathlib import Path

import numpy as np
from attached_reader import READER, TOPS, Skills, ask, the_log
from documented_log_baseline import guideline_texts
from shared import OUT, Bench
from source_worth import Vectors

from sslcs.adapters.datasets import abcd, registry
from sslcs.application.routing import Router, RoutingUnit
from sslcs.application.teacher import Teacher, TeacherOutputError
from sslcs.config import Settings
from sslcs.eval.data import tickets
from sslcs.eval.paired import mcnemar
from sslcs.ports.llm import TeacherCallError, TeacherRequest
from sslcs.routing_setups import V2_EMBED
from sslcs.wiring import build_teacher
from sslcs.workflow import (
    GUIDELINES_SYSTEM,
    RETRIES,
    ActionList,
    _parallel,
    without_actions,
)

PILOT_RUNS = Path("runs/raw-guidelines-pilot")
SPLIT, LIMIT, SIMILAR = "dev", 100, 5
BOTH = "raw guideline + 5 similar"
METHODS = (
    "raw guideline, routed",
    "raw guideline, true type",
    BOTH,
    "similar only (5)",
    "skills alone",
    "skills + log 200",
)


def saved(method: str) -> Path:
    return PILOT_RUNS / f"raw-{method.replace(' ', '_')}.json"


def full_guidelines(folder: Path) -> dict[str, str]:
    """The whole guideline of each request type, every step with the button it asks for."""
    raw = json.loads((folder / "guidelines.json").read_text())
    ontology = json.loads((folder / "ontology.json").read_text())
    full = {}
    for (flow, subflow), intent in abcd.guideline_intents(raw, ontology).items():
        entry = raw[flow]["subflows"][subflow]
        steps = [
            f"{n}. [{a['button']}] {a['text']}"
            + "".join("\n   - " + sub for sub in a.get("subtext", []))
            for n, a in enumerate(entry.get("actions", []), 1)
        ]
        head = f"{subflow}\n" + "\n".join(entry.get("instructions", []))
        full[intent] = head + "\n" + "\n".join(steps)
    return full


def write_freely(teacher: Teacher, system: str, item, guideline: str, examples: str = "") -> dict:
    request = TeacherRequest(
        task="raw_guidelines",
        system=system,
        prompt=f"Guidelines for this kind of request:\n{guideline}\n{examples}\n\n"
        f"Conversation:\n{without_actions(item.dialogue)}",
    )
    for _ in range(RETRIES):
        try:
            answer = teacher.generate(request, ActionList).value
            return {"exact": tuple(answer.actions) == item.actions}
        except TeacherOutputError:
            return {"exact": False, "bad": True}
        except TeacherCallError:  # a busy service: wait and retry
            time.sleep(10)
    raise RuntimeError("the reader did not answer")


def run(workers: int) -> None:
    bench = Bench()
    vectors = Vectors(bench)
    items = bench.splits[SPLIT][:LIMIT]
    settings = Settings().model_copy(update={"teacher_model": READER})
    teacher = build_teacher(settings)
    tools = registry.tool_catalog("abcd", bench.settings).tools
    system = GUIDELINES_SYSTEM + "\n\nButtons:\n"
    system += "\n".join(f"- {t.name}: {t.description}" for t in tools)

    full = full_guidelines(registry.data_dir("abcd", bench.settings))
    units = [
        RoutingUnit(unit_id=i, texts=(i.replace("_", " "), *texts))
        for i, texts in guideline_texts()["guideline"].items()
    ]
    routed = Router(units, bench.embedder, V2_EMBED.router).route(tickets(items))
    routes = [r.top.unit_id if r.top else "" for r in routed]
    right = statistics.mean(r == i.intent for r, i in zip(routes, items, strict=True))
    print(f"routed to the true type: {right:.2f}", flush=True)

    log = the_log(bench, "200", 0)
    nearest = np.argsort(-(vectors.requests[SPLIT][:LIMIT] @ vectors.log(log).T), axis=1)
    examples = [
        "\nWhat agents clicked in recorded conversations with similar requests:\n"
        + "\n".join(f'- "{log[j].ticket.text}": ' + " -> ".join(log[j].actions) for j in row)
        for row in nearest[:, :SIMILAR]
    ]
    skills = {
        cell: Skills(bench, "abcd-guided-n200-s0", the_log(bench, cell, 0), items)
        for cell in ("none", "200")
    }
    free = partial(write_freely, teacher, system)
    choose = partial(ask, teacher)
    jobs = {
        METHODS[0]: [partial(free, i, full[r]) for i, r in zip(items, routes, strict=True)],
        METHODS[1]: [partial(free, i, full.get(i.intent, "")) for i in items],
        METHODS[2]: [
            partial(free, i, full[r], e) for i, r, e in zip(items, routes, examples, strict=True)
        ],
        METHODS[3]: [partial(free, i, "(none)", e) for i, e in zip(items, examples, strict=True)],
        METHODS[4]: [
            partial(choose, i, o) for i, o in zip(items, skills["none"].offers(0), strict=True)
        ],
        METHODS[5]: [
            partial(choose, i, o)
            for i, o in zip(items, skills["200"].offers(TOPS[-1]), strict=True)
        ],
    }
    PILOT_RUNS.mkdir(parents=True, exist_ok=True)
    for method, calls in jobs.items():
        if saved(method).exists():
            continue
        answers = _parallel(calls, workers)
        saved(method).write_text(json.dumps(answers))
        print(f"{method:28s} {statistics.mean(a['exact'] for a in answers):.2f}", flush=True)


def report() -> None:
    hits = {
        m: {n: bool(a["exact"]) for n, a in enumerate(json.loads(saved(m).read_text()))}
        for m in METHODS
    }
    out: dict = {"exact": {m: statistics.mean(h.values()) for m, h in hits.items()}, "tests": {}}
    for first, second in ((BOTH, "skills + log 200"), (METHODS[0], "skills alone")):
        out["tests"][f"{first} - {second}"] = mcnemar(hits[first], hits[second]).model_dump()
    (OUT / "raw_guidelines_pilot.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report()
    else:
        run(args.workers)


if __name__ == "__main__":
    main()

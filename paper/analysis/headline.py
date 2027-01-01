"""The test-split rows of the table that sets repair against its alternatives which no other script
gives: action insertion with the routing fix, and half of the procedures removed. No teacher calls.

    .venv/bin/python paper/analysis/headline.py

Writes paper/analysis/out/headline.json (fractions; seed-level 95% t-intervals).
"""

import json
import statistics

from model_repair import repaired
from shared import MEASURES, OUT, RUNS, TEACHERS, Bench, Run, interval, saved, score, show

from sslcs.adapters.datasets import registry
from sslcs.application.induction.trace_repair import supported_groups
from sslcs.eval.procedure_match import SkillGraph
from sslcs.procedures import HANDOFF
from sslcs.reroute import load_library
from sslcs.trace_repair import Kind, move_evidence


def insertion(bench: Bench, name: str, split: str) -> tuple[float, float]:
    """Action insertion for every supported deviation, with the routing fix."""
    run = Run(bench, name)
    actions = {t.ticket.ticket_id: t.actions for t in run.traces}
    graphs = {sid: SkillGraph(k, handoff=HANDOFF) for sid, k in run.skills.items()}
    for sid, groups in supported_groups(run.verdicts, min_traces=3, min_share=0.2).items():
        graphs[sid], _ = repaired(run.skills[sid], groups, actions)
    moved = dict(run.skills)
    for v in run.verdicts:
        if v.kind is Kind.ROUTING:
            move_evidence(moved, v.trace_id, v.target)
    return run.score(moved, graphs, split)


def on_removed(bench: Bench, name: str, seed: int, split: str) -> tuple[float, float]:
    """The saved routes of a run, scored on the conversations of the removed procedures."""
    removed = registry.held_out_intents("abcd", bench.settings, 0.5, seed)
    items = [i for i in bench.splits[split] if i.intent in removed]
    suffix = "" if split == "dev" else "@test"
    tasks = json.loads((RUNS / name / f"procedures-v2-embed{suffix}.json").read_text())["tasks"]
    routed = {t["task_id"]: (t["routed"] or [""])[0] for t in tasks}
    graphs = {
        str(s.skill_id): SkillGraph(s, handoff=HANDOFF) for s in load_library(RUNS / name).active()
    }
    return score([routed[i.ticket.ticket_id] for i in items], graphs, items)


def main() -> None:
    bench = Bench()
    result: dict = {"means": {}, "contrasts": {}}

    def compare(name: str, a: list, b: list) -> None:
        for j, m in enumerate(MEASURES):
            result["contrasts"][f"{name}, {m}"] = interval(
                [x[j] - y[j] for x, y in zip(a, b, strict=True)]
            )

    for split in ("dev", "test"):
        for teacher, (prefix, seeds) in TEACHERS.items():
            full = [saved(f"abcd-{prefix}place-real-repair-n200-s{s}", split) for s in seeds]
            plain = [insertion(bench, f"abcd-{prefix}place-real-n200-s{s}", split) for s in seeds]
            result["means"][f"{split}, {teacher}, action insertion + routing fix"] = plain
            compare(
                f"{split}, {teacher}: full repair - action insertion + routing fix", full, plain
            )
            runs = {
                "half removed, repaired": "guidelines-h50-repair",
                "half removed": "guidelines-h50",
                "full guidelines": "guidelines",
            }
            rows = {
                k: [on_removed(bench, f"abcd-{prefix}{r}-n200-s{s}", s, split) for s in (0, 1, 2)]
                for k, r in runs.items()
            }
            for k, v in rows.items():
                result["means"][f"{split}, {teacher}, removed procedures, {k}"] = v
            for k in ("half removed", "full guidelines"):
                compare(
                    f"{split}, {teacher}, removed: half removed, repaired - {k}",
                    rows["half removed, repaired"],
                    rows[k],
                )
    result["means"]["test, Sonnet, guidelines only, seeds 0-2"] = [
        saved(f"abcd-guidelines-n200-s{s}", "test") for s in (0, 1, 2)
    ]
    (OUT / "headline.json").write_text(json.dumps(result, indent=2))
    for k, v in result["means"].items():
        print(k, [round(statistics.mean(x[j] for x in v), 3) for j in (0, 1)])
    for k, d in result["contrasts"].items():
        print(show(k, d))


if __name__ == "__main__":
    main()

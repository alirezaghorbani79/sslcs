"""Is the routing fix more than extra routing text? Controls with the same messages, no labels.

    .venv/bin/python paper/analysis/routing_control.py

The routing fix moves a logged message to the skill that reproduces its recorded actions. Two
controls add logged messages to the unrepaired library without reading any action, each to the
skill the unrepaired router already sends it to: all 1,000 of them, or only the messages the
routing fix moves (the same number of texts). No skill is revised and no model is called.
Three guideline-based libraries, both teachers, dev and test.

Writes paper/analysis/out/routing_control.json.
"""

import json
import statistics

from shared import LIBRARIES, MEASURES, OUT, TEACHERS, Bench, Run, interval, saved, show

from sslcs.application.induction.trace_repair import graphs_of
from sslcs.trace_repair import Kind, move_evidence

CONTRASTS = (
    ("all messages, self-routed", "none"),
    ("same messages, self-routed", "none"),
    ("routing fix", "none"),
    ("routing fix", "all messages, self-routed"),
    ("routing fix", "same messages, self-routed"),
    ("full repair", "none"),
    ("full repair", "routing fix"),
    ("full repair", "all messages, self-routed"),
)


def main() -> None:
    bench = Bench()
    result: dict = {}
    for teacher, (prefix, seeds) in TEACHERS.items():
        for label, base in LIBRARIES.items():
            rows: dict[str, dict[str, list]] = {"dev": {}, "test": {}}
            moved_counts = []
            for s in seeds:
                name = f"abcd-{prefix}{base}-n200-s{s}"
                run = Run(bench, name)
                graphs = graphs_of(list(run.skills.values()))
                variants = {
                    k: dict(run.skills)
                    for k in (
                        "all messages, self-routed",
                        "same messages, self-routed",
                        "routing fix",
                    )
                }
                moved = 0
                for v in run.verdicts:
                    if v.routed:
                        move_evidence(variants["all messages, self-routed"], v.trace_id, v.routed)
                    if v.kind is Kind.ROUTING:
                        moved += 1
                        move_evidence(variants["routing fix"], v.trace_id, v.target)
                        if v.routed:
                            move_evidence(
                                variants["same messages, self-routed"], v.trace_id, v.routed
                            )
                moved_counts.append(moved)
                for split, table in rows.items():
                    table.setdefault("none", []).append(saved(name, split))
                    full = f"abcd-{prefix}{base}-repair-n200-s{s}"
                    table.setdefault("full repair", []).append(saved(full, split))
                    for k, skills in variants.items():
                        table.setdefault(k, []).append(run.score(skills, graphs, split))
                print(teacher, label, s, moved, {k: v[-1] for k, v in rows["dev"].items()})
            for split, table in rows.items():
                result[f"{teacher}, {label}, {split}"] = {
                    "messages moved": moved_counts,
                    "means": {
                        k: [statistics.mean(x[j] for x in v) for j in (0, 1)]
                        for k, v in table.items()
                    },
                    "contrasts": {
                        f"{a} - {b}, {m}": interval(
                            [x[j] - y[j] for x, y in zip(table[a], table[b], strict=True)]
                        )
                        for a, b in CONTRASTS
                        for j, m in enumerate(MEASURES)
                    },
                }
    (OUT / "routing_control.json").write_text(json.dumps(result, indent=2))
    for k, r in result.items():
        print("==", k, "moved", r["messages moved"])
        for n, (c, e) in r["means"].items():
            print(f"  {n:30s} {c:.3f} / {e:.3f}")
        for n, d in r["contrasts"].items():
            print(show(n, d))


if __name__ == "__main__":
    main()

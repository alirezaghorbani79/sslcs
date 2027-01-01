"""Do accepted revisions put another request type's procedure into a skill, and does undoing help?

    .venv/bin/python paper/analysis/contamination.py

A deviation group is *foreign* if most of its conversations have a request type other than the
skill's own (the most frequent gold type of the dev requests routed to the unrepaired skill). For
each accepted revision with foreign support we also ask whether some other skill of the library
owns that type. Three rules then undo accepted revisions (the unrepaired skill returns; the routing
fix stays):

- labels: most supporting conversations are foreign;
- labels, owned: the same, but only if another skill owns their type;
- routes (label-free): the router sent most supporting conversations to another skill.

Per variant: complete and exact on dev and test, and the mean number of paths per skill, which is
what a one-path reader has to choose from.

Writes paper/analysis/out/contamination.json.
"""

import json
import statistics
from collections import Counter

from shared import LIBRARIES, MEASURES, OUT, RUNS, TEACHERS, Bench, Run, interval, saved, show

from sslcs.application.induction.trace_repair import graphs_of
from sslcs.reroute import load_library
from sslcs.trace_repair import Kind, move_evidence

RULES = ("labels", "labels, owned", "routes")


def main() -> None:  # noqa: PLR0915
    bench = Bench()
    intent = {i.ticket.ticket_id: i.intent for i in bench.corpus.items}
    result: dict = {}
    for teacher, (prefix, seeds) in TEACHERS.items():
        for label, base in LIBRARIES.items():
            counts: Counter[str] = Counter()
            scores: dict[str, dict[str, list]] = {"dev": {}, "test": {}}
            paths: dict[str, list[float]] = {}
            for s in seeds:
                name = f"abcd-{prefix}{base}-n200-s{s}"
                run = Run(bench, name)
                repaired_name = f"abcd-{prefix}{base}-repair-n200-s{s}"
                repaired = {str(k.skill_id): k for k in load_library(RUNS / repaired_name).active()}
                fixed = dict(run.skills)
                routed_to = {}
                for v in run.verdicts:
                    routed_to[v.trace_id] = v.routed
                    if v.kind is Kind.ROUTING:
                        move_evidence(fixed, v.trace_id, v.target)
                own_counts: dict[str, Counter] = {}
                for task in json.loads((RUNS / name / "procedures-v2-embed.json").read_text())[
                    "tasks"
                ]:
                    for skill in task["routed"][:1]:
                        own_counts.setdefault(skill, Counter())[intent[task["task_id"]]] += 1
                own = {k: c.most_common(1)[0][0] for k, c in own_counts.items()}
                owned = set(own.values())
                report = json.loads((RUNS / repaired_name / "repair.json").read_text())
                undo: dict[str, set[str]] = {r: set() for r in RULES}
                for outcome in report["outcomes"]:
                    if not outcome["accepted"]:
                        continue
                    sid = outcome["skill_id"]
                    shown = set(outcome["shown"])
                    groups = [g for g in report["groups"].get(sid, []) if shown & set(g["traces"])]
                    support = [t for g in groups for t in g["traces"]]
                    foreign = [t for t in support if intent[t] != own.get(sid)]
                    counts["revisions"] += 1
                    for g in groups:
                        kind = Counter(intent[t] for t in g["traces"]).most_common(1)[0][0]
                        counts["groups"] += 1
                        if kind != own.get(sid):
                            counts["foreign groups"] += 1
                            counts["foreign groups whose type another skill owns"] += kind in owned
                    if len(foreign) > len(support) / 2:
                        undo["labels"].add(sid)
                        kind = Counter(intent[t] for t in foreign).most_common(1)[0][0]
                        if kind in owned:
                            undo["labels, owned"].add(sid)
                    if sum(routed_to[t] != sid for t in support) > len(support) / 2:
                        undo["routes"].add(sid)
                for r, ids in undo.items():
                    counts[f"undone by {r}"] += len(ids)
                variants = {
                    r: {k: fixed[k] if k in ids else v for k, v in repaired.items()}
                    for r, ids in undo.items()
                }
                for k, skills in {"none": run.skills, "full repair": repaired, **variants}.items():
                    graphs = graphs_of(list(skills.values()))
                    paths.setdefault(k, []).append(
                        statistics.mean(len(g.walks(limit=1000)) for g in graphs.values())
                    )
                    for split in ("dev", "test"):
                        value = (
                            run.score(skills, graphs, split)
                            if k in RULES
                            else saved(repaired_name if k == "full repair" else name, split)
                        )
                        scores[split].setdefault(k, []).append(value)
            result[f"{teacher}, {label}"] = {
                "counts": dict(counts),
                "paths per skill": {k: statistics.mean(v) for k, v in paths.items()},
                "means": {
                    split: {
                        k: [statistics.mean(x[j] for x in v) for j in (0, 1)]
                        for k, v in table.items()
                    }
                    for split, table in scores.items()
                },
                "contrasts": {
                    f"{split}, {r} - full repair, {m}": interval(
                        [x[j] - y[j] for x, y in zip(table[r], table["full repair"], strict=True)]
                    )
                    for split, table in scores.items()
                    for r in RULES
                    for j, m in enumerate(MEASURES)
                },
            }
    (OUT / "contamination.json").write_text(json.dumps(result, indent=2))
    for k, r in result.items():
        print("==", k, r["counts"])
        print("   paths", {a: round(b, 1) for a, b in r["paths per skill"].items()})
        for split, m in r["means"].items():
            print("  ", split, {a: f"{c:.3f}/{e:.3f}" for a, (c, e) in m.items()})
        for n, d in r["contrasts"].items():
            print(show(n, d))


if __name__ == "__main__":
    main()

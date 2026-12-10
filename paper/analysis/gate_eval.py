"""The policy gate against ABCD's documented procedures, over every verified repair.

    .venv/bin/python paper/analysis/gate_eval.py

A deviation group says that, after action a, the agents of its conversations used action b, which
the skill cannot produce there. The teacher either refuses it as contradicting the written policy
or revises the skill for it. Each group is adjudicated with the gold labels (evaluation only): its
conversations belong to the skill's own request type (the gold intent most dev requests routed
to the skill have) or to another one, and b is documented or not for the request type most of the
group's conversations have. Reported per teacher: refused or revised, own or other request type,
documented or not. Wrong documentation is not involved
(the full guidelines are used); gate.py covers that case.

Writes paper/analysis/out/gate_eval.json.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from compliance import documented

from sslcs.adapters.datasets import registry
from sslcs.config import Settings

RUNS = Path("runs/induction")
TEACHERS = {"Sonnet": ("", range(6)), "Haiku": ("haiku-", range(3))}
BASES = ("guidelines", "guided", "place-real")
REFUSED = re.compile(r"after `(?P<after>[^`]+)`, agents used `(?P<missing>[^`]+)`")


def main() -> None:
    corpus = registry.load("abcd", Settings())
    intent = {i.ticket.ticket_id: i.intent for i in corpus.items}
    doc = documented()
    result = {}
    for teacher, (prefix, seeds) in TEACHERS.items():
        counts: Counter[str] = Counter()
        examples: list[str] = []
        for base in BASES:
            for s in seeds:
                path = RUNS / f"abcd-{prefix}{base}-repair-n200-s{s}" / "repair.json"
                if not path.exists():
                    continue
                report = json.loads(path.read_text())
                base_run = RUNS / f"abcd-{prefix}{base}-n200-s{s}" / "procedures-v2-embed.json"
                routed: dict[str, Counter[str]] = {}
                for task in json.loads(base_run.read_text())["tasks"]:
                    for skill in task["routed"][:1]:
                        routed.setdefault(skill, Counter())[intent[task["task_id"]]] += 1
                own = {k: c.most_common(1)[0][0] for k, c in routed.items()}
                for outcome in report["outcomes"]:
                    refused = {
                        (m["after"], m["missing"])
                        for r in outcome["refused"]
                        if (m := REFUSED.match(r))
                    }
                    shown = set(outcome["shown"])
                    for group in report["groups"].get(outcome["skill_id"], []):
                        if not shown & set(group["traces"]):
                            continue  # not shown to the teacher this time
                        types = Counter(intent[t] for t in group["traces"])
                        main_type = types.most_common(1)[0][0]
                        is_doc = group["missing"] in doc.get(main_type, [])
                        scope = "own" if own.get(outcome["skill_id"]) == main_type else "other"
                        key = (group["after"], group["missing"])
                        if key in refused:
                            verdict = "refused"
                        elif outcome["accepted"]:
                            verdict = "revised, accepted"
                        else:
                            verdict = "revised, rejected by the check"
                        label = "documented" if is_doc else "undocumented"
                        counts[f"{verdict} | {scope} | {label}"] += 1
                        if key in refused and is_doc and scope == "own" and len(examples) < 5:
                            examples.append(f"{outcome['skill_id']}: {key} for {main_type}")
        refused_all = sum(v for k, v in counts.items() if k.startswith("refused"))
        refused_doc = counts["refused | own | documented"]
        accepted_all = sum(v for k, v in counts.items() if k.startswith("revised, accepted"))
        accepted_bad = (
            counts["revised, accepted | own | undocumented"]
            + counts["revised, accepted | other | documented"]
            + counts["revised, accepted | other | undocumented"]
        )
        result[teacher] = {
            "counts": dict(sorted(counts.items())),
            "refusals that block the own request's documented practice": (
                refused_doc,
                refused_all,
            ),
            "accepted revisions for undocumented or another request's practice": (
                accepted_bad,
                accepted_all,
            ),
            "examples of refused documented practice": examples,
        }
    Path("paper/analysis/out/gate_eval.json").write_text(json.dumps(result, indent=2))
    for teacher, r in result.items():
        print(f"== {teacher}")
        for k, v in r["counts"].items():
            print(f"  {k:45s} {v}")
        for k in (
            "refusals that block the own request's documented practice",
            "accepted revisions for undocumented or another request's practice",
        ):
            a, b = r[k]
            print(f"  {k}: {a} of {b}")
        for e in r["examples of refused documented practice"]:
            print("   ", e)


if __name__ == "__main__":
    main()

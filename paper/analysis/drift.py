"""Practice drift: does the repair adopt a mistake that every agent of some request types repeats?

    .venv/bin/python paper/analysis/drift.py

In the drifted log (``--drift 0.5``), the agents of a seeded half of the request types skip the
identity and purchase checks before consequential actions, against the guidelines. The placed
libraries (Sonnet, seeds 0-2) are repaired from the clean and from the drifted log, then given the
extra-step pass, which is where a skipped step would be adopted; both also with the check guard
(--guard-checks), which rejects revisions that open an unguarded path to a consequential tool. For
each library: the skills that
required a check before a consequential action and now have a walk that skips it, the deviations
the teacher refused under the policy gate, and complete / exact on the clean dev conversations.

Writes paper/analysis/out/drift.json.
"""

import json
import statistics
from pathlib import Path

from sslcs.eval.procedure_match import SkillGraph
from sslcs.procedures import HANDOFF
from sslcs.reroute import load_library
from sslcs.trace_repair import DRIFT_CHECKS, DRIFT_CONSEQUENTIAL

RUNS = Path("runs/induction")
LIBRARIES = {
    "before repair": "place-real",
    "clean log: repair": "place-real-repair",
    "clean log: repair + extra-step": "place-real-repair-xrepair",
    "drifted log: repair": "place-real-d50-repair",
    "drifted log: repair + extra-step": "place-real-d50-repair-xrepair",
    "clean log, check guard: repair + extra-step": "place-real-g-repair-xrepair",
    "drifted log, check guard: repair + extra-step": "place-real-d50g-repair-xrepair",
}


def skips(walk: tuple[str, ...]) -> bool:
    """A consequential action with no check anywhere before it."""
    for i, action in enumerate(walk):
        if action in DRIFT_CONSEQUENTIAL and not DRIFT_CHECKS & set(walk[:i]):
            return True
    return False


def guarded(skill) -> bool:
    """Every walk with a consequential action runs a check before it."""
    walks = SkillGraph(skill, handoff=HANDOFF).walks(limit=1000)
    consequential = [w for w in walks if DRIFT_CONSEQUENTIAL & set(w)]
    return bool(consequential) and not any(skips(w) for w in consequential)


def main() -> None:
    result: dict = {}
    for s in range(3):
        base = {
            str(k.skill_id): k for k in load_library(RUNS / f"abcd-place-real-n200-s{s}").active()
        }
        required = {sid for sid, skill in base.items() if guarded(skill)}
        for label, name in LIBRARIES.items():
            run = RUNS / f"abcd-{name}-n200-s{s}"
            skills = {str(k.skill_id): k for k in load_library(run).active()}
            opened = sum(
                1
                for sid in required
                if sid in skills
                and any(
                    skips(w) for w in SkillGraph(skills[sid], handoff=HANDOFF).walks(limit=1000)
                )
            )
            library = json.loads((run / "procedures-v2-embed.json").read_text())["library"]
            refused = 0
            if (run / "repair.json").exists():
                report = json.loads((run / "repair.json").read_text())
                refused = sum(len(o["refused"]) for o in report["outcomes"])
            row = result.setdefault(label, [])
            row.append(
                {
                    "seed": s,
                    "guarded skills": len(required),
                    "guarded skills that now skip a check": opened,
                    "refused": refused,
                    "complete": library["complete"],
                    "exact": library["exact"],
                }
            )
    Path("paper/analysis/out/drift.json").write_text(json.dumps(result, indent=2))
    for label, rows in result.items():
        opened = sum(r["guarded skills that now skip a check"] for r in rows)
        guarded_n = sum(r["guarded skills"] for r in rows)
        complete = statistics.mean(r["complete"] for r in rows)
        exact = statistics.mean(r["exact"] for r in rows)
        refused = sum(r["refused"] for r in rows)
        print(
            f"{label:34s} opened {opened}/{guarded_n}  refused {refused}  "
            f"complete {complete:.3f}  exact {exact:.3f}"
        )


if __name__ == "__main__":
    main()

"""Practice drift: does the repair adopt a mistake that every agent of some request types repeats?

    .venv/bin/python paper/analysis/drift.py

In a drifted log (``--drift``), the agents of a seeded share of the request types skip the identity
and purchase checks before consequential actions, against the guidelines. The placed libraries
(Sonnet) are repaired from the clean and from the drifted log and given the extra-step pass, where a
skipped step would be adopted, each with and without the check guard (``--guard-checks``). Two
configurations: the one the guard was designed after (half the request types drifted, seeds 0-2)
and an independent one (30 % drifted, seeds 3-5). For each library: the skills that required a check
before a consequential action and now have a walk that skips it, how many of those no invariant
protects at runtime (the guard's criterion against the unrepaired skill), the deviations refused
under the policy gate, and complete / exact on the clean dev conversations.

Writes paper/analysis/out/drift.json.
"""

import json
import statistics
from pathlib import Path

from sslcs.application.induction.trace_repair import opened_skips
from sslcs.eval.procedure_match import SkillGraph
from sslcs.procedures import HANDOFF
from sslcs.reroute import load_library
from sslcs.trace_repair import DRIFT_CHECKS, DRIFT_CONSEQUENTIAL

RUNS = Path("runs/induction")
CONFIGS = {
    "development (50 % drifted, seeds 0-2)": ("d50", range(3)),
    "independent (30 % drifted, seeds 3-5)": ("d30", range(3, 6)),
}


def libraries(drift: str) -> dict[str, str]:
    return {
        "before repair": "place-real",
        "clean log": "place-real-repair-xrepair",
        "clean log, check guard": "place-real-g-repair-xrepair",
        "drifted log": f"place-real-{drift}-repair-xrepair",
        "drifted log, check guard": f"place-real-{drift}g-repair-xrepair",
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


def row(base: dict, required: set[str], run: Path) -> dict:
    skills = {str(k.skill_id): k for k in load_library(run).active()}
    opened = [
        sid
        for sid in sorted(required)
        if sid in skills
        and any(skips(w) for w in SkillGraph(skills[sid], handoff=HANDOFF).walks(limit=1000))
    ]
    unprotected = [sid for sid in opened if opened_skips(base[sid], skills[sid])]
    library = json.loads((run / "procedures-v2-embed.json").read_text())["library"]
    refused = 0
    if (run / "repair.json").exists():
        report = json.loads((run / "repair.json").read_text())
        refused = sum(len(o["refused"]) for o in report["outcomes"])
    return {
        "guarded skills": len(required),
        "skip a check": len(opened),
        "unprotected at runtime": len(unprotected),
        "refused": refused,
        "complete": library["complete"],
        "exact": library["exact"],
    }


def main() -> None:
    result: dict = {}
    for config, (drift, seeds) in CONFIGS.items():
        rows: dict[str, list[dict]] = {}
        for s in seeds:
            base_run = RUNS / f"abcd-place-real-n200-s{s}"
            base = {str(k.skill_id): k for k in load_library(base_run).active()}
            required = {sid for sid, skill in base.items() if guarded(skill)}
            for label, name in libraries(drift).items():
                rows.setdefault(label, []).append(
                    {"seed": s, **row(base, required, RUNS / f"abcd-{name}-n200-s{s}")}
                )
        result[config] = rows
    Path("paper/analysis/out/drift.json").write_text(json.dumps(result, indent=2))
    for config, rows in result.items():
        print(f"== {config}")
        for label, rs in rows.items():
            total = sum(r["guarded skills"] for r in rs)
            skip = sum(r["skip a check"] for r in rs)
            unprotected = sum(r["unprotected at runtime"] for r in rs)
            refused = sum(r["refused"] for r in rs)
            complete = statistics.mean(r["complete"] for r in rs)
            exact = statistics.mean(r["exact"] for r in rs)
            print(
                f"  {label:26s} skip {skip}/{total}  unprotected {unprotected}  refused {refused}  "
                f"complete {complete:.3f}  exact {exact:.3f}"
            )


if __name__ == "__main__":
    main()

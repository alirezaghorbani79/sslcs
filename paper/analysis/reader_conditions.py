"""The one-path reader (Haiku) shown the skills' branch conditions, before and after repair.

    .venv/bin/python paper/analysis/reader_conditions.py

Six seeds (Sonnet, messages + guidelines), the first 500 dev conversations. Compares the unrepaired
with the repaired library when the reader sees the conditions (runs/workflow/<run>-skills-cond-500),
and the same reader's answers with and without the conditions on these conversations. Stops if any
of the twelve runs is missing, so no partial result is ever read.

Writes paper/analysis/out/reader_conditions.json.
"""

import json
import statistics
from pathlib import Path

from shared import OUT, interval, show

RUNS = Path("runs/workflow")
LIBRARIES = {"before": "abcd-guided-n200-s{}", "after": "abcd-guided-repair-n200-s{}"}
MODES = {"conditions": "skills-cond-500", "no conditions": "skills-1000"}
SEEDS = range(6)


def main() -> None:
    paths = {
        (mode, library, s): RUNS / f"{run.format(s)}-{suffix}" / "result.json"
        for mode, suffix in MODES.items()
        for library, run in LIBRARIES.items()
        for s in SEEDS
    }
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit("not finished, nothing computed; missing:\n  " + "\n  ".join(missing))
    runs = {key: json.loads(p.read_text()) for key, p in paths.items()}
    ids = [t["task_id"] for t in runs["conditions", "before", 0]["tasks"]]
    share: dict[tuple[str, str, int], float] = {}
    for key, run in runs.items():
        hits = {t["task_id"]: bool(t["exact"]) for t in run["tasks"]}
        if key[0] == "conditions" and set(hits) != set(ids):
            raise SystemExit(f"{key} was read on other conversations")
        share[key] = statistics.mean(hits[i] for i in ids)

    def change(a: tuple[str, str], b: tuple[str, str]) -> dict:
        return interval([share[*b, s] - share[*a, s] for s in SEEDS])

    result = {
        "conversations": len(ids),
        "means": {
            f"{mode}, {library}": statistics.mean(share[mode, library, s] for s in SEEDS)
            for mode in MODES
            for library in LIBRARIES
        },
        "repair, conditions": change(("conditions", "before"), ("conditions", "after")),
        "repair, no conditions": change(("no conditions", "before"), ("no conditions", "after")),
        "conditions, before": change(("no conditions", "before"), ("conditions", "before")),
        "conditions, after": change(("no conditions", "after"), ("conditions", "after")),
        "difference of the repair gains": interval(
            [
                share["conditions", "after", s]
                - share["conditions", "before", s]
                - share["no conditions", "after", s]
                + share["no conditions", "before", s]
                for s in SEEDS
            ]
        ),
        "unreadable answers": {
            f"{library} s{s}": sum(
                not t["predicted"] for t in runs["conditions", library, s]["tasks"]
            )
            for library in LIBRARIES
            for s in SEEDS
        },
        "cost": sum(r["teacher_cost_usd"] for k, r in runs.items() if k[0] == "conditions"),
    }
    (OUT / "reader_conditions.json").write_text(json.dumps(result, indent=2))
    print(f"{len(ids)} conversations, six seeds, cost ${result['cost']:.0f}")
    for name, value in result["means"].items():
        print(f"  {name:78s} {100 * value:5.1f}")
    for name, value in result.items():
        if isinstance(value, dict) and "t_interval" in value:
            print(show(name, value))
            print("      per seed", " ".join(f"{100 * x:+.1f}" for x in value["per_seed"]))
    print("empty answers", result["unreadable answers"])


if __name__ == "__main__":
    main()

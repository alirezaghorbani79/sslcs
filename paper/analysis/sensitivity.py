"""Sensitivity of the repair to its support thresholds and to the conversations shown per group.

    .venv/bin/python paper/analysis/sensitivity.py

Placed libraries, Sonnet, seeds 0-2. The default repair (3 traces, 20 % of a skill's, 3
conversations per deviation group) against minimum traces 2 or 5, minimum share 10 or 30 %, and 1
or 5 conversations per group: complete and exact on dev, revisions accepted and teacher cost, with
seed-level differences to the default (95 % t-intervals).

Writes paper/analysis/out/sensitivity.json.
"""

import json
import statistics
from pathlib import Path

from scipy.stats import t as student_t

RUNS = Path("runs/induction")
SETTINGS = {
    "default (m 3, 20 %, 3 shown)": "place-real-repair",
    "m 2": "place-real-sensm2",
    "m 5": "place-real-sensm5",
    "share 10 %": "place-real-senss10",
    "share 30 %": "place-real-senss30",
    "1 shown": "place-real-sensc1",
    "5 shown": "place-real-sensc5",
}


def row(run: Path) -> dict:
    library = json.loads((run / "procedures-v2-embed.json").read_text())["library"]
    report = json.loads((run / "repair.json").read_text())
    return {
        "complete": library["complete"],
        "exact": library["exact"],
        "revisions": len(report["outcomes"]),
        "accepted": sum(o["accepted"] for o in report["outcomes"]),
        "cost": report["teacher_cost_usd"],
    }


def interval(x: list[float]) -> tuple[float, tuple[float, float]]:
    m = statistics.mean(x)
    half = student_t.ppf(0.975, len(x) - 1) * statistics.stdev(x) / len(x) ** 0.5
    return m, (m - half, m + half)


def main() -> None:
    rows = {
        label: [row(RUNS / f"abcd-{name}-n200-s{s}") for s in range(3)]
        for label, name in SETTINGS.items()
    }
    default = rows["default (m 3, 20 %, 3 shown)"]
    result = {}
    for label, rs in rows.items():
        entry = {
            k: statistics.mean(r[k] for r in rs)
            for k in ("complete", "exact", "revisions", "accepted", "cost")
        }
        for metric in ("complete", "exact"):
            entry[f"{metric} minus default"] = interval(
                [r[metric] - d[metric] for r, d in zip(rs, default, strict=True)]
            )
        result[label] = entry
    Path("paper/analysis/out/sensitivity.json").write_text(json.dumps(result, indent=2))
    for label, e in result.items():
        dc, (lo, hi) = e["complete minus default"]
        de, (elo, ehi) = e["exact minus default"]
        print(
            f"{label:30s} {e['complete']:.3f} / {e['exact']:.3f}  "
            f"complete {dc * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]  "
            f"exact {de * 100:+.1f} [{elo * 100:+.1f}, {ehi * 100:+.1f}]  "
            f"accepted {e['accepted']:.1f}/{e['revisions']:.1f}  ${e['cost']:.2f}"
        )


if __name__ == "__main__":
    main()

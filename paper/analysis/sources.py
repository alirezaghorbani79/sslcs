"""Seed-level intervals for the source comparison (ABCD dev, before repair): Table S7's third panel.

    .venv/bin/python paper/analysis/sources.py

Messages + guidelines against the guidelines alone (Sonnet, seeds 0-5; Haiku, seeds 0-2), the
routing cost (best skill minus routed skill, complete) of each, and placement: real customer
messages placed as routing texts into the guidelines' skills, against imagined ones and against the
guidelines alone. Reads runs/induction/<run>/procedures-v2-embed.json.

Writes paper/analysis/out/sources.json and prints the table rows.
"""

import json
import statistics
from pathlib import Path

from scipy.stats import t as student_t

RUNS = Path("runs/induction")
SONNET, HAIKU = range(6), range(3)


def score(run: str, key: str) -> float:
    data = json.loads((RUNS / run / "procedures-v2-embed.json").read_text())
    return float(data["library"][key])


def routing_cost(run: str) -> float:
    return score(run, "oracle_complete") - score(run, "complete")


def row(name: str, diffs: list[float]) -> dict[str, object]:
    m = statistics.mean(diffs)
    se = statistics.stdev(diffs) / len(diffs) ** 0.5
    half = student_t.ppf(0.975, len(diffs) - 1) * se
    p = 2 * float(student_t.sf(abs(m) / se, len(diffs) - 1))
    return {
        "comparison": name,
        "mean": m,
        "t_interval": (m - half, m + half),
        "p_seed": p,
        "per_seed": diffs,
    }


def runs(teacher: str, base: str, seeds: range) -> list[str]:
    prefix = "abcd-haiku-" if teacher == "Haiku" else "abcd-"
    return [f"{prefix}{base}-n200-s{s}" for s in seeds]


def main() -> None:
    rows = []
    for teacher, seeds in (("Sonnet", SONNET), ("Haiku", HAIKU)):
        guided, guidelines = runs(teacher, "guided", seeds), runs(teacher, "guidelines", seeds)
        for key, label in (
            ("complete", "complete"),
            ("exact", "exact"),
            ("oracle_exact", "best-skill exact"),
        ):
            rows.append(
                row(
                    f"{teacher}, messages + guidelines vs guidelines only, {label}",
                    [
                        score(a, key) - score(b, key)
                        for a, b in zip(guided, guidelines, strict=True)
                    ],
                )
            )
        rows.append(
            row(
                f"{teacher}, routing cost, guidelines only minus messages + guidelines",
                [
                    routing_cost(b) - routing_cost(a)
                    for a, b in zip(guided, guidelines, strict=True)
                ],
            )
        )
        # the imagined control exists for seeds 0-2 only
        for other, label, used in (
            ("place-imagined", "imagined messages", range(3)),
            ("guidelines", "guidelines only", seeds),
        ):
            pairs = zip(runs(teacher, "place-real", used), runs(teacher, other, used), strict=True)
            rows.append(
                row(
                    f"{teacher}, placed real messages vs {label}, complete",
                    [score(a, "complete") - score(b, "complete") for a, b in pairs],
                )
            )
    Path("paper/analysis/out/sources.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    main()

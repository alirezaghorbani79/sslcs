"""The one-path reader before and after repair over six seeds (Sonnet, messages + guidelines).

    .venv/bin/python paper/analysis/reader_seeds.py

For each seed, the reader's exact path choice on 1,000 dev conversations with the unrepaired and the
repaired library (runs/workflow/<run>-skills-1000/result.json), the share whose path is in the
library at all, a per-seed exact McNemar test, and the seed-level 95 % t-interval of the gain.

Writes paper/analysis/out/reader_seeds.json.
"""

import json
import statistics
from pathlib import Path

from scipy.stats import t as student_t

from sslcs.domain.ids import TicketId
from sslcs.eval.paired import mcnemar

RUNS = Path("runs/workflow")


def load(run: str) -> dict:
    return json.loads((RUNS / f"{run}-skills-1000" / "result.json").read_text())


def main() -> None:
    rows = []
    for s in range(6):
        before, after = load(f"abcd-guided-n200-s{s}"), load(f"abcd-guided-repair-n200-s{s}")
        hits = [
            {TicketId(t["task_id"]): bool(t["exact"]) for t in r["tasks"]} for r in (before, after)
        ]
        test = mcnemar(hits[0], hits[1])
        rows.append(
            {
                "seed": s,
                "before": before["exact"],
                "after": after["exact"],
                "present before": before["ceiling"],
                "present after": after["ceiling"],
                "p": test.p_value,
                "cost": before["teacher_cost_usd"] + after["teacher_cost_usd"],
            }
        )
    gains = [r["after"] - r["before"] for r in rows]
    m = statistics.mean(gains)
    half = student_t.ppf(0.975, len(gains) - 1) * statistics.stdev(gains) / len(gains) ** 0.5
    result = {
        "rows": rows,
        "mean before": statistics.mean(r["before"] for r in rows),
        "mean after": statistics.mean(r["after"] for r in rows),
        "gain": m,
        "t_interval": (m - half, m + half),
        "seeds higher": sum(g > 0 for g in gains),
        "seeds significant (p < 0.05)": sum(
            r["p"] < 0.05 and r["after"] > r["before"] for r in rows
        ),
    }
    Path("paper/analysis/out/reader_seeds.json").write_text(json.dumps(result, indent=2))
    for r in rows:
        print(
            f"seed {r['seed']}: {r['before']:.3f} -> {r['after']:.3f}  present "
            f"{r['present before']:.3f} -> {r['present after']:.3f}  "
            f"p {r['p']:.2g}  ${r['cost']:.2f}"
        )
    lo, hi = result["t_interval"]
    print(
        f"mean {result['mean before']:.3f} -> {result['mean after']:.3f}, gain {m * 100:+.1f} "
        f"[{lo * 100:+.1f}, {hi * 100:+.1f}], higher in {result['seeds higher']} of 6, "
        f"significant in {result['seeds significant (p < 0.05)']}"
    )


if __name__ == "__main__":
    main()

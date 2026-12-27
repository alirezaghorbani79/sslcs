"""The one-path reader outside the Claude family: gpt-oss-20b before and after repair, six seeds.

    .venv/bin/python paper/analysis/reader_local.py

For each seed (Sonnet, messages + guidelines), gpt-oss-20b's exact path choice on the first 500 dev
conversations with the unrepaired and the repaired library
(runs/workflow/<run>-skills-500-gpt-oss-20b-16k/result.json), a per-seed exact McNemar test, and
the seed-level 95 % t-interval of the gain. For comparison, Claude Haiku 4.5's choices
(reader_seeds.py) restricted to the same 500 conversations.

Writes paper/analysis/out/reader_local.json.
"""

import json
import statistics
from pathlib import Path

from scipy.stats import t as student_t

from sslcs.domain.ids import TicketId
from sslcs.eval.paired import mcnemar

RUNS = Path("runs/workflow")
LOCAL = "skills-500-gpt-oss-20b-16k"
CLAUDE = "skills-1000"


def hits(run: str, kind: str, ids: set[str] | None = None) -> dict[TicketId, bool]:
    tasks = json.loads((RUNS / f"{run}-{kind}" / "result.json").read_text())["tasks"]
    return {
        TicketId(t["task_id"]): bool(t["exact"])
        for t in tasks
        if ids is None or t["task_id"] in ids
    }


def interval(gains: list[float]) -> tuple[float, float, float]:
    m = statistics.mean(gains)
    half = student_t.ppf(0.975, len(gains) - 1) * statistics.stdev(gains) / len(gains) ** 0.5
    return m, m - half, m + half


def main() -> None:
    rows = []
    for s in range(6):
        before = hits(f"abcd-guided-n200-s{s}", LOCAL)
        after = hits(f"abcd-guided-repair-n200-s{s}", LOCAL)
        ids = set(before)
        claude = [hits(f"abcd-{b}-n200-s{s}", CLAUDE, ids) for b in ("guided", "guided-repair")]
        rows.append(
            {
                "seed": s,
                "conversations": len(ids),
                "before": statistics.mean(before.values()),
                "after": statistics.mean(after.values()),
                "p": mcnemar(before, after).p_value,
                "claude before": statistics.mean(claude[0].values()),
                "claude after": statistics.mean(claude[1].values()),
            }
        )
    local = interval([r["after"] - r["before"] for r in rows])
    claude = interval([r["claude after"] - r["claude before"] for r in rows])
    result = {
        "rows": rows,
        "mean before": statistics.mean(r["before"] for r in rows),
        "mean after": statistics.mean(r["after"] for r in rows),
        "gain": local[0],
        "t_interval": local[1:],
        "seeds higher": sum(r["after"] > r["before"] for r in rows),
        "seeds significant (p < 0.05)": sum(
            r["p"] < 0.05 and r["after"] > r["before"] for r in rows
        ),
        "claude on the same conversations": {
            "mean before": statistics.mean(r["claude before"] for r in rows),
            "mean after": statistics.mean(r["claude after"] for r in rows),
            "gain": claude[0],
            "t_interval": claude[1:],
        },
    }
    Path("paper/analysis/out/reader_local.json").write_text(json.dumps(result, indent=2))
    for r in rows:
        print(
            f"seed {r['seed']} ({r['conversations']}): gpt-oss "
            f"{r['before']:.3f} -> {r['after']:.3f} p {r['p']:.2g} | Haiku "
            f"{r['claude before']:.3f} -> {r['claude after']:.3f}"
        )
    for name, (m, lo, hi) in (("gpt-oss-20b", local), ("Haiku, same 500", claude)):
        print(f"{name}: gain {m * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]")


if __name__ == "__main__":
    main()

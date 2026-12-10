"""What each part of the repair contributes, with the induction run as the unit (placed libraries).

    .venv/bin/python paper/analysis/repair_parts.py

For each teacher and seed, the placed library is scored (complete and exact on dev) with no repair,
with the routing fix alone (no revision), with the checked revision alone (no routing fix), with the
unverified revision of the same budget, and with the full repair. Seed-level differences get 95 %
t-intervals; Sonnet has seeds 0-5, Haiku seeds 0-2. The verified repair of the guidelines-only and
messages + guidelines libraries is summarized the same way.

Writes paper/analysis/out/repair_parts.json.
"""

import json
import statistics
from pathlib import Path

from scipy.stats import t as student_t

RUNS = Path("runs/induction")
TEACHERS = {"Sonnet": ("", range(6)), "Haiku": ("haiku-", range(3))}
PARTS = {
    "none": "place-real",
    "routing fix only": "place-real-rfix",
    "checked revision only": "place-real-prepair",
    "unverified, same budget": "place-real-urepair",
    "full": "place-real-repair",
}
CONTRASTS = (
    ("full", "none"),
    ("routing fix only", "none"),
    ("checked revision only", "none"),
    ("checked revision only", "unverified, same budget"),
    ("full", "routing fix only"),
)


def scores(run: str) -> tuple[float, float] | None:
    path = RUNS / run / "procedures-v2-embed.json"
    if not path.exists():
        return None
    library = json.loads(path.read_text())["library"]
    return library["complete"], library["exact"]


def interval(x: list[float]) -> dict:
    m = statistics.mean(x)
    half = student_t.ppf(0.975, len(x) - 1) * statistics.stdev(x) / len(x) ** 0.5
    return {"n": len(x), "mean": m, "t_interval": (m - half, m + half), "per_seed": x}


def six_seed_panel() -> list[dict]:
    """Sonnet's effects over seeds 0-5, as rows of the seed-level table (Appendix C)."""
    rows = []
    comparisons = [
        (f"{label}: repair, {metric}", f"{base}-repair", base, j)
        for label, base in (
            ("guidelines only", "guidelines"),
            ("messages + guidelines", "guided"),
            ("placement", "place-real"),
        )
        for j, metric in ((0, "complete"), (1, "exact"))
    ] + [
        (
            "placement: full repair vs unverified, complete",
            "place-real-repair",
            "place-real-urepair",
            0,
        ),
        (
            "placement: full repair vs no routing fix, complete",
            "place-real-repair",
            "place-real-prepair",
            0,
        ),
        (
            "placement: checked vs unverified revision, complete",
            "place-real-prepair",
            "place-real-urepair",
            0,
        ),
        (
            "placement: checked vs unverified revision, exact",
            "place-real-prepair",
            "place-real-urepair",
            1,
        ),
        ("placement: routing fix alone, complete", "place-real-rfix", "place-real", 0),
    ]
    for name, after, before, j in comparisons:
        pairs = [
            (scores(f"abcd-{after}-n200-s{s}"), scores(f"abcd-{before}-n200-s{s}"))
            for s in range(6)
        ]
        d = [a[j] - b[j] for a, b in pairs if a and b]
        m, sd = statistics.mean(d), statistics.stdev(d)
        t_stat = m / (sd / len(d) ** 0.5)
        p = 2 * student_t.sf(abs(t_stat), df=len(d) - 1)
        rows.append({"comparison": f"Sonnet, {name}", **interval(d), "p_seed": p})
    return rows


def main() -> None:
    result: dict = {}
    for teacher, (prefix, seeds) in TEACHERS.items():
        table = {
            part: {s: scores(f"abcd-{prefix}{name}-n200-s{s}") for s in seeds}
            for part, name in PARTS.items()
        }
        usable = [s for s in seeds if all(table[p][s] for p in PARTS)]
        means = {
            p: tuple(statistics.mean(table[p][s][j] for s in usable) for j in (0, 1)) for p in PARTS
        }
        contrasts = {
            f"{a} - {b}, {metric}": interval([table[a][s][j] - table[b][s][j] for s in usable])
            for a, b in CONTRASTS
            for j, metric in ((0, "complete"), (1, "exact"))
        }
        repairs = {}
        for base in ("guidelines", "guided", "place-real"):
            pairs = [
                (
                    scores(f"abcd-{prefix}{base}-n200-s{s}"),
                    scores(f"abcd-{prefix}{base}-repair-n200-s{s}"),
                )
                for s in seeds
            ]
            pairs = [(a, b) for a, b in pairs if a and b]
            repairs[base] = interval([b[0] - a[0] for a, b in pairs])
        result[teacher] = {
            "seeds": usable,
            "means": means,
            "contrasts": contrasts,
            "repair gain, complete": repairs,
        }
    result["Sonnet, six seeds"] = six_seed_panel()
    Path("paper/analysis/out/repair_parts.json").write_text(json.dumps(result, indent=2))
    for row in result["Sonnet, six seeds"]:
        lo, hi = row["t_interval"]
        seeds = ", ".join(f"{x:+.3f}" for x in row["per_seed"])
        p_text = "$<$0.001" if row["p_seed"] < 0.001 else f"{row['p_seed']:.3f}"
        line = f"{row['comparison']} & {row['mean']:+.3f} & [{lo:+.3f}, {hi:+.3f}] & {p_text}"
        print(f"{line} & {seeds} & -- \\\\")
    for teacher, r in ((k, v) for k, v in result.items() if k != "Sonnet, six seeds"):
        print(f"== {teacher}, seeds {r['seeds']}")
        for p, (c, e) in r["means"].items():
            print(f"  {p:26s} {c:.3f} / {e:.3f}")
        for k, v in r["contrasts"].items():
            lo, hi = v["t_interval"]
            print(f"  {k:52s} {v['mean'] * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]")
        for base, v in r["repair gain, complete"].items():
            lo, hi = v["t_interval"]
            gain = f"{v['mean'] * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]"
            print(f"  repair gain {base:12s} n={v['n']} {gain}")


if __name__ == "__main__":
    main()

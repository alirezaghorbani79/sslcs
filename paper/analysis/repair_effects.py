"""Every part of the repair on dev and test, with the induction run as the unit.

    .venv/bin/python paper/analysis/repair_effects.py

Adds to repair_parts.py: the test split, the ablation that shows the teacher the same
counterexamples and accepts every valid revision (accept-all), with and without the routing fix, and
the other libraries. A Holm correction runs over every seed-level p-value of the split.

Writes paper/analysis/out/repair_effects.json.
"""

import json
import statistics

from shared import LIBRARIES, MEASURES, OUT, TEACHERS, interval, saved, show

FULL = {"none": "", "accept-all + routing fix": "-arepair", "full repair": "-repair"}
PARTS = FULL | {
    "routing fix only": "-rfix",
    "random conversations, no check": "-urepair",
    "accept-all, no routing fix": "-aprepair",
    "checked, no routing fix": "-prepair",
}
MAIN = (("full repair", "none"), ("full repair", "accept-all + routing fix"))
PART_CONTRASTS = (
    *MAIN,
    ("full repair", "random conversations, no check"),
    ("full repair", "routing fix only"),
    ("full repair", "checked, no routing fix"),
    ("routing fix only", "none"),
    ("checked, no routing fix", "none"),
    ("checked, no routing fix", "random conversations, no check"),
    ("checked, no routing fix", "accept-all, no routing fix"),
    ("accept-all, no routing fix", "random conversations, no check"),
)


def holm(p: dict[str, float]) -> dict[str, float]:
    adjusted, running = {}, 0.0
    for i, (name, value) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (len(p) - i) * value))
        adjusted[name] = running
    return adjusted


def main() -> None:
    result: dict = {}
    for split in ("dev", "test"):
        means, contrasts = {}, {}
        for teacher, (prefix, seeds) in TEACHERS.items():
            for label, base in LIBRARIES.items():
                parts = PARTS if base == "place-real" else FULL
                table = {
                    p: [saved(f"abcd-{prefix}{base}{suffix}-n200-s{s}", split) for s in seeds]
                    for p, suffix in parts.items()
                }
                means[f"{teacher}, {label}"] = {
                    p: [statistics.mean(x[j] for x in v) for j in (0, 1)] for p, v in table.items()
                }
                for a, b in PART_CONTRASTS if base == "place-real" else MAIN:
                    for j, m in enumerate(MEASURES):
                        contrasts[f"{teacher}, {label}: {a} - {b}, {m}"] = interval(
                            [x[j] - y[j] for x, y in zip(table[a], table[b], strict=True)]
                        )
        adjusted = holm({k: d["p"] for k, d in contrasts.items()})
        for k, d in contrasts.items():
            d["p_holm"] = adjusted[k]
        result[split] = {"means": means, "contrasts": contrasts}
    (OUT / "repair_effects.json").write_text(json.dumps(result, indent=2))
    for split, r in result.items():
        print("=====", split, len(r["contrasts"]), "comparisons")
        for library, parts in r["means"].items():
            print(library, {p: f"{c:.3f} / {e:.3f}" for p, (c, e) in parts.items()})
        for k, d in r["contrasts"].items():
            print(show(k, d), f"holm={d['p_holm']:.3f}")


if __name__ == "__main__":
    main()

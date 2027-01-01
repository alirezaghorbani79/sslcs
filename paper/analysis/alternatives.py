"""The seed-level intervals of the table that sets repair against its alternatives which no other
script gives. Reads the saved runs and coverage.json, no teacher calls.

    .venv/bin/python paper/analysis/alternatives.py

Writes paper/analysis/out/alternatives.json (points; mean, 95% t-interval, per seed):

* half of the documented procedures removed, on the conversations of those procedures: the repaired
  library against the unrepaired one, and against the unrepaired library of the full guidelines;
* half and all of the request types logged (test): selector + ours against the selector with the
  unrepaired skills, and against mining alone.

It also counts the dev conversations whose action sequence some build conversation of the same
request type shows (why mining works on ABCD).
"""

import json
import statistics
from collections.abc import Sequence
from pathlib import Path

from scipy.stats import t as student

from sslcs.adapters.datasets import registry
from sslcs.config import Settings

RUNS = Path("runs/induction")
OUT = Path("paper/analysis/out")
SEEDS = (0, 1, 2)
MEASURES = ("complete", "exact")


def interval(after: Sequence[float], before: Sequence[float]) -> dict:
    d = [100 * (a - b) for a, b in zip(after, before, strict=True)]
    mean = statistics.mean(d)
    half = student.ppf(0.975, len(d) - 1) * statistics.stdev(d) / len(d) ** 0.5
    return {
        "mean": mean,
        "t_interval": [mean - half, mean + half],
        "per_seed": d,
    }


def main() -> None:
    settings = Settings()
    corpus = registry.load("abcd", settings)
    intent = {i.ticket.ticket_id: i.intent for i in corpus.items}
    out: dict[str, dict] = {}

    def on_removed(run: str, measure: str) -> list[float]:
        scores = []
        for s in SEEDS:
            removed = registry.held_out_intents("abcd", settings, 0.5, s)
            path = RUNS / run.format(s=s) / "procedures-v2-embed.json"
            tasks = [
                t for t in json.loads(path.read_text())["tasks"] if intent[t["task_id"]] in removed
            ]
            hits = [
                t["exact"] if measure == "exact" else t["ordered"] == len(t["writes"])
                for t in tasks
            ]
            scores.append(sum(hits) / len(hits))
        return scores

    for teacher, t in {"Sonnet": "", "Haiku": "haiku-"}.items():
        for measure in MEASURES:
            repaired = on_removed(f"abcd-{t}guidelines-h50-repair-n200-s{{s}}", measure)
            for name, run in {
                "half removed, unrepaired": f"abcd-{t}guidelines-h50-n200-s{{s}}",
                "full guidelines, unrepaired": f"abcd-{t}guidelines-n200-s{{s}}",
            }.items():
                out[
                    f"{teacher}, removed procedures: half removed, repaired - {name}, {measure}"
                ] = interval(repaired, on_removed(run, measure))

    coverage = json.loads((OUT / "coverage.json").read_text())["per_seed"]["test"]
    for share in ("0.5", "1.0"):
        rows = coverage[share]
        ours = rows["selector with ours tau=0.45"]
        for name, other in {
            "selector, unrepaired skills": rows["selector tau=0.4"],
            "mining alone": rows["mined practice"],
        }.items():
            for i, measure in enumerate(MEASURES):
                out[f"test, {share} logged: selector + ours - {name}, {measure}"] = interval(
                    [x[i] for x in ours], [x[i] for x in other]
                )
    built = {(i.intent, tuple(i.actions)) for i in corpus.splits.build}
    dev = [(i.intent, tuple(i.actions)) for i in corpus.splits.dev if i.actions]
    recurring = sum(x in built for x in dev) / len(dev)
    (OUT / "alternatives.json").write_text(
        json.dumps({"differences": out, "dev_sequences_seen_in_build": recurring}, indent=2) + "\n"
    )
    print(f"dev sequences seen in build for the same request type: {recurring:.3f}")
    for name, row in out.items():
        low, high = row["t_interval"]
        print(f"{name}: {row['mean']:+.1f} [{low:+.1f}, {high:+.1f}]")


if __name__ == "__main__":
    main()

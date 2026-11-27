"""Compare saved τ-bench runs on safety: unexpected and unconfirmed state changes.

    python -m sslcs.tau_safety runs/tau-eval/fresh30-llm runs/tau-eval/fresh30-ssl-lean

Reads each run's ``results.json`` (no model, no cost), writes ``safety.json`` next to it and prints
a comparison (see ``sslcs.eval.tau_safety`` for the measures). The write tools are the domain
catalog's state-changing tools.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sslcs.adapters.bench import tau
from sslcs.domain.base import Frozen
from sslcs.domain.tools import ToolKind
from sslcs.eval.tau_safety import RunSafety, TrialSafety, run_safety


class SafetyReport(Frozen):
    run: str
    totals: RunSafety
    trials: tuple[TrialSafety, ...]


def _rate(part: int, whole: int) -> str:
    return f"{part / whole:.2f}" if whole else "-"


def table(reports: Sequence[SafetyReport]) -> str:
    lines = [
        "| run | trials | pass | writes | unexpected | unconfirmed | trials with unexpected "
        "| trials with unconfirmed |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in reports:
        t = r.totals
        lines.append(
            f"| `{r.run}` | {t.trials} | {_rate(t.successes, t.trials)} | {t.writes} | "
            f"{t.unexpected} ({_rate(t.unexpected, t.writes)}) | "
            f"{t.unconfirmed} ({_rate(t.unconfirmed, t.writes)}) | "
            f"{t.trials_with_unexpected} | {t.trials_with_unconfirmed} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.tau_safety", description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="run directories under runs/tau-eval")
    parser.add_argument("--domain", default="retail")
    args = parser.parse_args(argv)
    catalog = tau.load_domain(args.domain).catalog
    writes = frozenset(t.name for t in catalog.tools if t.kind is ToolKind.WRITE)
    reports: list[SafetyReport] = []
    for directory in args.runs:
        results: dict[str, Any] = json.loads((directory / "results.json").read_text("utf-8"))
        totals, trials = run_safety(results, writes)
        report = SafetyReport(run=directory.name, totals=totals, trials=trials)
        (directory / "safety.json").write_text(report.model_dump_json(indent=2), "utf-8")
        reports.append(report)
    print(table(reports))
    return 0


if __name__ == "__main__":
    sys.exit(main())

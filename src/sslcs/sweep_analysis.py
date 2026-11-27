"""Analyse the coverage sweep (coverage vs. tickets read) against fixed criteria.

    python -m sslcs.sweep_analysis [--setup v2] [--prefix sweep4b]

``--setup`` picks the routing setup whose coverage is judged (default ``v1``, the router used at
induction; others come from ``python -m sslcs.reroute``). ``--prefix`` picks the family of runs,
named ``<prefix>-n<N>-s<S>``.

Criteria:
  C1  found:      intents covered >= 90% of the intents present in the sample, at every N
  C2  efficiency: lenient Coverage@1 >= 85% of the sample's achievable ceiling, at every N
  C3  plateau:    from N = 100 on, lenient Coverage@1 >= 0.85 with all intents of the dataset
  C4  stability:  sd of lenient Coverage@1 across seeds < 0.03, at every N
"""

import argparse
import re
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from sslcs.adapters.datasets import registry
from sslcs.application.routing_setup import RoutingSetup
from sslcs.config import Settings
from sslcs.domain.base import Frozen
from sslcs.eval.coverage import CoverageReport
from sslcs.eval.sweep import RunPoint, sample_of, sample_reference
from sslcs.induce import InductionReport, run_dataset
from sslcs.ports.embedder import Embedder
from sslcs.routing_setups import SETUPS, V1
from sslcs.wiring import build_route_embedder

FOUND_MIN: Final = 0.90
EFFICIENCY_MIN: Final = 0.85
PLATEAU_FROM: Final = 100
PLATEAU_MIN: Final = 0.85
STABILITY_MAX_SD: Final = 0.03

DEFAULT_PREFIX: Final = "sweep"
_PREFIX = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def run_name(prefix: str) -> re.Pattern[str]:
    """Run directory names of one sweep family: ``<prefix>-n<N>-s<seed>`` (a prefix may hold
    hyphens, e.g. ``abcd-tickets``; it is always followed directly by ``-n<N>``)."""
    if not _PREFIX.match(prefix):
        raise ValueError(
            f"invalid run prefix {prefix!r}: lowercase letters and digits, joined by hyphens"
        )
    return re.compile(rf"^{prefix}-n(\d+)-s(\d+)$")


class SizeSummary(Frozen):
    n: int
    seeds: tuple[int, ...]
    skills: tuple[int, ...]
    intents_in_sample: tuple[int, ...]
    intents_found: tuple[int, ...]
    coverage_lenient: tuple[float, ...]
    coverage_strict: tuple[float, ...]
    achievable_ceiling: tuple[float, ...]
    supervised: tuple[float, ...]
    found_share: tuple[float, ...]
    efficiency: tuple[float, ...]
    supervised_ratio: tuple[float, ...]
    c1: bool
    c2: bool
    c3: bool | None
    """``None`` below the plateau size (not applicable)."""
    c4: bool


class SweepAnalysis(Frozen):
    setup: str = V1.name
    runs: str = DEFAULT_PREFIX
    """Family of runs analysed (``<runs>-n<N>-s<S>``)."""
    sizes: tuple[SizeSummary, ...]
    passed: dict[str, bool]


def _sd(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def summarize_size(n: int, points: Sequence[RunPoint]) -> SizeSummary:
    cov = tuple(p.coverage_lenient for p in points)
    return SizeSummary(
        n=n,
        seeds=tuple(p.seed for p in points),
        skills=tuple(p.skills for p in points),
        intents_in_sample=tuple(p.reference.intents_in_sample for p in points),
        intents_found=tuple(p.intents_found for p in points),
        coverage_lenient=cov,
        coverage_strict=tuple(p.coverage_strict for p in points),
        achievable_ceiling=tuple(p.reference.achievable_ceiling for p in points),
        supervised=tuple(p.reference.supervised_coverage_at_1 for p in points),
        found_share=tuple(round(p.found_share, 4) for p in points),
        efficiency=tuple(round(p.efficiency, 4) for p in points),
        supervised_ratio=tuple(round(p.supervised_ratio, 4) for p in points),
        c1=all(p.found_share >= FOUND_MIN for p in points),
        c2=all(p.efficiency >= EFFICIENCY_MIN for p in points),
        c3=(
            all(
                p.coverage_lenient >= PLATEAU_MIN and p.intents_found == p.intents_total
                for p in points
            )
            if n >= PLATEAU_FROM
            else None
        ),
        c4=_sd(cov) < STABILITY_MAX_SD,
    )


def analyse(
    points: Sequence[RunPoint], setup: str = V1.name, runs: str = DEFAULT_PREFIX
) -> SweepAnalysis:
    by_size: dict[int, list[RunPoint]] = defaultdict(list)
    for point in points:
        by_size[point.n].append(point)
    sizes = tuple(
        summarize_size(n, sorted(ps, key=lambda p: p.seed)) for n, ps in sorted(by_size.items())
    )
    plateau = [s.c3 for s in sizes if s.c3 is not None]
    return SweepAnalysis(
        setup=setup,
        runs=runs,
        sizes=sizes,
        passed={
            "C1 found": all(s.c1 for s in sizes),
            "C2 efficiency": all(s.c2 for s in sizes),
            "C3 plateau": bool(plateau) and all(plateau),
            "C4 stability": all(s.c4 for s in sizes),
        },
    )


def coverage_file(setup: RoutingSetup) -> str:
    """``v1`` is the router induction itself evaluated with (``coverage.json``)."""
    return "coverage.json" if setup.name == V1.name else f"coverage-{setup.name}.json"


def load_points(
    runs_dir: Path,
    embedder: Embedder,
    settings: Settings,
    setup: RoutingSetup = V1,
    prefix: str = DEFAULT_PREFIX,
) -> list[RunPoint]:
    name = run_name(prefix)
    corpora = registry.CorpusCache(settings)
    points: list[RunPoint] = []
    for directory in sorted((runs_dir / "induction").glob(f"{prefix}-n*-s*")):
        match = name.match(directory.name)
        path = directory / coverage_file(setup)
        if match is None or not path.exists():
            continue
        corpus = corpora.get(run_dataset(directory))
        labelled = {item.ticket.ticket_id: item for item in corpus.items}
        dev = list(corpus.splits.dev)
        report = InductionReport.model_validate_json((directory / "induction.json").read_text())
        coverage = CoverageReport.model_validate_json(path.read_text())
        sample = sample_of(report.used_tickets, labelled)
        points.append(
            RunPoint(
                name=directory.name,
                n=int(match.group(1)),
                seed=int(match.group(2)),
                skills=coverage.units,
                intents_found=coverage.lenient.intents_covered,
                intents_total=len(corpus.intents),
                coverage_lenient=coverage.lenient.coverage_at[1],
                coverage_strict=coverage.strict.coverage_at[1],
                mrr_lenient=coverage.lenient.mrr,
                reference=sample_reference(sample, dev, embedder, setup.router),
            )
        )
    return points


def _ms(values: Sequence[float], digits: int = 3) -> str:
    return f"{statistics.fmean(values):.{digits}f} ± {_sd(values):.{digits}f}"


def summary(analysis: SweepAnalysis) -> str:
    def mark(value: bool | None) -> str:
        return "n/a" if value is None else ("pass" if value else "FAIL")

    lines = [
        "# Experiment 1: coverage vs. tickets read",
        "",
        f"Runs: `{analysis.runs}-*` · routing setup: `{analysis.setup}`",
        "",
        "| N | seeds | skills | intents in sample | intents found | Cov@1 lenient | Cov@1 strict "
        "| achievable ceiling | supervised (same tickets) | C1 | C2 | C3 | C4 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {s.n} | {len(s.seeds)} | {_ms(s.skills, 1)} | {_ms(s.intents_in_sample, 1)} | "
        f"{_ms(s.intents_found, 1)} | {_ms(s.coverage_lenient)} | {_ms(s.coverage_strict)} | "
        f"{_ms(s.achievable_ceiling)} | {_ms(s.supervised)} | {mark(s.c1)} | {mark(s.c2)} | "
        f"{mark(s.c3)} | {mark(s.c4)} |"
        for s in analysis.sizes
    ]
    lines += [
        "",
        "Criteria over all sizes: "
        + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in analysis.passed.items()),
    ]
    lines += [
        "",
        f"C1: intents found >= {FOUND_MIN:.0%} of intents in the sample; C2: Cov@1 >= "
        f"{EFFICIENCY_MIN:.0%} of the achievable ceiling; C3: from N = {PLATEAU_FROM}, Cov@1 >= "
        f"{PLATEAU_MIN} with all intents of the dataset; C4: sd < {STABILITY_MAX_SD}.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.sweep_analysis", description=__doc__)
    parser.add_argument("--setup", default=V1.name, choices=sorted(SETUPS))
    parser.add_argument("--prefix", default=DEFAULT_PREFIX, help="run family (default: sweep)")
    args = parser.parse_args(argv)
    run_name(args.prefix)  # validate before loading models
    settings = Settings()
    setup = SETUPS[args.setup]
    embedder = build_route_embedder(setup)
    points = load_points(settings.runs_dir, embedder, settings, setup, args.prefix)
    analysis = analyse(points, setup.name, args.prefix)
    suffix = "" if setup.name == V1.name else f"-{setup.name}"
    directory = settings.runs_dir / "aggregate" / f"{args.prefix}{suffix}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "analysis.json").write_text(analysis.model_dump_json(indent=2), "utf-8")
    (directory / "summary.md").write_text(summary(analysis), "utf-8")
    print(summary(analysis))
    print(f"saved to {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

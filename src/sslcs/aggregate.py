"""Combine per-seed runs into mean +/- sd tables (induction and Orchestration-Free).

    python -m sslcs.aggregate --seeds 0 1 2

Reads ``runs/induction/prelim-seed<S>`` and ``runs/baselines/orchestration_free/
prelim-seed<S>-of-<variant>`` and reports, per variant, the per-seed McNemar p-values, the
mean +/- sd across seeds, sign agreement, and an exact Wilcoxon signed-rank test.
"""

import argparse
import math
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from sslcs.compare_of import Comparison, MethodResult
from sslcs.config import Settings
from sslcs.domain.base import Frozen
from sslcs.induce import InductionReport

VARIANTS: Final = {
    "local": "OF as published (Qwen3 oracle)",
    "teacher-wdic": "OF same teacher",
    "teacher-same": "OF same teacher + same tickets",
}
METRICS: Final = {
    "cov1_lenient": "Cov@1 lenient",
    "cov1_strict": "Cov@1 strict",
    "cov3_lenient": "Cov@3 lenient",
    "mrr_lenient": "MRR lenient",
    "llm_cov1": "LLM Cov@1",
}


class MeanSd(Frozen):
    values: tuple[float, ...]
    mean: float
    sd: float
    """Sample standard deviation (0 for a single value)."""

    @classmethod
    def of(cls, values: Sequence[float]) -> "MeanSd":
        if not values:
            raise ValueError("no values")
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        return cls(values=tuple(values), mean=round(statistics.fmean(values), 4), sd=round(sd, 4))

    def __str__(self) -> str:
        return f"{self.mean:.3f} ± {self.sd:.3f}"


def metrics(result: MethodResult) -> dict[str, float]:
    coverage = result.coverage
    values = {
        "cov1_lenient": coverage.lenient.coverage_at[1],
        "cov1_strict": coverage.strict.coverage_at[1],
        "cov3_lenient": coverage.lenient.coverage_at[3],
        "mrr_lenient": coverage.lenient.mrr,
    }
    if result.llm_matching is not None:
        values["llm_cov1"] = result.llm_matching.coverage_at_1
    return values


def wilcoxon_exact_p(differences: Sequence[float]) -> float:
    """Exact two-sided Wilcoxon signed-rank p-value (zero differences dropped, no ties assumed)."""
    nonzero = [d for d in differences if d != 0]
    n = len(nonzero)
    if n == 0:
        return 1.0
    ranks = {i: r + 1 for r, i in enumerate(sorted(range(n), key=lambda i: abs(nonzero[i])))}
    observed = sum(ranks[i] for i in range(n) if nonzero[i] > 0)
    total = n * (n + 1) // 2
    extreme = min(observed, total - observed)
    # count sign assignments whose positive-rank sum is at least as extreme (both tails)
    counts = [0] * (total + 1)
    counts[0] = 1
    for rank in range(1, n + 1):
        for s in range(total, rank - 1, -1):
            counts[s] += counts[s - rank]
    tail = sum(counts[: extreme + 1])
    return min(1.0, 2 * tail / 2**n)


class VariantSummary(Frozen):
    variant: str
    label: str
    seeds: tuple[int, ...]
    ours: dict[str, MeanSd]
    baseline: dict[str, MeanSd]
    difference: dict[str, MeanSd]
    """Ours minus baseline, per seed."""
    same_sign: dict[str, bool]
    """True if ours - baseline has the same (non-zero) sign for every seed."""
    wilcoxon_p: dict[str, float]
    mcnemar_lenient_p: tuple[float, ...]
    mcnemar_strict_p: tuple[float, ...]
    criterion_met: tuple[bool, ...]
    baseline_units: MeanSd


class Aggregate(Frozen):
    seeds: tuple[int, ...]
    ours_skills: MeanSd
    ours_intents_lenient: MeanSd
    ours_cost_usd: MeanSd
    variants: tuple[VariantSummary, ...]
    missing: tuple[str, ...]
    """Expected run directories that were not found."""


def _load(path: Path) -> Comparison | None:
    file = path / "comparison.json"
    return Comparison.model_validate_json(file.read_text("utf-8")) if file.exists() else None


def aggregate(runs_dir: Path, seeds: Sequence[int]) -> Aggregate:
    missing: list[str] = []
    variants: list[VariantSummary] = []
    ours_by_seed: dict[int, MethodResult] = {}
    for key, label in VARIANTS.items():
        found: list[tuple[int, Comparison]] = []
        for seed in seeds:
            path = runs_dir / "baselines" / "orchestration_free" / f"prelim-seed{seed}-of-{key}"
            comparison = _load(path)
            if comparison is None:
                missing.append(str(path))
            else:
                found.append((seed, comparison))
                ours_by_seed.setdefault(seed, comparison.ours)
        if not found:
            continue
        names = [
            m
            for m in METRICS
            if all(m in metrics(c.ours) and m in metrics(c.orchestration_free) for _, c in found)
        ]
        ours = {m: MeanSd.of([metrics(c.ours)[m] for _, c in found]) for m in names}
        base = {m: MeanSd.of([metrics(c.orchestration_free)[m] for _, c in found]) for m in names}
        diffs = {
            m: [metrics(c.ours)[m] - metrics(c.orchestration_free)[m] for _, c in found]
            for m in names
        }
        variants.append(
            VariantSummary(
                variant=key,
                label=label,
                seeds=tuple(s for s, _ in found),
                ours=ours,
                baseline=base,
                difference={m: MeanSd.of(d) for m, d in diffs.items()},
                same_sign={
                    m: all(x > 0 for x in d) or all(x < 0 for x in d) for m, d in diffs.items()
                },
                wilcoxon_p={m: wilcoxon_exact_p(d) for m, d in diffs.items()},
                mcnemar_lenient_p=tuple(c.mcnemar_lenient.p_value for _, c in found),
                mcnemar_strict_p=tuple(c.mcnemar_strict.p_value for _, c in found),
                criterion_met=tuple(c.competitive for _, c in found),
                baseline_units=MeanSd.of([float(c.orchestration_free.units) for _, c in found]),
            )
        )

    costs: list[float] = []
    for seed in seeds:
        report_file = runs_dir / "induction" / f"prelim-seed{seed}" / "induction.json"
        if report_file.exists():
            report = InductionReport.model_validate_json(report_file.read_text("utf-8"))
            costs.append(sum(u.total_usage.cost_usd or 0.0 for u in report.teacher_usage.values()))
    ours_results = [ours_by_seed[s] for s in seeds if s in ours_by_seed]
    if not ours_results:
        raise ValueError(f"no comparison found for seeds {list(seeds)} under {runs_dir}")
    return Aggregate(
        seeds=tuple(sorted(ours_by_seed)),
        ours_skills=MeanSd.of([float(r.units) for r in ours_results]),
        ours_intents_lenient=MeanSd.of(
            [float(r.coverage.lenient.intents_covered) for r in ours_results]
        ),
        ours_cost_usd=MeanSd.of(costs or [math.nan]),
        variants=tuple(variants),
        missing=tuple(missing),
    )


def summary(result: Aggregate) -> str:
    lines = [
        f"# Aggregate over seeds {', '.join(map(str, result.seeds))}",
        "",
        f"- our skills: {result.ours_skills}; intents covered (lenient): "
        f"{result.ours_intents_lenient} of 27; teacher cost per library: "
        f"${result.ours_cost_usd.mean:.2f} ± {result.ours_cost_usd.sd:.2f}",
    ]
    if result.missing:
        lines.append(f"- missing runs: {len(result.missing)} (results below use what exists)")
    for v in result.variants:
        lines += [
            "",
            f"## vs {v.label} (seeds {', '.join(map(str, v.seeds))}; OF units {v.baseline_units})",
            "",
            "| metric | ours | Orchestration-Free | ours - OF | same sign | Wilcoxon p |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {METRICS[m]} | {v.ours[m]} | {v.baseline[m]} | {v.difference[m].mean:+.3f} ± "
            f"{v.difference[m].sd:.3f} | {'yes' if v.same_sign[m] else 'no'} | "
            f"{v.wilcoxon_p[m]:.2f} |"
            for m in v.ours
        ]
        lenient = ", ".join(f"{p:.2g}" for p in v.mcnemar_lenient_p)
        strict = ", ".join(f"{p:.2g}" for p in v.mcnemar_strict_p)
        lines += [
            "",
            f"Pre-registered criterion met: {sum(v.criterion_met)}/{len(v.criterion_met)} seeds. "
            f"McNemar p per seed - lenient: {lenient}; strict: {strict}.",
        ]
    n = len(result.seeds)
    lines += [
        "",
        f"Note: with {n} seeds the smallest possible two-sided Wilcoxon p-value is "
        f"{2 / 2**n:.2f}; the per-seed McNemar tests (thousands of paired tickets) carry the "
        "statistical evidence, the seeds show that the direction is stable.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.aggregate", description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--name", default=None)
    args = parser.parse_args(argv)
    settings = Settings()
    result = aggregate(settings.runs_dir, args.seeds)
    name = args.name or "seeds-" + "-".join(map(str, args.seeds))
    directory = settings.runs_dir / "aggregate" / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "aggregate.json").write_text(result.model_dump_json(indent=2), "utf-8")
    (directory / "summary.md").write_text(summary(result), "utf-8")
    print(summary(result))
    print(f"saved to {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Score label-free baselines (clustering) on the coverage-sweep runs.

    python -m sslcs.baseline_sweep [--prefix sweep4b] [--setup v2-embed] [--force]
    python -m sslcs.baseline_sweep --prefix sweep4b --analyse
    python -m sslcs.baseline_sweep --prefix sweep4b --merges configs/merges/bitext.json

For every run ``<prefix>-n<N>-s<S>`` the methods of ``sslcs.eval.baselines`` are built from the
tickets that run read and scored on its dev tickets with the setup's embedding stage. Results go
to ``runs/baselines/label-free/<setup>/<run>.json``; finished runs are skipped. ``--analyse``
(also run at the end) aggregates them into ``runs/aggregate/baselines-<prefix>-<setup>/``.
``--merges`` scores against procedure-level gold intents; ``--split test`` evaluates on the
test split.
"""

import argparse
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Protocol

from sslcs.adapters.datasets import registry
from sslcs.adapters.embed.caching import CachingEmbedder
from sslcs.config import Settings
from sslcs.domain.base import Frozen
from sslcs.eval.baselines import (
    ABLATIONS,
    BASELINES,
    METHODS,
    OURS,
    USES_LABELS,
    MethodScore,
    RunComparison,
    compare_run,
)
from sslcs.eval.merges import merge_items, merged_intents
from sslcs.eval.naming import EVAL_SPLITS, TEST_NOTE, evaluation_name
from sslcs.eval.splits import sample
from sslcs.induce import InductionReport, RunConfig
from sslcs.merges import usable_merges
from sslcs.reroute import is_run, load_library
from sslcs.routing_setups import SETUPS, V2_EMBED
from sslcs.sweep_analysis import DEFAULT_PREFIX, run_name
from sslcs.wiring import build_route_embedder

SIGNIFICANCE: Final = 0.05
EMBEDDING_SETUPS: Final = {name: s for name, s in SETUPS.items() if s.rerank is None}
"""Setups without a re-ranker: clusters have no descriptions a re-ranker could read."""


class MethodSummary(Frozen):
    method: str
    uses_labels: bool
    units: tuple[int, ...]
    lenient: tuple[float, ...]
    strict: tuple[float, ...]
    better_lenient: int
    """Runs where ours is significantly better (exact McNemar, p < 0.05) under lenient scoring."""
    worse_lenient: int
    better_strict: int
    worse_strict: int
    acc: tuple[float, ...] = ()
    """Partition scores of the method's grouping per run (empty if a result predates them)."""
    nmi: tuple[float, ...] = ()
    ari: tuple[float, ...] = ()


class SizeBaselines(Frozen):
    n: int
    seeds: tuple[int, ...]
    methods: tuple[MethodSummary, ...]


class BaselineAnalysis(Frozen):
    prefix: str
    setup: str
    sizes: tuple[SizeBaselines, ...]


def result_path(runs_dir: Path, name: str, run: str) -> Path:
    """``name``: the evaluation's name (``evaluation_name``)."""
    return runs_dir / "baselines" / "label-free" / name / f"{run}.json"


def _significant(p: float) -> bool:
    return p < SIGNIFICANCE


class Comparison(Protocol):
    """One run's scores (``RunComparison``, or a comparison with other methods)."""

    @property
    def n(self) -> int: ...

    @property
    def seed(self) -> int: ...

    def score(self, method: str) -> MethodScore: ...


def summarize[C: Comparison](
    comparisons: Sequence[C], methods: Sequence[str] = METHODS
) -> tuple[SizeBaselines, ...]:
    by_size: dict[int, list[C]] = defaultdict(list)
    for comparison in comparisons:
        by_size[comparison.n].append(comparison)
    sizes: list[SizeBaselines] = []
    for n, group in sorted(by_size.items()):
        group.sort(key=lambda c: c.seed)
        summaries: list[MethodSummary] = []
        for method in methods:
            scores = [c.score(method) for c in group]
            tally = {"better_lenient": 0, "worse_lenient": 0, "better_strict": 0, "worse_strict": 0}
            for score in scores:
                for mode, test in (
                    ("lenient", score.vs_ours_lenient),
                    ("strict", score.vs_ours_strict),
                ):
                    if test is None or not _significant(test.p_value):
                        continue
                    if test.only_first > test.only_second:
                        tally[f"better_{mode}"] += 1
                    elif test.only_second > test.only_first:
                        tally[f"worse_{mode}"] += 1
            partitions = [s.partition for s in scores if s.partition is not None]
            summaries.append(
                MethodSummary(
                    method=method,
                    uses_labels=method in USES_LABELS,
                    units=tuple(s.units for s in scores),
                    lenient=tuple(s.lenient_at_1 for s in scores),
                    strict=tuple(s.strict_at_1 for s in scores),
                    **tally,
                    acc=tuple(p.acc for p in partitions),
                    nmi=tuple(p.nmi for p in partitions),
                    ari=tuple(p.ari for p in partitions),
                )
            )
        sizes.append(
            SizeBaselines(n=n, seeds=tuple(c.seed for c in group), methods=tuple(summaries))
        )
    return tuple(sizes)


def _ms(values: Sequence[float]) -> str:
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.fmean(values):.3f} ± {sd:.3f}"


def _partition(m: MethodSummary) -> str:
    if not m.ari:
        return "- | - | -"
    return " | ".join(f"{statistics.fmean(v):.3f}" for v in (m.acc, m.nmi, m.ari))


def summary(analysis: BaselineAnalysis, title: str = "Label-free baselines on the sweep") -> str:
    lines = [
        f"# {title}",
        "",
        f"Runs: `{analysis.prefix}-*` · router: `{analysis.setup}` (embedding stage) for every "
        "method",
        "",
        "`better/worse`: runs where ours is significantly better / worse (exact McNemar, "
        f"p < {SIGNIFICANCE}); `*` = uses gold labels (reference); `(ablation)` = a variant of "
        "ours. ACC / NMI / ARI: mean partition scores of the method's grouping of the sample "
        "against the gold intents (`-`: the labelled reference, or results saved before they "
        "existed).",
        "",
    ]
    for size in analysis.sizes:
        lines += [
            f"## N = {size.n} (seeds {', '.join(map(str, size.seeds))})",
            "",
            "| method | units | Cov@1 lenient | Cov@1 strict | ours better/worse (lenient) "
            "| ours better/worse (strict) | ACC | NMI | ARI |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for m in size.methods:
            tag = " *" if m.uses_labels else (" (ablation)" if m.method in ABLATIONS else "")
            name = f"{m.method}{tag}"
            vs = "-" if m.method == OURS else f"{m.better_lenient}/{m.worse_lenient}"
            vs_strict = "-" if m.method == OURS else f"{m.better_strict}/{m.worse_strict}"
            units = _ms([float(u) for u in m.units]).replace(".000", "")
            lines.append(
                f"| {name} | {units} | {_ms(m.lenient)} | {_ms(m.strict)} | {vs} | {vs_strict} "
                f"| {_partition(m)} |"
            )
        lines.append("")
    return "\n".join(lines)


def analyse(runs_dir: Path, prefix: str, name: str) -> BaselineAnalysis:
    pattern = run_name(prefix)
    directory = runs_dir / "baselines" / "label-free" / name
    comparisons = [
        RunComparison.model_validate_json(p.read_text("utf-8"))
        for p in sorted(directory.glob(f"{prefix}-n*-s*.json"))
        if pattern.match(p.stem)
    ]
    analysis = BaselineAnalysis(prefix=prefix, setup=name, sizes=summarize(comparisons))
    out = runs_dir / "aggregate" / f"baselines-{prefix}-{name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(analysis.model_dump_json(indent=2), "utf-8")
    (out / "summary.md").write_text(summary(analysis), "utf-8")
    return analysis


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.baseline_sweep", description=__doc__)
    parser.add_argument("--prefix", default=DEFAULT_PREFIX, help="run family (default: sweep)")
    parser.add_argument("--setup", default=V2_EMBED.name, choices=sorted(EMBEDDING_SETUPS))
    parser.add_argument("--force", action="store_true", help="recompute existing results")
    parser.add_argument("--analyse", action="store_true", help="only aggregate saved results")
    parser.add_argument(
        "--merges",
        type=Path,
        default=None,
        help="score against procedure-level gold intents (see python -m sslcs.merges)",
    )
    parser.add_argument(
        "--split", default="dev", choices=EVAL_SPLITS, help="evaluate on (default: dev)"
    )
    args = parser.parse_args(argv)
    pattern = run_name(args.prefix)
    settings = Settings()
    setup = EMBEDDING_SETUPS[args.setup]
    merges = usable_merges(settings, args.merges) if args.merges is not None else None
    name = evaluation_name(setup.name, args.merges, args.split)
    if args.split == "test":
        print(TEST_NOTE, flush=True)
    if not args.analyse:
        directories = [
            d
            for d in sorted((settings.runs_dir / "induction").glob(f"{args.prefix}-n*-s*"))
            if pattern.match(d.name) and is_run(d)
        ]
        todo = [
            d
            for d in directories
            if args.force or not result_path(settings.runs_dir, name, d.name).exists()
        ]
        print(f"{len(todo)} of {len(directories)} runs to evaluate", flush=True)
        if todo:
            corpora = registry.CorpusCache(settings)
            embedder = CachingEmbedder(build_route_embedder(setup))
            for directory in todo:
                match = pattern.match(directory.name)
                assert match is not None
                config = RunConfig.model_validate_json((directory / "config.json").read_text())
                corpus = corpora.get(config.dataset)
                by_id = {item.ticket.ticket_id: item for item in corpus.items}
                splits = corpus.splits
                report = InductionReport.model_validate_json(
                    (directory / "induction.json").read_text()
                )
                if args.split == "test":
                    dev = list(splits.test)
                else:
                    dev = (
                        list(splits.dev)
                        if config.dev_limit is None
                        else sample(splits.dev, config.dev_limit, 0)
                    )
                read = [by_id[t] for t in report.used_tickets]
                intents = corpus.intents
                if merges is not None:
                    if merges.dataset != corpus.name:
                        raise ValueError(
                            f"{directory.name} is a {corpus.name} run; the merges are for "
                            f"{merges.dataset}"
                        )
                    read, dev = merge_items(read, merges), merge_items(dev, merges)
                    intents = merged_intents(intents, merges)
                comparison = compare_run(
                    run=directory.name,
                    n=int(match.group(1)),
                    seed=int(match.group(2)),
                    library=load_library(directory),
                    sample=read,
                    dev=dev,
                    embedder=embedder,
                    config=setup.router,
                    all_intents=intents,
                )
                path = result_path(settings.runs_dir, name, directory.name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(comparison.model_dump_json(indent=2), "utf-8")
                ours = comparison.score(OURS)
                best = max((comparison.score(m) for m in BASELINES), key=lambda m: m.lenient_at_1)
                print(
                    f"{directory.name}: ours {ours.lenient_at_1:.3f}/{ours.strict_at_1:.3f}, "
                    f"best label-free baseline {best.method} "
                    f"{best.lenient_at_1:.3f}/{best.strict_at_1:.3f} (lenient/strict)",
                    flush=True,
                )
    analysis = analyse(settings.runs_dir, args.prefix, name)
    print(summary(analysis))
    return 0


if __name__ == "__main__":
    sys.exit(main())

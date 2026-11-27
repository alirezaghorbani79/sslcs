"""LLM intent-discovery baselines on the coverage sweep.

    python -m sslcs.llm_baselines [--prefix sweep4b] [--setup v2-embed] [--runs NAME ...] [--force]
    python -m sslcs.llm_baselines --prefix sweep4b --analyse

The baselines use the same teacher on exactly the tickets each run read:

* ``llm-intent`` - the teacher groups all tickets by intent in one prompt, with no number of groups
  and no skill writing (``sslcs.baselines.llm_grouping``);
* ``idas`` - IDAS-style: teacher labels, then clustering with k = the run's number of skills
  (``sslcs.baselines.idas``);
* ``idas-auto`` - the same labels and representation, k chosen by silhouette.

Each is routed with the setup's embedding stage and scored like ``sslcs.baseline_sweep``, alongside
``ours`` and ``ours-evidence`` (the skills' grouping without the teacher's texts). Results go to
``runs/baselines/llm/<setup>/<run>.json``; finished runs are skipped. ``--analyse`` (also run at the
end) aggregates them into ``runs/aggregate/llm-baselines-<prefix>-<setup>/``. ``--merges`` and
``--split test`` work as in ``sslcs.baseline_sweep``.
"""

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from sslcs.adapters.datasets import registry
from sslcs.adapters.embed.caching import CachingEmbedder
from sslcs.application.routing import Router, RouterConfig, TicketRouter, skill_unit
from sslcs.application.teacher import Teacher
from sslcs.baseline_sweep import BaselineAnalysis, summarize, summary
from sslcs.baselines import idas
from sslcs.baselines.clustering import choose_k, cluster_units
from sslcs.baselines.llm_grouping import group_by_intent, grouping_units
from sslcs.config import Settings
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.library import SkillLibrary
from sslcs.eval.baselines import (
    OURS,
    MethodScore,
    auto_candidates,
    evidence_units,
    score_methods,
)
from sslcs.eval.coverage import UnitIntent, map_skill_intents, map_unit_intents
from sslcs.eval.data import LabeledTicket, gold_intents, tickets
from sslcs.eval.merges import merge_items, merged_intents
from sslcs.eval.naming import EVAL_SPLITS, TEST_NOTE, evaluation_name
from sslcs.eval.splits import sample
from sslcs.induce import InductionReport, RunConfig
from sslcs.merges import usable_merges
from sslcs.reroute import is_run, load_library
from sslcs.routing_setups import SETUPS, V2_EMBED
from sslcs.sweep_analysis import DEFAULT_PREFIX, run_name
from sslcs.wiring import build_route_embedder, build_teacher

LLM_METHODS: Final = (OURS, "ours-evidence", "llm-intent", "idas", "idas-auto")
TITLE: Final = "LLM intent-discovery baselines on the sweep"
EMBEDDING_SETUPS: Final = {name: s for name, s in SETUPS.items() if s.rerank is None}


class LlmRunComparison(Frozen):
    run: str
    n: int
    seed: int
    skills: int
    idas_neighbours: int
    """The smoothing n' IDAS chose (by silhouette)."""
    idas_auto_k: int
    """The k ``idas-auto`` chose (by silhouette)."""
    teacher_cost_usd: float
    """What producing this run's baseline answers cost (made now or replayed from the cache)."""
    methods: tuple[MethodScore, ...]

    def score(self, method: str) -> MethodScore:
        return next(m for m in self.methods if m.method == method)


def compare_llm_run(
    *,
    run: str,
    n: int,
    seed: int,
    library: SkillLibrary,
    sample: Sequence[LabeledTicket],
    dev: Sequence[LabeledTicket],
    embedder: CachingEmbedder,
    config: RouterConfig,
    all_intents: Sequence[str],
    teacher: Teacher,
) -> LlmRunComparison:
    sample_tickets = tickets(sample)
    texts = {t.ticket_id: t.text for t in sample_tickets}
    sample_gold = gold_intents(sample)
    skills = len(library.active())
    k = min(skills, len(sample)) if skills else 1

    skill_mapping = map_skill_intents(library, sample_gold)
    skill_evidence: dict[str, Sequence[TicketId]] = {
        s.skill_id: s.provenance.evidence for s in library.active()
    }
    groupings: dict[str, Mapping[str, Sequence[TicketId]]] = {
        OURS: skill_evidence,
        "ours-evidence": skill_evidence,
    }
    plan: dict[str, tuple[TicketRouter, Mapping[str, UnitIntent]]] = {
        OURS: (
            Router(
                [skill_unit(s, texts, config.max_exemplars) for s in library.active()],
                embedder,
                config,
            ),
            skill_mapping,
        ),
        "ours-evidence": (
            Router(
                evidence_units(library, texts, config.max_exemplars or len(sample)),
                embedder,
                config,
            ),
            skill_mapping,
        ),
    }

    units, evidence = grouping_units(group_by_intent(teacher, sample_tickets), prefix="llm-intent-")
    plan["llm-intent"] = (Router(units, embedder, config), map_unit_intents(evidence, sample_gold))
    groupings["llm-intent"] = evidence

    labels = idas.label_tickets(teacher, embedder, sample_tickets, k, seed=seed).labels
    neighbours, partition = idas.cluster(embedder, sample_tickets, labels, k, seed=seed)
    vectors = idas.representation(embedder, sample_tickets, labels, neighbours)
    auto_k, auto_partition = choose_k(vectors, auto_candidates(len(sample)), seed=seed)
    for name, clusters in (("idas", partition), ("idas-auto", auto_partition)):
        units, evidence = cluster_units(sample_tickets, clusters, prefix=f"{name}-")
        plan[name] = (Router(units, embedder, config), map_unit_intents(evidence, sample_gold))
        groupings[name] = evidence

    scores = score_methods(
        LLM_METHODS, plan, groupings, sample=sample, dev=dev, all_intents=all_intents
    )
    cost = sum(t.total_usage.cost_usd or 0.0 for t in teacher.meter.summary().values())
    return LlmRunComparison(
        run=run,
        n=n,
        seed=seed,
        skills=skills,
        idas_neighbours=neighbours,
        idas_auto_k=auto_k,
        teacher_cost_usd=round(cost, 4),
        methods=scores,
    )


def result_path(runs_dir: Path, name: str, run: str) -> Path:
    """``name``: the evaluation's name (``evaluation_name``)."""
    return runs_dir / "baselines" / "llm" / name / f"{run}.json"


def analyse(runs_dir: Path, prefix: str, name: str) -> BaselineAnalysis:
    pattern = run_name(prefix)
    directory = runs_dir / "baselines" / "llm" / name
    comparisons = [
        LlmRunComparison.model_validate_json(p.read_text("utf-8"))
        for p in sorted(directory.glob(f"{prefix}-n*-s*.json"))
        if pattern.match(p.stem)
    ]
    analysis = BaselineAnalysis(
        prefix=prefix, setup=name, sizes=summarize(comparisons, LLM_METHODS)
    )
    out = runs_dir / "aggregate" / f"llm-baselines-{prefix}-{name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(analysis.model_dump_json(indent=2), "utf-8")
    cost = sum(c.teacher_cost_usd for c in comparisons)
    (out / "summary.md").write_text(
        summary(analysis, TITLE) + f"\nTeacher cost of the baselines: ${cost:.2f}\n", "utf-8"
    )
    return analysis


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.llm_baselines", description=__doc__)
    parser.add_argument("--prefix", default=DEFAULT_PREFIX, help="run family (default: sweep)")
    parser.add_argument("--setup", default=V2_EMBED.name, choices=sorted(EMBEDDING_SETUPS))
    parser.add_argument("--runs", nargs="+", default=None, help="only these runs (by name)")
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
            if pattern.match(d.name) and is_run(d) and (args.runs is None or d.name in args.runs)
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
                report = InductionReport.model_validate_json(
                    (directory / "induction.json").read_text()
                )
                if args.split == "test":
                    dev = list(corpus.splits.test)
                else:
                    dev = (
                        list(corpus.splits.dev)
                        if config.dev_limit is None
                        else sample(corpus.splits.dev, config.dev_limit, 0)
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
                comparison = compare_llm_run(
                    run=directory.name,
                    n=int(match.group(1)),
                    seed=int(match.group(2)),
                    library=load_library(directory),
                    sample=read,
                    dev=dev,
                    embedder=embedder,
                    config=setup.router,
                    all_intents=intents,
                    teacher=build_teacher(settings),
                )
                path = result_path(settings.runs_dir, name, directory.name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(comparison.model_dump_json(indent=2), "utf-8")
                cells = ", ".join(
                    f"{m.method} {m.lenient_at_1:.3f}/{m.strict_at_1:.3f}"
                    for m in comparison.methods
                )
                print(
                    f"{directory.name}: {cells} (lenient/strict; teacher "
                    f"${comparison.teacher_cost_usd:.2f})",
                    flush=True,
                )
    analysis = analyse(settings.runs_dir, args.prefix, name)
    print(summary(analysis, TITLE))
    return 0


if __name__ == "__main__":
    sys.exit(main())

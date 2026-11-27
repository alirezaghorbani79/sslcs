"""Induce a skill library from raw tickets and measure its coverage.

    python -m sslcs.induce --n 100 --seed 0 --gap-rounds 1 --name prelim [--dataset banking77]

Outputs ``runs/induction/<name>/``: the skills (YAML + Markdown), the tool catalog, per-round
reports, teacher usage, and coverage on the dev split.

For corpora that record agent actions (ABCD), ``--catalog`` uses the corpus's own tool catalog,
``--policy`` shows its written guidelines, ``--skill-input dialogues`` writes each skill from the
past conversations, and ``--policy --imagine N`` induces from N requests the teacher imagines from
the guidelines (no ticket is read, so coverage is undefined; use ``python -m sslcs.procedures``).
"""

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from sslcs.adapters.datasets import registry
from sslcs.adapters.skill_yaml import write_skill
from sslcs.application.budget import TaskUsage
from sslcs.application.induction.pipeline import (
    InductionConfig,
    InductionPipeline,
    InductionResult,
    RoundReport,
)
from sslcs.application.induction.steps import DIALOGUE, imagine_requests
from sslcs.application.routing import SkillRouter
from sslcs.config import Settings
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.library import LibraryIssue
from sslcs.domain.render import to_markdown
from sslcs.domain.ticket import Ticket
from sslcs.eval.coverage import CoverageReport, evaluate_coverage, map_skill_intents
from sslcs.eval.data import LabeledTicket, gold_intents, tickets
from sslcs.eval.splits import Splits, sample
from sslcs.ports.embedder import Embedder
from sslcs.wiring import build_embedder, build_teacher


class InductionReport(Frozen):
    rounds: tuple[RoundReport, ...]
    used_tickets: tuple[TicketId, ...]
    teacher_usage: dict[str, TaskUsage]
    library_issues: tuple[LibraryIssue, ...]
    requests: tuple[Ticket, ...] = ()
    """Requests split off compound tickets (skill evidence may name them)."""


class RunConfig(Frozen):
    name: str
    dataset: str
    n: int
    seed: int
    gap_pool: int
    dev_limit: int | None
    teacher_model: str
    embed_model: str
    induction: InductionConfig
    fixed_catalog: bool = False
    """The corpus's own tool catalog was given instead of one the teacher proposes."""
    policy: bool = False
    """The corpus's written guidelines were shown when writing skills."""
    imagined: int = 0
    """Requests imagined from the guidelines and induced from instead of tickets."""
    placed: Literal["", "real", "imagined"] = ""
    """Messages placed into the skills of a guidelines-only base run (``sslcs.place``)."""
    base_run: str | None = None
    """The run this one was derived from (``sslcs.place``)."""
    guidelines_holdout: float = 0.0
    """Share of the guidelines' documented procedures removed (seeded by ``seed``)."""
    guidelines_corrupt: float = 0.0
    """The seeded share of documented procedures made wrong (``abcd.corrupt_guidelines``)."""
    repaired: Literal["", "verified", "unverified", "extra", "paths"] = ""
    """Skills repaired against recorded agent actions (``sslcs.trace_repair``)."""
    repair_traces: int = 0
    """Recorded build conversations the repair used."""


def with_dialogues(items: Sequence[LabeledTicket]) -> list[Ticket]:
    """The tickets with their past conversations attached for skill writing (no intent labels)."""
    return [
        item.ticket.model_copy(
            update={"metadata": {**item.ticket.metadata, DIALOGUE: item.dialogue}}
        )
        for item in items
    ]


def run_dataset(directory: Path) -> str:
    """The corpus a run was induced from (recorded in its ``config.json``)."""
    return RunConfig.model_validate_json((directory / "config.json").read_text("utf-8")).dataset


def choose_tickets(
    splits: Splits, n: int, gap_pool: int, seed: int
) -> tuple[list[LabeledTicket], list[LabeledTicket]]:
    """Initial sample and gap-search pool: disjoint, both from the build split, seeded."""
    initial = sample(splits.build, n, seed)
    chosen = {item.ticket.ticket_id for item in initial}
    rest = [item for item in splits.build if item.ticket.ticket_id not in chosen]
    pool = sample(rest, min(gap_pool, len(rest)), seed + 1)
    return initial, pool


def evaluate(
    result: InductionResult,
    embedder: Embedder,
    dev: Sequence[LabeledTicket],
    labelled: Sequence[LabeledTicket],
    *,
    threshold: float,
    all_intents: Sequence[str],
) -> CoverageReport:
    """Coverage of the library on ``dev``; ``labelled``: every ticket shown to the teacher."""
    router = SkillRouter(result.library.active(), embedder)
    routes = router.route(tickets(dev))
    intents = map_skill_intents(result.library, gold_intents(labelled))
    return evaluate_coverage(
        routes, gold_intents(dev), intents, threshold=threshold, all_intents=all_intents
    )


def write_run(
    directory: Path,
    config: RunConfig,
    result: InductionResult,
    coverage: CoverageReport,
    imagined: Sequence[Ticket] = (),
) -> None:
    """``imagined``: requests induced from instead of tickets; saved with the split requests so
    that routing finds their texts."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(config.model_dump_json(indent=2), encoding="utf-8")
    (directory / "catalog.json").write_text(result.catalog.model_dump_json(indent=2), "utf-8")
    skills_dir = directory / "skills"
    for skill in result.library.skills:
        write_skill(skill, skills_dir / f"{skill.skill_id}.yaml")
        (skills_dir / f"{skill.skill_id}.md").write_text(to_markdown(skill), encoding="utf-8")
    report = InductionReport(
        rounds=result.rounds,
        used_tickets=result.used_tickets,
        teacher_usage=result.teacher_usage,
        library_issues=tuple(result.library.issues()),
        requests=(*result.requests, *imagined),
    )
    (directory / "induction.json").write_text(report.model_dump_json(indent=2), "utf-8")
    (directory / "coverage.json").write_text(coverage.model_dump_json(indent=2), "utf-8")
    (directory / "summary.md").write_text(summary(config, result, coverage), encoding="utf-8")


def summary(config: RunConfig, result: InductionResult, coverage: CoverageReport) -> str:
    usage_calls = sum(u.calls for u in result.teacher_usage.values())
    cached = sum(u.cached_calls for u in result.teacher_usage.values())
    cost = sum(u.usage.cost_usd or 0.0 for u in result.teacher_usage.values())
    total_cost = sum(u.total_usage.cost_usd or 0.0 for u in result.teacher_usage.values())
    lines = [
        f"# Induction run `{config.name}`",
        "",
        f"- dataset: {config.dataset}, initial sample n={config.n}, seed={config.seed}, "
        f"gap rounds={config.induction.gap_rounds}",
        f"- teacher: {config.teacher_model}; embedder: {config.embed_model}",
        f"- teacher calls: {usage_calls + cached} ({usage_calls} made now, {cached} replayed "
        f"from cache); cost of producing this library ${total_cost:.2f} "
        f"(spent by this run ${cost:.2f})",
        f"- tools in catalog: {len(result.catalog.tools)}"
        + (" (the corpus's own)" if config.fixed_catalog else ""),
        f"- written guidelines shown: {'yes' if config.policy else 'no'}"
        + (
            f" ({config.guidelines_holdout:.0%} of the documented procedures removed)"
            if config.guidelines_holdout
            else f" ({config.guidelines_corrupt:.0%} of the documented procedures made wrong)"
            if config.guidelines_corrupt
            else ""
        )
        + f"; skills written from {config.induction.skill_input}",
    ]
    if config.imagined:
        lines.append(
            f"- induced from {config.imagined} requests imagined from the guidelines; no ticket "
            "was read. Coverage needs labelled evidence and is not defined here: use "
            "`python -m sslcs.procedures`."
        )
    lines += [
        "",
        "## Rounds",
        "",
        "| round | kind | tickets | groups | created | failed | enriched | merged |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r.index} | {r.kind} | {r.tickets} | {r.groups} | {len(r.created)} | "
        f"{len(r.failed)} | {len(r.enriched)} | {sum(m.merged for m in r.merges)} |"
        for r in result.rounds
    ]
    strict, lenient = coverage.strict, coverage.lenient
    lines += [
        "",
        f"## Coverage on dev ({coverage.tickets} tickets)",
        "",
        f"Skills: {coverage.units}. Unrouted (best score < {coverage.threshold}): "
        f"{coverage.unrouted_rate:.3f}. Lenient = every intent with at least "
        f"{coverage.lenient_share:.0%} of a skill's evidence.",
        "",
        "| mapping | intents covered | "
        + " | ".join(f"Coverage@{k}" for k in strict.coverage_at)
        + " | MRR |",
        "|---|---|" + "---|" * len(strict.coverage_at) + "---|",
    ]
    for label, scores in (("strict", strict), ("lenient", lenient)):
        cells = " | ".join(f"{v:.3f}" for v in scores.coverage_at.values())
        lines.append(
            f"| {label} | {scores.intents_covered}/{coverage.intents_total} | {cells} | "
            f"{scores.mrr:.3f} |"
        )
    for label, scores in (("strict", strict), ("lenient", lenient)):
        if scores.missing_intents:
            lines.append(f"\nMissing intents ({label}): {', '.join(scores.missing_intents)}")
    lines += [
        "",
        "## Skills",
        "",
        "| skill | majority intent | purity | lenient intents | evidence |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {m.unit_id} | {m.intent} | {m.purity:.2f} | {', '.join(m.intents)} | {m.evidence} |"
        for m in coverage.unit_intents.values()
    ]
    return "\n".join(lines) + "\n"


def _progress(message: str) -> None:
    print(message, flush=True)  # visible immediately even when output goes to a log file


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m sslcs.induce", description=__doc__)
    parser.add_argument("--dataset", default=registry.DEFAULT, choices=registry.NAMES)
    parser.add_argument("--n", type=int, default=100, help="initial sample size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gap-rounds", type=int, default=1)
    parser.add_argument("--gap-sample", type=int, default=80, help="tickets per gap round")
    parser.add_argument("--gap-pool", type=int, default=2000, help="build tickets searched")
    parser.add_argument("--threshold", type=float, default=None, help="routing threshold")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dev-limit", type=int, default=None, help="evaluate on a dev sample")
    parser.add_argument("--name", default=None)
    parser.add_argument(
        "--discovery",
        action="store_true",
        help="audit proposed groups and place left-over tickets (rare requests)",
    )
    parser.add_argument(
        "--refine",
        action="store_true",
        help="split groups whose tickets need different resolutions (granularity)",
    )
    parser.add_argument(
        "--catalog", action="store_true", help="use the corpus's own tool catalog (ABCD)"
    )
    parser.add_argument(
        "--policy", action="store_true", help="show the corpus's written guidelines (ABCD)"
    )
    parser.add_argument(
        "--skill-input",
        choices=["tickets", "dialogues"],
        default="tickets",
        help="write skills from the tickets or from their whole past conversations (ABCD)",
    )
    parser.add_argument(
        "--imagine",
        type=int,
        default=None,
        help="guidelines-only control: induce from N requests imagined from the guidelines "
        "(needs --catalog and --policy; reads no ticket)",
    )
    parser.add_argument(
        "--guidelines-holdout",
        type=float,
        default=0.0,
        help="incomplete guidelines: remove the documented steps of this seeded share of the "
        "procedures, keeping their titles (needs --policy; ABCD)",
    )
    parser.add_argument(
        "--guidelines-corrupt",
        type=float,
        default=0.0,
        help="wrong guidelines: in this seeded share of the procedures (the same draw as the "
        "holdout), replace one button and add an obsolete step (needs --policy; ABCD)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.imagine is not None and (args.imagine < 1 or not (args.catalog and args.policy)):
        parser.error("--imagine N needs N >= 1, --catalog and --policy")
    if args.guidelines_holdout and not (args.policy and 0 < args.guidelines_holdout < 1):
        parser.error("--guidelines-holdout F needs --policy and 0 < F < 1")
    if args.guidelines_corrupt and not (
        args.policy and 0 < args.guidelines_corrupt < 1 and not args.guidelines_holdout
    ):
        parser.error("--guidelines-corrupt F needs --policy, 0 < F < 1 and no holdout")

    settings = Settings()
    induction = InductionConfig(
        gap_rounds=args.gap_rounds,
        gap_sample_size=args.gap_sample,
        workers=args.workers,
        audit_groups=args.discovery,
        place_leftovers=args.discovery,
        refine_groups=args.refine,
        skill_input=args.skill_input,
        backend_guidance=False,  # the τ-bench backend advice does not fit these catalogs
    )
    if args.threshold is not None:
        induction = induction.model_copy(update={"route_threshold": args.threshold})
    name = args.name or datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    config = RunConfig(
        name=name,
        dataset=args.dataset,
        n=args.n,
        seed=args.seed,
        gap_pool=args.gap_pool,
        dev_limit=args.dev_limit,
        teacher_model=settings.teacher_model,
        embed_model=settings.embed_model,
        induction=induction,
        fixed_catalog=args.catalog,
        policy=args.policy,
        imagined=args.imagine or 0,
        guidelines_holdout=args.guidelines_holdout,
        guidelines_corrupt=args.guidelines_corrupt,
    )

    corpus = registry.load(args.dataset, settings)
    items, splits = corpus.items, corpus.splits
    if args.skill_input == "dialogues" and not all(item.dialogue for item in splits.build):
        parser.error(f"{args.dataset} has no past conversations to write skills from")
    catalog = registry.tool_catalog(args.dataset, settings) if args.catalog else None
    guidelines = (
        registry.policy(
            args.dataset,
            settings,
            holdout=args.guidelines_holdout,
            seed=args.seed,
            corrupt=args.guidelines_corrupt,
        )
        if args.policy
        else None
    )
    initial, pool = choose_tickets(splits, args.n, args.gap_pool, args.seed)
    dev = list(splits.dev) if args.dev_limit is None else sample(splits.dev, args.dev_limit, 0)

    embedder = build_embedder(settings)
    teacher = build_teacher(settings)
    pipeline = InductionPipeline(teacher, embedder, induction, progress=_progress)
    imagined: list[Ticket] = []
    if args.imagine is not None and catalog is not None and guidelines is not None:
        imagined = imagine_requests(teacher, guidelines, catalog, args.imagine, seed=args.seed)
        initial, pool = [], []  # no ticket is read
        shown_tickets: list[Ticket] = imagined
    elif args.skill_input == "dialogues":
        shown_tickets = with_dialogues(initial)
    else:
        shown_tickets = tickets(initial)  # labels stripped here
    pool_tickets = with_dialogues(pool) if args.skill_input == "dialogues" else tickets(pool)
    result = pipeline.run(shown_tickets, pool_tickets, catalog=catalog, policy=guidelines)

    shown = set(result.used_tickets)
    labelled = [item for item in (*initial, *pool) if item.ticket.ticket_id in shown]
    all_intents = sorted({item.intent for item in items})
    coverage = evaluate(
        result,
        embedder,
        dev,
        labelled,
        threshold=induction.route_threshold,
        all_intents=all_intents,
    )

    directory = settings.runs_dir / "induction" / name
    write_run(directory, config, result, coverage, imagined)
    print()
    print(summary(config, result, coverage))
    print(f"run saved to {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""The operator-feedback loop on an induced library.

    python -m sslcs.feedback --run sweep4b-n100-s0 --rounds 5 --batch 200 --name fb-n100-s0

Starting from a finished induction run, each round routes a fresh batch of unseen build tickets,
lets a simulated operator label the misrouted ones, has the teacher propose skill patches, and
publishes the patches the regression gate accepts (the regression set is a frozen sample of other
build tickets). The dev split is only used to report error and regression rates per round.

Output (``runs/feedback/<name>/``): ``round-<k>/skills/*.yaml`` and ``round-<k>/catalog.json`` per
library version (round 0 = the starting library), ``rounds.json`` and ``summary.md``. Finished
rounds are skipped.
"""

import argparse
import random
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from sslcs.adapters.datasets import registry
from sslcs.adapters.embed.caching import CachingEmbedder
from sslcs.adapters.skill_yaml import read_skill, write_skill
from sslcs.application.refinement.gate import RegressionGate
from sslcs.application.refinement.loop import FeedbackLoop, RoundReport
from sslcs.application.refinement.operator import RoutingOperator, intent_owners
from sslcs.application.routing import TicketRouter
from sslcs.application.routing_setup import RoutingSetup, make_router
from sslcs.config import Settings
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.library import SkillLibrary
from sslcs.domain.tools import ToolCatalog
from sslcs.eval.data import LabeledTicket, gold_intents, tickets
from sslcs.induce import InductionReport, run_dataset
from sslcs.ports.embedder import Embedder
from sslcs.reroute import load_library
from sslcs.routing_setups import SETUPS, V2_EMBED
from sslcs.wiring import build_route_embedder, build_teacher

EMBEDDING_SETUPS: Final = {name: s for name, s in SETUPS.items() if s.rerank is None}


class FeedbackConfig(Frozen):
    name: str
    run: str
    dataset: str
    rounds: int
    batch: int
    regression: int
    seed: int
    tolerance: float
    setup: str


class RoundMetrics(Frozen):
    index: int
    skills: int
    dev_error: float
    """1 - lenient Coverage@1 on the dev split after this round."""
    dev_regression: float
    """Share of dev tickets correct after the previous round that this round made wrong."""
    report: RoundReport | None
    """``None`` for round 0 (the starting library)."""


class FeedbackRun(Frozen):
    config: FeedbackConfig
    rounds: tuple[RoundMetrics, ...]


def correctness(
    router: TicketRouter,
    library: SkillLibrary,
    cases: Sequence[LabeledTicket],
    gold: Mapping[TicketId, str],
) -> dict[TicketId, bool]:
    """Per case: does the best skill handle the case's gold intent (lenient mapping)?"""
    owners = intent_owners(library, gold)
    routes = router.route(tickets(cases))
    by_id = {c.ticket.ticket_id: c.intent for c in cases}
    return {
        r.ticket_id: r.top is not None and r.top.unit_id in owners.get(by_id[r.ticket_id], [])
        for r in routes
    }


def error_slope(errors: Sequence[float]) -> float:
    """Least-squares slope of the error rate per round (negative = the loop improves)."""
    if len(errors) < 2:
        return 0.0
    xs = list(range(len(errors)))
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(errors)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, errors, strict=True))
    return numerator / sum((x - mean_x) ** 2 for x in xs)


def save_version(directory: Path, library: SkillLibrary, catalog: ToolCatalog) -> None:
    skills = directory / "skills"
    skills.mkdir(parents=True, exist_ok=True)
    for skill in library.skills:
        write_skill(skill, skills / f"{skill.skill_id}.yaml")
    (directory / "catalog.json").write_text(catalog.model_dump_json(indent=2), "utf-8")


def load_version(directory: Path) -> tuple[SkillLibrary, ToolCatalog]:
    library = SkillLibrary(
        skills=tuple(read_skill(p) for p in sorted((directory / "skills").glob("*.yaml")))
    )
    catalog = ToolCatalog.model_validate_json((directory / "catalog.json").read_text("utf-8"))
    return library, catalog


def batches(
    pool: Sequence[LabeledTicket], regression: int, batch: int, rounds: int, seed: int
) -> tuple[list[LabeledTicket], list[list[LabeledTicket]]]:
    """A frozen regression set and one feedback batch per round, all disjoint."""
    needed = regression + batch * rounds
    if needed > len(pool):
        raise ValueError(f"need {needed} unused build tickets, only {len(pool)} available")
    drawn = random.Random(seed).sample(list(pool), needed)
    return drawn[:regression], [
        drawn[regression + i * batch : regression + (i + 1) * batch] for i in range(rounds)
    ]


def summary(run: FeedbackRun) -> str:
    errors = [r.dev_error for r in run.rounds]
    lines = [
        f"# Feedback run `{run.config.name}`",
        "",
        f"Library: `{run.config.run}` ({run.config.dataset}) · {len(run.rounds) - 1} rounds of "
        f"{run.config.batch} build tickets · regression set {run.config.regression} build tickets "
        f"· gate tolerance {run.config.tolerance} · router `{run.config.setup}`",
        "",
        "| round | skills | labels | proposed | accepted | dev error | dev regression |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in run.rounds:
        rep = r.report
        lines.append(
            f"| {r.index} | {r.skills} | {rep.labels if rep else '-'} | "
            f"{rep.proposed if rep else '-'} | {rep.accepted if rep else '-'} | "
            f"{r.dev_error:.3f} | {r.dev_regression:.3f} |"
        )
    lines += ["", f"Error slope per round: {error_slope(errors):+.4f}"]
    return "\n".join(lines) + "\n"


def run_feedback(
    config: FeedbackConfig, settings: Settings, embedder: Embedder, setup: RoutingSetup
) -> FeedbackRun:
    source = settings.runs_dir / "induction" / config.run
    corpus = registry.load(run_dataset(source), settings)
    report = InductionReport.model_validate_json((source / "induction.json").read_text("utf-8"))
    used = set(report.used_tickets)
    pool = [i for i in corpus.splits.build if i.ticket.ticket_id not in used]
    regression_set, stream = batches(
        pool, config.regression, config.batch, config.rounds, config.seed
    )
    build_gold = gold_intents(corpus.splits.build)
    texts = {i.ticket.ticket_id: i.ticket.text for i in corpus.splits.build}
    all_tickets = {i.ticket.ticket_id: i.ticket for i in corpus.items}
    dev = list(corpus.splits.dev)

    def router_for(library: SkillLibrary) -> TicketRouter:
        return make_router(setup, library.active(), embedder, exemplars=texts)

    gate = RegressionGate(
        lambda lib: correctness(router_for(lib), lib, regression_set, build_gold), config.tolerance
    )
    directory = settings.runs_dir / "feedback" / config.name
    start = directory / "round-0"
    if not (start / "catalog.json").exists():
        catalog = ToolCatalog.model_validate_json((source / "catalog.json").read_text("utf-8"))
        save_version(start, load_library(source), catalog)
    library, catalog = load_version(start)
    loop = FeedbackLoop(
        build_teacher(settings),
        router_for,
        RoutingOperator(build_gold),
        gate,
        catalog=catalog,
        tickets=all_tickets,
        progress=lambda m: print(m, flush=True),
    )
    previous = correctness(router_for(library), library, dev, build_gold)
    metrics = [
        RoundMetrics(
            index=0,
            skills=len(library.active()),
            dev_error=round(1 - statistics.fmean(previous.values()), 4),
            dev_regression=0.0,
            report=None,
        )
    ]
    reports_path = directory / "reports"
    for index, batch in enumerate(stream, start=1):
        round_dir = directory / f"round-{index}"
        report_file = reports_path / f"round-{index}.json"
        if report_file.exists() and (round_dir / "catalog.json").exists():
            library, catalog = load_version(round_dir)
            round_report = RoundReport.model_validate_json(report_file.read_text("utf-8"))
            print(f"round {index}: already done", flush=True)
        else:
            library, round_report = loop.run_round(index, library, [i.ticket for i in batch])
            catalog = loop.catalog
            save_version(round_dir, library, catalog)
            reports_path.mkdir(parents=True, exist_ok=True)
            report_file.write_text(round_report.model_dump_json(indent=2), "utf-8")
        current = correctness(router_for(library), library, dev, build_gold)
        broken = sum(previous[t] and not current[t] for t in current)
        metrics.append(
            RoundMetrics(
                index=index,
                skills=len(library.active()),
                dev_error=round(1 - statistics.fmean(current.values()), 4),
                dev_regression=round(broken / max(1, sum(previous.values())), 4),
                report=round_report,
            )
        )
        previous = current
    run = FeedbackRun(config=config, rounds=tuple(metrics))
    (directory / "rounds.json").write_text(run.model_dump_json(indent=2), "utf-8")
    (directory / "summary.md").write_text(summary(run), "utf-8")
    return run


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.feedback", description=__doc__)
    parser.add_argument("--run", required=True, help="an induction run in runs/induction")
    parser.add_argument("--name", required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--batch", type=int, default=200, help="feedback tickets per round")
    parser.add_argument("--regression", type=int, default=500, help="frozen regression set size")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--setup", default=V2_EMBED.name, choices=sorted(EMBEDDING_SETUPS))
    args = parser.parse_args(argv)
    settings = Settings()
    setup = EMBEDDING_SETUPS[args.setup]
    source = settings.runs_dir / "induction" / args.run
    config = FeedbackConfig(
        name=args.name,
        run=args.run,
        dataset=run_dataset(source),
        rounds=args.rounds,
        batch=args.batch,
        regression=args.regression,
        seed=args.seed,
        tolerance=args.tolerance,
        setup=setup.name,
    )
    run = run_feedback(config, settings, CachingEmbedder(build_route_embedder(setup)), setup)
    print(summary(run))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Re-evaluate finished induction runs with another routing setup (no teacher calls).

    python -m sslcs.reroute --setup v2 [--runs 'sweep-*'] [--force]
    python -m sslcs.reroute --setup v2 --status

Each run's saved library is routed over the same dev tickets as at induction time, and the
coverage is written next to the original as ``coverage-<setup>.json`` (``routing-<setup>.json``
records the router's own cost). Finished runs are skipped, and every re-ranking decision is
appended to ``rerank-<setup>.jsonl`` as it is made, so an interrupted run resumes without asking
the model again.

``--merges configs/merges/<dataset>.json`` scores against procedure-level gold intents
(``coverage-<setup>+<file name>.json``), reusing the saved re-ranking decisions. ``--split test``
evaluates on the test split (``coverage-<setup>@test.json``).
"""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from sslcs.adapters.choice_log import JsonlChoiceLog
from sslcs.adapters.datasets import registry
from sslcs.adapters.skill_yaml import read_skill
from sslcs.application.rerank import CachedReranker, Reranker
from sslcs.application.routing_setup import RoutingSetup, make_router
from sslcs.config import Settings
from sslcs.domain.base import Frozen
from sslcs.domain.library import SkillLibrary
from sslcs.eval.coverage import CoverageReport, evaluate_coverage, map_skill_intents
from sslcs.eval.data import LabeledTicket, gold_intents, tickets
from sslcs.eval.merges import IntentMerges, merge_items, merged_intents
from sslcs.eval.naming import EVAL_SPLITS, TEST_NOTE, EvalSplit, evaluation_name
from sslcs.eval.splits import Splits, sample
from sslcs.induce import InductionReport, RunConfig, run_dataset
from sslcs.merges import usable_merges
from sslcs.ports.embedder import Embedder
from sslcs.routing_setups import SETUPS
from sslcs.wiring import build_reranker, build_route_embedder


class RoutingCost(Frozen):
    run: str
    setup: RoutingSetup
    tickets: int
    reranked: int
    """Tickets whose embedding ranking the re-ranker changed."""
    reranker_calls: int
    reranker_cached: int = 0
    """Re-ranking decisions replayed from the run's decision log (not asked again)."""
    seconds: float
    """Wall time of the invocation that finished the run (short if it resumed from the log)."""


def load_library(directory: Path) -> SkillLibrary:
    return SkillLibrary(
        skills=tuple(read_skill(p) for p in sorted((directory / "skills").glob("*.yaml")))
    )


def is_run(directory: Path) -> bool:
    return all((directory / f).exists() for f in ("config.json", "induction.json", "skills"))


def reevaluate(
    directory: Path,
    setup: RoutingSetup,
    items: Sequence[LabeledTicket],
    splits: Splits,
    *,
    embedder: Embedder,
    reranker: Reranker | None = None,
    merges: IntentMerges | None = None,
    split: EvalSplit = "dev",
) -> tuple[CoverageReport, RoutingCost]:
    """Route the run's dev (or test) tickets with ``setup`` and score them; with ``merges``,
    against procedure-level gold intents (``sslcs.eval.merges``)."""
    config = RunConfig.model_validate_json((directory / "config.json").read_text("utf-8"))
    report = InductionReport.model_validate_json((directory / "induction.json").read_text("utf-8"))
    library = load_library(directory)
    if split == "test":
        dev = list(splits.test)
    elif config.dev_limit is None:
        dev = list(splits.dev)
    else:
        dev = sample(splits.dev, config.dev_limit, 0)
    by_id = {item.ticket.ticket_id: item for item in items}
    shown = [by_id[t] for t in report.used_tickets]  # what the teacher read (unlabelled for it)
    intents = sorted({item.intent for item in items})
    if merges is not None:
        shown, dev = merge_items(shown, merges), merge_items(dev, merges)
        intents = merged_intents(intents, merges)
    exemplars = {item.ticket.ticket_id: item.ticket.text for item in shown}
    calls_before = reranker.calls if reranker else 0
    started = time.monotonic()
    router = make_router(setup, library.active(), embedder, exemplars=exemplars, reranker=reranker)
    routes = router.route(tickets(dev))
    seconds = time.monotonic() - started
    coverage = evaluate_coverage(
        routes,
        gold_intents(dev),
        map_skill_intents(library, gold_intents(shown)),
        threshold=setup.route_threshold,
        all_intents=intents,
    )
    cost = RoutingCost(
        run=directory.name,
        setup=setup,
        tickets=len(routes),
        reranked=sum(r.reranked for r in routes),
        reranker_calls=(reranker.calls if reranker else 0) - calls_before,
        seconds=round(seconds, 1),
    )
    return coverage, cost


def coverage_path(directory: Path, setup_name: str) -> Path:
    return directory / f"coverage-{setup_name}.json"


def choice_log_path(directory: Path, setup_name: str) -> Path:
    return directory / f"rerank-{setup_name}.jsonl"


def status(directory: Path, setup_name: str, name: str | None = None) -> str:
    """``name``: the evaluation's name if it differs from the setup's (``evaluation_name``)."""
    if coverage_path(directory, name or setup_name).exists():
        return "done"
    log = choice_log_path(directory, setup_name)
    if log.exists():
        return f"partial ({len(JsonlChoiceLog(log))} re-ranking decisions saved)"
    return "not started"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.reroute", description=__doc__)
    parser.add_argument("--setup", required=True, choices=sorted(SETUPS))
    parser.add_argument("--runs", default="*", help="glob over runs/induction (default: all)")
    parser.add_argument("--force", action="store_true", help="recompute existing results")
    parser.add_argument("--status", action="store_true", help="show progress, evaluate nothing")
    parser.add_argument(
        "--merges",
        type=Path,
        default=None,
        help="score against procedure-level gold intents (see python -m sslcs.merges); the "
        "results are named <setup>+<file name>, the saved re-ranking decisions are reused",
    )
    parser.add_argument(
        "--split", default="dev", choices=EVAL_SPLITS, help="evaluate on (default: dev)"
    )
    args = parser.parse_args(argv)
    settings = Settings()
    setup = SETUPS[args.setup]
    merges = usable_merges(settings, args.merges) if args.merges is not None else None
    name = evaluation_name(setup.name, args.merges, args.split)
    directories: list[Path] = []
    for d in sorted((settings.runs_dir / "induction").glob(args.runs)):
        if not is_run(d):
            continue
        if RunConfig.model_validate_json((d / "config.json").read_text("utf-8")).imagined:
            print(
                f"{d.name}: induced from imagined requests, which carry no labels, so coverage "
                "is not defined: skipped (python -m sslcs.procedures checks it)"
            )
            continue
        directories.append(d)
    if args.status:
        for directory in directories:
            print(f"{directory.name}: {status(directory, setup.name, name)}")
        done = sum(coverage_path(d, name).exists() for d in directories)
        print(f"setup {name}: {done} of {len(directories)} runs done")
        return 0
    todo = [d for d in directories if args.force or not coverage_path(d, name).exists()]
    if args.split == "test":
        print(TEST_NOTE, flush=True)
    print(f"setup {name}: {len(todo)} of {len(directories)} runs to evaluate", flush=True)
    if not todo:
        return 0
    corpora = registry.CorpusCache(settings)
    embedder = build_route_embedder(setup)
    reranker = build_reranker(settings) if setup.rerank is not None else None
    for directory in todo:
        run_reranker = None
        if reranker is not None:
            log = JsonlChoiceLog(choice_log_path(directory, setup.name))
            run_reranker = CachedReranker(reranker, log, settings.executor_model)
            print(f"{directory.name}: started ({len(log)} saved decisions)", flush=True)
        corpus = corpora.get(run_dataset(directory))
        if merges is not None and merges.dataset != corpus.name:
            raise ValueError(
                f"{directory.name} is a {corpus.name} run; the merges are for {merges.dataset}"
            )
        coverage, cost = reevaluate(
            directory,
            setup,
            corpus.items,
            corpus.splits,
            embedder=embedder,
            reranker=run_reranker,
            merges=merges,
            split=args.split,
        )
        if run_reranker is not None:
            cost = cost.model_copy(update={"reranker_cached": run_reranker.hits})
        coverage_path(directory, name).write_text(coverage.model_dump_json(indent=2), "utf-8")
        (directory / f"routing-{name}.json").write_text(cost.model_dump_json(indent=2), "utf-8")
        print(
            f"{directory.name}: Cov@1 lenient {coverage.lenient.coverage_at[1]:.3f} "
            f"strict {coverage.strict.coverage_at[1]:.3f}, reranked {cost.reranked} "
            f"({cost.reranker_calls} calls, {cost.reranker_cached} from the log), "
            f"{cost.seconds:.0f}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

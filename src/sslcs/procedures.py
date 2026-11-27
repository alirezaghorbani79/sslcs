"""Check induced libraries against the agents' gold actions, without execution (ABCD).

    python -m sslcs.procedures --runs 'abcd-*' [--setup v2-embed] [--split test] [--force]

Each evaluation ticket (the customer's opening request) is routed by the setup's embedding stage
and the routed skill is checked against the agent's recorded action sequence
(``sslcs.eval.procedure_match``). No executor model runs and no label is needed, so this applies
to every input, including skills induced from imagined requests.

A labelled reference routes the same tickets to one unit per gold intent, built from the tickets
the run read at its size and seed, whose procedure is the agents' most common action sequence.

Results: ``runs/induction/<run>/procedures-<setup>[@test].json``; finished runs are skipped.
``runs/aggregate/procedures-<setup>[@test]/summary.md`` lists every run and the mean over seeds.
"""

import argparse
import re
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from pydantic import Field

from sslcs.adapters.datasets import registry
from sslcs.adapters.datasets.registry import Corpus
from sslcs.adapters.embed.caching import CachingEmbedder
from sslcs.application.routing import Router
from sslcs.application.routing_setup import RoutingSetup, make_router
from sslcs.config import Settings
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.eval.data import LabeledTicket, tickets
from sslcs.eval.naming import EVAL_SPLITS, TEST_NOTE, EvalSplit, evaluation_name
from sslcs.eval.procedure_match import (
    FixedProcedure,
    GoldTask,
    Procedure,
    ProcedureScores,
    SkillGraph,
    TaskMatch,
    match_task,
    summarise,
)
from sslcs.eval.splits import sample
from sslcs.eval.sweep import supervised_library
from sslcs.induce import InductionReport, RunConfig, choose_tickets, run_dataset
from sslcs.reroute import is_run, load_library
from sslcs.routing_setups import SETUPS, V2_EMBED
from sslcs.wiring import build_route_embedder

EMBEDDING_SETUPS: Final = {name: s for name, s in SETUPS.items() if s.rerank is None}
HANDOFF: Final = "hand-over"
"""What an ESCALATE step produces; ABCD records no hand-over action, so it never matches."""
SEED: Final = re.compile(r"-s\d+$")


class RunProcedures(Frozen):
    run: str
    setup: str
    split: EvalSplit
    tickets: int
    library: ProcedureScores
    reference: ProcedureScores
    """The labelled reference: the agents' most common procedure per gold intent."""
    tasks: tuple[TaskMatch, ...]
    parts: dict[str, ProcedureScores] = Field(default_factory=dict[str, ProcedureScores])
    """With a held-out share of the guidelines: the scores on the intents whose documented
    procedure was kept / removed (``kept``, ``held_out``, ``reference_kept``,
    ``reference_held_out``)."""


def most_common_procedures(items: Sequence[LabeledTicket]) -> dict[str, tuple[str, ...]]:
    """Gold intent -> the action sequence agents used most often for it in ``items`` (ties: the
    sequence seen first)."""
    by_intent: dict[str, Counter[tuple[str, ...]]] = defaultdict(Counter)
    for item in items:
        by_intent[item.intent][item.actions] += 1
    return {intent: counts.most_common(1)[0][0] for intent, counts in by_intent.items()}


def _route(
    router_units: Mapping[str, Procedure],
    routes: Sequence[str],
    evaluation: Sequence[LabeledTicket],
) -> list[TaskMatch]:
    return [
        match_task(
            GoldTask(
                task_id=item.ticket.ticket_id,
                requests=(item.ticket.text,),
                writes=item.actions,
                reads=(),
            ),
            [routed],
            router_units,
        )
        for item, routed in zip(evaluation, routes, strict=True)
    ]


def run_texts(report: InductionReport, corpus: Corpus) -> dict[TicketId, str]:
    """Ticket id -> text for every ticket and request a run's skills may name as evidence."""
    by_id = {item.ticket.ticket_id: item for item in corpus.items}
    texts: dict[TicketId, str] = {
        t: by_id[t].ticket.text for t in report.used_tickets if t in by_id
    }
    texts.update({r.ticket_id: r.text for r in report.requests})
    return texts


def check_run(
    directory: Path,
    corpus: Corpus,
    embedder: CachingEmbedder,
    setup: RoutingSetup,
    split: EvalSplit,
    *,
    held_out: frozenset[str] = frozenset(),
) -> RunProcedures:
    """``held_out``: intents whose documented procedure was removed from the guidelines; the
    scores are then also reported for them and for the others separately."""
    config = RunConfig.model_validate_json((directory / "config.json").read_text("utf-8"))
    report = InductionReport.model_validate_json((directory / "induction.json").read_text("utf-8"))
    library = load_library(directory).active()
    if not library:
        raise ValueError(f"{directory.name} has no active skill")
    texts = run_texts(report, corpus)
    if split == "test":
        evaluation = list(corpus.splits.test)
    elif config.dev_limit is None:
        evaluation = list(corpus.splits.dev)
    else:
        evaluation = sample(corpus.splits.dev, config.dev_limit, 0)
    router = make_router(setup, library, embedder, exemplars=texts)
    routed = [r.top.unit_id if r.top else "" for r in router.route(tickets(evaluation))]
    graphs: dict[str, Procedure] = {
        str(s.skill_id): SkillGraph(s, handoff=HANDOFF) for s in library
    }
    matches = _route(graphs, routed, evaluation)

    # the reference reads the run's sample at its size and seed, whatever the run itself read
    read, _ = choose_tickets(corpus.splits, config.n, config.gap_pool, config.seed)
    units, _ = supervised_library(read)
    reference_router = Router(units, embedder, setup.router)
    reference_routes = [
        r.top.unit_id if r.top else "" for r in reference_router.route(tickets(evaluation))
    ]
    reference: dict[str, Procedure] = {
        intent: FixedProcedure(sequence)
        for intent, sequence in most_common_procedures(read).items()
    }
    reference_matches = _route(reference, reference_routes, evaluation)
    parts: dict[str, ProcedureScores] = {}
    if held_out:
        for part, removed in (("kept", False), ("held_out", True)):
            chosen = [
                i for i, item in enumerate(evaluation) if (item.intent in held_out) == removed
            ]
            parts[part] = summarise([matches[i] for i in chosen])
            parts[f"reference_{part}"] = summarise([reference_matches[i] for i in chosen])
    return RunProcedures(
        run=directory.name,
        setup=setup.name,
        split=split,
        tickets=len(evaluation),
        library=summarise(matches),
        reference=summarise(reference_matches),
        tasks=tuple(matches),
        parts=parts,
    )


def result_path(directory: Path, name: str) -> Path:
    return directory / f"procedures-{name}.json"


def _ms(values: Sequence[float]) -> str:
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.fmean(values):.3f} ± {sd:.3f}"


def summary(results: Sequence[RunProcedures], name: str) -> str:
    lines = [
        f"# Procedure check against the agents' actions (`{name}`)",
        "",
        "Each evaluation ticket is routed to one skill; *complete*: the skill can reproduce the "
        "agent's whole action sequence in order; *ordered*: the mean share reproduced in order; "
        "*oracle*: the best skill of the library for each ticket; *reference*: the agents' most "
        "common procedure for the ticket's routed gold intent (labelled, same tickets read).",
        "",
        "| run | tickets | complete | ordered | oracle complete | reference complete "
        "| reference ordered | exact | oracle exact | reference exact |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| `{r.run}` | {r.tickets} | {r.library.complete:.3f} | {r.library.ordered:.3f} | "
            f"{r.library.oracle_complete:.3f} | {r.reference.complete:.3f} | "
            f"{r.reference.ordered:.3f} | {r.library.exact:.3f} | {r.library.oracle_exact:.3f} | "
            f"{r.reference.exact:.3f} |"
        )
    families: dict[str, list[RunProcedures]] = defaultdict(list)
    for r in results:
        families[SEED.sub("", r.run)].append(r)
    lines += [
        "",
        "## Mean over seeds",
        "",
        "| runs | seeds | complete | ordered | oracle complete | reference complete | exact "
        "| oracle exact | reference exact |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for family, group in sorted(families.items()):
        lines.append(
            f"| `{family}` | {len(group)} | {_ms([r.library.complete for r in group])} | "
            f"{_ms([r.library.ordered for r in group])} | "
            f"{_ms([r.library.oracle_complete for r in group])} | "
            f"{_ms([r.reference.complete for r in group])} | "
            f"{_ms([r.library.exact for r in group])} | "
            f"{_ms([r.library.oracle_exact for r in group])} | "
            f"{_ms([r.reference.exact for r in group])} |"
        )
    parted = [r for r in results if r.parts]
    if parted:
        lines += _parts_section(parted, families)
    return "\n".join(lines) + "\n"


def _parts_section(
    parted: Sequence[RunProcedures], families: Mapping[str, Sequence[RunProcedures]]
) -> list[str]:
    def row(label: str, group: Sequence[RunProcedures]) -> str:
        cells = [
            _ms([r.parts[key].complete for r in group])
            for key in ("kept", "held_out", "reference_kept", "reference_held_out")
        ]
        cells += [
            _ms([r.parts[key].oracle_complete for r in group]) for key in ("kept", "held_out")
        ]
        return f"| `{label}` | {len(group)} | " + " | ".join(cells) + " |"

    lines = [
        "",
        "## Kept and removed procedures",
        "",
        "Complete, on the evaluation tickets whose intent's documented procedure was kept in the "
        "guidelines and on those whose procedure was removed (``--guidelines-holdout``).",
        "",
        "| runs | seeds | kept | removed | reference kept | reference removed | oracle kept "
        "| oracle removed |",
        "|---|---|---|---|---|---|---|---|",
    ]
    names = {r.run for r in parted}
    for family, group in sorted(families.items()):
        members = [r for r in group if r.run in names]
        if members:
            lines.append(row(family, members))
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.procedures", description=__doc__)
    parser.add_argument("--runs", default="abcd-*", help="glob over runs/induction")
    parser.add_argument("--setup", default=V2_EMBED.name, choices=sorted(EMBEDDING_SETUPS))
    parser.add_argument("--split", default="dev", choices=EVAL_SPLITS)
    parser.add_argument("--force", action="store_true", help="recompute existing results")
    parser.add_argument(
        "--holdout",
        type=float,
        default=None,
        help="also score every run on the intents a guidelines holdout of this share removes "
        "(at the run's seed); runs induced with a holdout use their own by default",
    )
    args = parser.parse_args(argv)
    settings = Settings()
    setup = EMBEDDING_SETUPS[args.setup]
    name = evaluation_name(setup.name, None, args.split)
    if args.split == "test":
        print(TEST_NOTE, flush=True)
    directories = [
        d for d in sorted((settings.runs_dir / "induction").glob(args.runs)) if is_run(d)
    ]
    corpora = registry.CorpusCache(settings)
    embedder: CachingEmbedder | None = None
    results: list[RunProcedures] = []
    for directory in directories:
        corpus = corpora.get(run_dataset(directory))
        if not any(item.actions for item in corpus.items):
            print(f"{directory.name}: {corpus.name} records no agent actions; skipped", flush=True)
            continue
        config = RunConfig.model_validate_json((directory / "config.json").read_text("utf-8"))
        own = config.guidelines_holdout or config.guidelines_corrupt
        holdout = own if args.holdout is None else args.holdout
        if own and holdout != own:
            raise ValueError(f"{directory.name} was induced with holdout {own}, not {holdout}")
        held_out = (
            registry.held_out_intents(corpus.name, settings, holdout, config.seed)
            if holdout
            else frozenset[str]()
        )
        path = result_path(directory, name)
        if path.exists() and not args.force:
            saved = RunProcedures.model_validate_json(path.read_text("utf-8"))
            if saved.parts or not held_out:
                results.append(saved)
                continue
        embedder = embedder or CachingEmbedder(build_route_embedder(setup))
        result = check_run(directory, corpus, embedder, setup, args.split, held_out=held_out)
        path.write_text(result.model_dump_json(indent=2), "utf-8")
        print(
            f"{directory.name}: complete {result.library.complete:.3f} (reference "
            f"{result.reference.complete:.3f}), ordered {result.library.ordered:.3f}",
            flush=True,
        )
        results.append(result)
    if not results:
        print("no run with agent actions to check")
        return 1
    text = summary(results, name)
    out = settings.runs_dir / "aggregate" / f"procedures-{name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(text, "utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

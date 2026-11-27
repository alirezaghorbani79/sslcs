"""Compare an induction run with the Orchestration-Free baseline.

    python -m sslcs.compare_of --ours runs/induction/prelim-seed0 --oracle local --name of-local

Orchestration-Free gets the intent labels (for dialogue selection) and each ticket as a two-turn
dialogue (customer message + agent reply), drawn from the build tickets the run could read. Both
methods are scored on the dev split with the same router and metrics, a paired McNemar test and
LLM matching (UMR).
"""

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from sslcs.adapters.datasets import bitext
from sslcs.adapters.skill_yaml import read_skill
from sslcs.application.routing import Router, SkillRouter, profile_text
from sslcs.baselines.orchestration_free.construction import Dialogue, construct
from sslcs.baselines.orchestration_free.flowchart import Flowchart, to_mermaid
from sslcs.baselines.orchestration_free.oracles import ChatOracle, Oracle, TeacherOracle
from sslcs.baselines.orchestration_free.selection import select_dialogues
from sslcs.config import Settings
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.library import SkillLibrary
from sslcs.domain.ticket import Ticket
from sslcs.eval.coverage import (
    CoverageReport,
    UnitIntent,
    evaluate_coverage,
    map_skill_intents,
    map_unit_intents,
)
from sslcs.eval.data import LabeledTicket, gold_intents, tickets
from sslcs.eval.llm_match import MatchScores, llm_match, score_matches
from sslcs.eval.paired import McNemar, mcnemar, top1_hits
from sslcs.eval.splits import load_or_create_splits, sample
from sslcs.induce import InductionReport, RunConfig, choose_tickets
from sslcs.wiring import build_embedder, build_executor, build_teacher, executor_options

COMPETITIVE_MARGIN: Final = 0.02
"""Ours is competitive if its lenient Coverage@1 >= OF's minus this margin."""

type OracleKind = Literal["local", "teacher"]
type Selection = Literal["wdic", "same-tickets"]
"""``wdic``: as published, the fewest labelled dialogues covering every intent.
``same-tickets``: exactly the tickets the induction run read."""


class ComparisonConfig(Frozen):
    name: str
    ours: str
    oracle: OracleKind
    oracle_model: str
    selection: Selection = "wdic"
    seed: int
    umr_sample: int
    margin: float = COMPETITIVE_MARGIN


class MethodResult(Frozen):
    method: str
    tickets_read: int
    """Build tickets the method's construction actually looked at."""
    uses_labels: bool
    units: int
    coverage: CoverageReport
    llm_matching: MatchScores | None


class Comparison(Frozen):
    config: ComparisonConfig
    ours: MethodResult
    orchestration_free: MethodResult
    selected_dialogues: int
    flowchart_nodes: int
    mcnemar_lenient: McNemar
    mcnemar_strict: McNemar
    competitive: bool
    """Pre-registered criterion on lenient Coverage@1."""


def of_dialogues(items: Sequence[LabeledTicket], seed: int) -> list[LabeledTicket]:
    """WDIC selection over the labelled pool (the only step that needs the labels)."""
    chosen = select_dialogues([frozenset({item.intent}) for item in items], seed=seed)
    return [items[i] for i in chosen]


def as_dialogue(item: LabeledTicket) -> Dialogue:
    return Dialogue(
        dialogue_id=item.ticket.ticket_id,
        pairs=((item.ticket.text, item.response or "(no reply)"),),
    )


def build_oracle(settings: Settings, kind: OracleKind) -> Oracle:
    if kind == "teacher":
        return TeacherOracle(build_teacher(settings))
    return ChatOracle(build_executor(settings), executor_options(settings))


def summary(result: Comparison) -> str:
    ours, of = result.ours, result.orchestration_free
    rows: list[str] = []
    for label, method in (("SSL-CS (ours)", ours), ("Orchestration-Free", of)):
        c = method.coverage
        umr = (
            f"{method.llm_matching.umr:.3f} | {method.llm_matching.coverage_at_1:.3f}"
            if method.llm_matching
            else "n/a | n/a"
        )
        rows.append(
            f"| {label} | {'yes' if method.uses_labels else 'no'} | {method.tickets_read} | "
            f"{method.units} | {c.lenient.intents_covered}/{c.intents_total} | "
            f"{c.lenient.coverage_at[1]:.3f} | {c.strict.coverage_at[1]:.3f} | "
            f"{c.lenient.coverage_at[3]:.3f} | {c.lenient.mrr:.3f} | {umr} |"
        )
    gap = ours.coverage.lenient.coverage_at[1] - of.coverage.lenient.coverage_at[1]
    verdict = "COMPETITIVE" if result.competitive else "NOT competitive"
    m = result.mcnemar_lenient
    return (
        "\n".join(
            [
                f"# Orchestration-Free comparison `{result.config.name}`",
                "",
                f"- ours: `{result.config.ours}`; OF oracle: {result.config.oracle} "
                f"({result.config.oracle_model}); seed {result.config.seed}",
                f"- OF read {result.selected_dialogues} labelled dialogues "
                f"(selection: {result.config.selection}) and built "
                f"{result.flowchart_nodes} flowchart nodes",
                f"- dev tickets: {ours.coverage.tickets}; "
                f"LLM matching on {result.config.umr_sample}",
                "",
                "| method | labels | tickets read | units | intents (lenient) | Cov@1 lenient | "
                "Cov@1 strict | Cov@3 lenient | MRR lenient | UMR | LLM Cov@1 |",
                "|---|---|---|---|---|---|---|---|---|---|---|",
                *rows,
                "",
                f"**Pre-registered criterion** (lenient Coverage@1, "
                f"margin {result.config.margin}): ours - OF = {gap:+.4f} -> **{verdict}**",
                "",
                f"McNemar (lenient top-1): both right {m.both}, only ours {m.only_first}, only OF "
                f"{m.only_second}, both wrong {m.neither}; p = {m.p_value:.3g}",
                f"McNemar (strict top-1): p = {result.mcnemar_strict.p_value:.3g}",
                "",
                "CPC is not applicable: Bitext tickets are single messages, so no ticket can "
                "form a start-to-end path.",
            ]
        )
        + "\n"
    )


def run(
    settings: Settings, config: ComparisonConfig, ours_dir: Path
) -> tuple[Comparison, Flowchart, "MatchingInputs"]:
    """Build the baseline and compare both methods with the embedding router (fast stage)."""
    run_config = RunConfig.model_validate_json((ours_dir / "config.json").read_text("utf-8"))
    report = InductionReport.model_validate_json((ours_dir / "induction.json").read_text("utf-8"))
    library = SkillLibrary(
        skills=tuple(read_skill(p) for p in sorted((ours_dir / "skills").glob("*.yaml")))
    )
    items = bitext.load(settings.data_dir / "bitext")
    splits = load_or_create_splits(bitext.DATASET, items, settings.splits_dir / "bitext.json")
    initial, pool = choose_tickets(splits, run_config.n, run_config.gap_pool, run_config.seed)
    accessible = [*initial, *pool]  # every build ticket the run could have read
    gold_all = gold_intents(items)  # evaluation only
    dev = list(splits.dev)
    dev_gold = gold_intents(dev)
    all_intents = sorted({item.intent for item in items})
    domains = sorted({item.category.lower() for item in items})

    if config.selection == "same-tickets":
        by_id = {item.ticket.ticket_id: item for item in accessible}
        selected = [by_id[t] for t in report.used_tickets]
    else:
        selected = of_dialogues(accessible, config.seed)
    oracle = build_oracle(settings, config.oracle)
    flowchart = construct([as_dialogue(i) for i in selected], domains, oracle)

    embedder = build_embedder(settings)
    threshold = run_config.induction.route_threshold
    ours_routes = SkillRouter(library.active(), embedder).route(tickets(dev))
    of_routes = Router(flowchart.routing_units(), embedder).route(tickets(dev))
    ours_intents = map_skill_intents(library, gold_all)
    of_intents = map_unit_intents(flowchart.evidence(), gold_all)
    ours_cov = evaluate_coverage(
        ours_routes, dev_gold, ours_intents, threshold=threshold, all_intents=all_intents
    )
    of_cov = evaluate_coverage(
        of_routes, dev_gold, of_intents, threshold=threshold, all_intents=all_intents
    )

    comparison = Comparison(
        config=config,
        ours=MethodResult(
            method="ssl-cs",
            tickets_read=len(report.used_tickets),
            uses_labels=False,
            units=len(library.active()),
            coverage=ours_cov,
            llm_matching=None,
        ),
        orchestration_free=MethodResult(
            method="orchestration-free",
            tickets_read=len(selected),
            uses_labels=True,
            units=len(flowchart.routing_units()),
            coverage=of_cov,
            llm_matching=None,
        ),
        selected_dialogues=len(selected),
        flowchart_nodes=len(flowchart.intent_nodes()),
        mcnemar_lenient=mcnemar(
            top1_hits(ours_routes, dev_gold, ours_intents, lenient=True),
            top1_hits(of_routes, dev_gold, of_intents, lenient=True),
        ),
        mcnemar_strict=mcnemar(
            top1_hits(ours_routes, dev_gold, ours_intents, lenient=False),
            top1_hits(of_routes, dev_gold, of_intents, lenient=False),
        ),
        competitive=(
            ours_cov.lenient.coverage_at[1] >= of_cov.lenient.coverage_at[1] - config.margin
        ),
    )
    matching = MatchingInputs(
        probe=tuple(tickets(sample(dev, min(config.umr_sample, len(dev)), config.seed)))
        if config.umr_sample > 0
        else (),
        gold=dev_gold,
        ours_units=tuple((s.skill_id, profile_text(s)) for s in library.active()),
        of_units=tuple((u.unit_id, u.texts[0]) for u in flowchart.routing_units()),
        ours_intents=ours_intents,
        of_intents=of_intents,
    )
    return comparison, flowchart, matching


@dataclass(frozen=True, slots=True)
class MatchingInputs:
    """What the (slow, optional) LLM-matching stage needs, prepared by ``run``."""

    probe: tuple[Ticket, ...]
    gold: Mapping[TicketId, str]
    ours_units: tuple[tuple[str, str], ...]
    of_units: tuple[tuple[str, str], ...]
    ours_intents: Mapping[str, UnitIntent]
    of_intents: Mapping[str, UnitIntent]


def add_llm_matching(
    settings: Settings,
    comparison: Comparison,
    inputs: MatchingInputs,
    progress: Callable[[str], None] = print,
) -> Comparison:
    """Match the probe tickets to each method's units with the local model (OF's evaluator)."""
    matcher = build_executor(settings)
    options = executor_options(settings)
    results: dict[str, MatchScores] = {}
    for label, units, intents in (
        ("ours", inputs.ours_units, inputs.ours_intents),
        ("orchestration-free", inputs.of_units, inputs.of_intents),
    ):

        def report(done: int, total: int, tag: str = f"{label}, {len(units)} units") -> None:
            if done % 25 == 0 or done == total:
                progress(f"LLM matching ({tag}): {done}/{total}")

        matches = llm_match(inputs.probe, units, matcher, options, progress=report)
        results[label] = score_matches(matches, inputs.gold, intents)
    return comparison.model_copy(
        update={
            "ours": comparison.ours.model_copy(update={"llm_matching": results["ours"]}),
            "orchestration_free": comparison.orchestration_free.model_copy(
                update={"llm_matching": results["orchestration-free"]}
            ),
        }
    )


def write(directory: Path, comparison: Comparison, flowchart: Flowchart) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "comparison.json").write_text(comparison.model_dump_json(indent=2), "utf-8")
    (directory / "flowchart.json").write_text(flowchart.model_dump_json(indent=2), "utf-8")
    (directory / "flowchart.mmd").write_text(to_mermaid(flowchart), "utf-8")
    (directory / "summary.md").write_text(summary(comparison), "utf-8")


def _progress(message: str) -> None:
    print(message, flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.compare_of", description=__doc__)
    parser.add_argument("--ours", required=True, help="an induction run directory")
    parser.add_argument("--oracle", choices=("local", "teacher"), default="local")
    parser.add_argument(
        "--selection",
        choices=("wdic", "same-tickets"),
        default="wdic",
        help="wdic = as published; same-tickets = exactly the tickets our run read",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--umr-sample", type=int, default=300, help="0 disables LLM matching")
    parser.add_argument("--name", default=None)
    args = parser.parse_args(argv)

    settings = Settings()
    ours_dir = Path(args.ours)
    oracle: OracleKind = "teacher" if args.oracle == "teacher" else "local"
    selection: Selection = "same-tickets" if args.selection == "same-tickets" else "wdic"
    name = args.name or f"{ours_dir.name}-of-{oracle}-{selection}-s{args.seed}"
    config = ComparisonConfig(
        name=name,
        ours=str(ours_dir),
        oracle=oracle,
        oracle_model=settings.teacher_model if oracle == "teacher" else settings.executor_model,
        selection=selection,
        seed=args.seed,
        umr_sample=args.umr_sample,
    )
    comparison, flowchart, matching = run(settings, config, ours_dir)
    directory = settings.runs_dir / "baselines" / "orchestration_free" / name
    write(directory, comparison, flowchart)  # saved before the slow LLM-matching stage
    print(summary(comparison), flush=True)
    if matching.probe:
        comparison = add_llm_matching(settings, comparison, matching, _progress)
        write(directory, comparison, flowchart)
        print(summary(comparison))
    print(f"saved to {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

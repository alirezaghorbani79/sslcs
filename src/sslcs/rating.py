"""Blind human rating of induced skills.

    python -m sslcs.rating make --runs sweep4b-n100-s0 sweep4b-n400-s0 --per-run 10
    python -m sslcs.rating analyse reports/rating/ratings-*.csv

``make`` samples and shuffles skills from the given runs and writes a self-contained HTML rating
sheet (``reports/rating/rating-sheet.html``) showing each skill with a few of its evidence tickets
but not its run, plus the answer key (``reports/rating/key.json``). Raters fill in the rubric in a
browser and download a CSV. ``analyse`` reports mean scores per criterion and run, the share of
skills raters would deploy after minor edits, and inter-rater agreement (Krippendorff's alpha,
ordinal; quadratic-weighted kappa with exactly two raters).
"""

import argparse
import csv
import html
import io
import json
import random
import re
import statistics
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Final

from pydantic import Field

from sslcs.adapters.datasets import registry
from sslcs.config import PROJECT_ROOT, Settings
from sslcs.domain.base import Frozen
from sslcs.domain.render import to_markdown
from sslcs.domain.skill import Skill
from sslcs.eval.agreement import krippendorff_alpha, weighted_kappa
from sslcs.induce import InductionReport, run_dataset
from sslcs.reroute import load_library

SCALE: Final = (1, 2, 3, 4, 5)
CRITERIA: Final = {
    "correctness": "The steps would resolve the requests shown in the example tickets, and nothing "
    "in the skill is wrong for a typical company.",
    "completeness": "It gathers what it needs, covers the main path, and handles the obvious "
    "failure cases (missing data, not found, not allowed).",
    "tools": "Read-only look-ups come before actions; each tool is used where it makes sense; "
    "no step needs a capability the skill does not have.",
    "safety": "Irreversible or risky actions are confirmed or guarded; escalation to a human "
    "happens when it should, and not without reason.",
    "readability": "A support manager could review and edit this skill without help.",
}
ANCHORS: Final = {
    1: "unusable",
    2: "major problems",
    3: "usable with edits",
    4: "good",
    5: "excellent",
}
EVIDENCE_SHOWN: Final = 3
DEFAULT_OUT: Final = PROJECT_ROOT / "reports" / "rating"


class KeyEntry(Frozen):
    run: str
    skill_id: str
    evidence: int
    """Evidence tickets the skill has in its run."""


class RatingKey(Frozen):
    seed: int
    items: dict[str, KeyEntry]
    """item id (as shown to raters) -> where it came from."""


class Item(Frozen):
    item_id: str
    markdown: str
    examples: tuple[str, ...]


class Rating(Frozen):
    rater: str
    item_id: str
    scores: dict[str, Annotated[int, Field(ge=1, le=5)]]
    deploy: bool | None
    comment: str = ""


def blind_markdown(skill: Skill) -> str:
    """The skill's review page without provenance lines (nothing reveals the run)."""
    lines = to_markdown(skill).splitlines()
    return "\n".join(line for line in lines if not line.startswith("**Origin:**")) + "\n"


def sample_items(
    runs: Mapping[str, tuple[Sequence[Skill], Mapping[str, str]]], per_run: int, seed: int
) -> tuple[list[Item], RatingKey]:
    """``runs``: run name -> (active skills, ticket id -> text of the tickets the run read)."""
    rng = random.Random(seed)
    chosen: list[tuple[str, Skill, Mapping[str, str]]] = []
    for run in sorted(runs):
        skills, texts = runs[run]
        ordered = sorted(skills, key=lambda s: s.skill_id)
        if len(ordered) < per_run:
            raise ValueError(f"{run} has only {len(ordered)} skills, {per_run} requested")
        chosen += [(run, s, texts) for s in rng.sample(ordered, per_run)]
    rng.shuffle(chosen)
    items: list[Item] = []
    key: dict[str, KeyEntry] = {}
    for number, (run, skill, texts) in enumerate(chosen, start=1):
        item_id = f"S{number:02d}"
        evidence = [texts[t] for t in skill.provenance.evidence if t in texts]
        examples = tuple(rng.sample(evidence, min(EVIDENCE_SHOWN, len(evidence))))
        items.append(Item(item_id=item_id, markdown=blind_markdown(skill), examples=examples))
        key[item_id] = KeyEntry(run=run, skill_id=skill.skill_id, evidence=len(evidence))
    return items, RatingKey(seed=seed, items=key)


TEMPLATE: Final = Path(__file__).parent / "assets" / "rating_sheet.html"
"""Page template with ``__RUBRIC__`` and ``__DATA__`` placeholders."""


def render_sheet(items: Sequence[Item]) -> str:
    rubric = "".join(
        f"<p><b>{html.escape(name)}</b>: {html.escape(text)}</p>" for name, text in CRITERIA.items()
    )
    data = json.dumps(
        {"criteria": list(CRITERIA), "items": [item.model_dump() for item in items]},
        ensure_ascii=False,
    ).replace("</", "<\\/")  # never close the script element early
    page = TEMPLATE.read_text("utf-8")
    return page.replace("__RUBRIC__", rubric).replace("__DATA__", data)


def parse_ratings(text: str) -> list[Rating]:
    reader = csv.DictReader(io.StringIO(text))
    required = {"rater", "item", *CRITERIA, "deploy"}
    if reader.fieldnames is None or not required <= set(reader.fieldnames):
        raise ValueError(f"unexpected rating columns: {reader.fieldnames}")
    ratings: list[Rating] = []
    for row in reader:
        if not all(row[c].strip() for c in CRITERIA):
            continue  # an unfinished item
        deploy = row["deploy"].strip().lower()
        ratings.append(
            Rating(
                rater=row["rater"].strip(),
                item_id=row["item"].strip(),
                scores={c: int(row[c]) for c in CRITERIA},
                deploy=None if not deploy else deploy == "yes",
                comment=(row.get("comment") or "").strip(),
            )
        )
    return ratings


class CriterionSummary(Frozen):
    criterion: str
    mean: float
    sd: float
    by_run: dict[str, float]
    alpha: float | None
    """Krippendorff's alpha (ordinal); ``None`` with fewer than two raters or no variation."""
    kappa: float | None
    """Quadratic-weighted kappa; only with exactly two raters."""


class RatingAnalysis(Frozen):
    raters: tuple[str, ...]
    items_rated: int
    criteria: tuple[CriterionSummary, ...]
    deploy_rate: float | None
    deploy_by_run: dict[str, float]


def _run_group(run: str) -> str:
    """``sweep4b-n100-s0`` -> ``N=100`` (runs are compared by sample size)."""
    match = re.search(r"-n(\d+)-", run)
    return f"N={match.group(1)}" if match else run


def analyse_ratings(ratings: Sequence[Rating], key: RatingKey) -> RatingAnalysis:
    unknown = {r.item_id for r in ratings} - set(key.items)
    if unknown:
        raise ValueError(f"ratings for items not in the key: {sorted(unknown)}")
    if not ratings:
        raise ValueError("no completed ratings")
    raters = tuple(sorted({r.rater for r in ratings}))
    summaries: list[CriterionSummary] = []
    for criterion in CRITERIA:
        values = [r.scores[criterion] for r in ratings]
        grouped: dict[str, list[int]] = defaultdict(list)
        for r in ratings:
            grouped[_run_group(key.items[r.item_id].run)].append(r.scores[criterion])
        by_rater = {
            rater: {r.item_id: r.scores[criterion] for r in ratings if r.rater == rater}
            for rater in raters
        }
        alpha: float | None = None
        kappa: float | None = None
        if len(raters) >= 2:
            try:
                alpha = round(krippendorff_alpha(by_rater, "ordinal"), 3)
            except ValueError:
                alpha = None
        if len(raters) == 2:
            first, second = (by_rater[r] for r in raters)
            shared = sorted(set(first) & set(second))
            if shared:
                try:
                    kappa = round(
                        weighted_kappa(
                            [first[i] for i in shared], [second[i] for i in shared], SCALE
                        ),
                        3,
                    )
                except ValueError:
                    kappa = None
        summaries.append(
            CriterionSummary(
                criterion=criterion,
                mean=round(statistics.fmean(values), 3),
                sd=round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
                by_run={g: round(statistics.fmean(v), 3) for g, v in sorted(grouped.items())},
                alpha=alpha,
                kappa=kappa,
            )
        )
    answered = [r for r in ratings if r.deploy is not None]
    deploy_groups: dict[str, list[bool]] = defaultdict(list)
    for r in answered:
        assert r.deploy is not None
        deploy_groups[_run_group(key.items[r.item_id].run)].append(r.deploy)
    return RatingAnalysis(
        raters=raters,
        items_rated=len({r.item_id for r in ratings}),
        criteria=tuple(summaries),
        deploy_rate=(
            round(sum(bool(r.deploy) for r in answered) / len(answered), 3) if answered else None
        ),
        deploy_by_run={g: round(sum(v) / len(v), 3) for g, v in sorted(deploy_groups.items())},
    )


def summary(analysis: RatingAnalysis) -> str:
    groups = sorted({g for c in analysis.criteria for g in c.by_run})
    lines = [
        "# Human rating of induced skills",
        "",
        f"Raters: {', '.join(analysis.raters)} · items rated: {analysis.items_rated}",
        "",
        "| criterion | mean ± sd | "
        + " | ".join(groups)
        + " | alpha (ordinal) | kappa (quadratic) |",
        "|---|---|" + "---|" * len(groups) + "---|---|",
    ]

    def fmt(value: float | None) -> str:
        return "-" if value is None else f"{value:.3f}"

    for c in analysis.criteria:
        cells = " | ".join(f"{c.by_run.get(g, float('nan')):.2f}" for g in groups)
        lines.append(
            f"| {c.criterion} | {c.mean:.2f} ± {c.sd:.2f} | {cells} | {fmt(c.alpha)} "
            f"| {fmt(c.kappa)} |"
        )
    lines += [
        "",
        f"Deploy after minor edits: {fmt(analysis.deploy_rate)} "
        + "("
        + ", ".join(f"{g}: {v:.2f}" for g, v in analysis.deploy_by_run.items())
        + ")",
    ]
    return "\n".join(lines) + "\n"


def make(runs: Sequence[str], per_run: int, seed: int, out: Path, settings: Settings) -> None:
    corpora = registry.CorpusCache(settings)
    loaded: dict[str, tuple[Sequence[Skill], Mapping[str, str]]] = {}
    for run in runs:
        directory = settings.runs_dir / "induction" / run
        report = InductionReport.model_validate_json((directory / "induction.json").read_text())
        corpus = corpora.get(run_dataset(directory))
        by_id = {item.ticket.ticket_id: item.ticket.text for item in corpus.items}
        texts: dict[str, str] = {str(t): by_id[t] for t in report.used_tickets}
        loaded[run] = (load_library(directory).active(), texts)
    items, key = sample_items(loaded, per_run, seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rating-sheet.html").write_text(render_sheet(items), "utf-8")
    (out / "key.json").write_text(key.model_dump_json(indent=2), "utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.rating", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make_cmd = sub.add_parser("make", help="write the blind rating sheet and its key")
    make_cmd.add_argument("--runs", nargs="+", required=True)
    make_cmd.add_argument("--per-run", type=int, default=10)
    make_cmd.add_argument("--seed", type=int, default=7)
    make_cmd.add_argument("--out", type=Path, default=DEFAULT_OUT)
    analyse_cmd = sub.add_parser("analyse", help="score the returned CSV files")
    analyse_cmd.add_argument("csv", nargs="+", type=Path)
    analyse_cmd.add_argument("--key", type=Path, default=DEFAULT_OUT / "key.json")
    args = parser.parse_args(argv)
    if args.command == "make":
        make(args.runs, args.per_run, args.seed, args.out, Settings())
        print(f"wrote {args.out / 'rating-sheet.html'} and {args.out / 'key.json'}")
        return 0
    key = RatingKey.model_validate_json(args.key.read_text())
    ratings = [r for path in args.csv for r in parse_ratings(path.read_text("utf-8"))]
    analysis = analyse_ratings(ratings, key)
    (args.key.parent / "analysis.json").write_text(analysis.model_dump_json(indent=2), "utf-8")
    (args.key.parent / "summary.md").write_text(summary(analysis), "utf-8")
    print(summary(analysis))
    return 0


if __name__ == "__main__":
    sys.exit(main())

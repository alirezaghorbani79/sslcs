"""Procedure-level intent merges: the annotation sheet, and a check of a filled-in file.

    python -m sslcs.merges sheet --dataset bitext [--examples 5]
    python -m sslcs.merges check configs/merges/bitext.json

``sheet`` writes ``configs/merges/<dataset>-sheet.md`` (every intent with example messages from the
build split) and, if it does not exist yet, an empty ``configs/merges/<dataset>.json`` for the
annotator to fill in. ``check`` validates a filled-in file against the corpus and lists the
procedure-level labels it produces. The evaluation commands take the file with ``--merges``
(see ``sslcs.eval.merges``).
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from sslcs.adapters.datasets import registry
from sslcs.config import Settings
from sslcs.eval.merges import IntentMerges, annotation_sheet, check_merges, load_merges


def write_sheet(settings: Settings, dataset: str, examples: int) -> tuple[Path, Path]:
    corpus = registry.load(dataset, settings)
    settings.merges_dir.mkdir(parents=True, exist_ok=True)
    sheet = settings.merges_dir / f"{dataset}-sheet.md"
    sheet.write_text(annotation_sheet(dataset, corpus.splits.build, examples=examples), "utf-8")
    template = settings.merges_dir / f"{dataset}.json"
    if not template.exists():
        template.write_text(IntentMerges(dataset=dataset).model_dump_json(indent=2), "utf-8")
    return sheet, template


def usable_merges(settings: Settings, path: Path) -> IntentMerges:
    """Load ``path`` and validate it against its corpus; raises ``ValueError`` if unusable."""
    merges = load_merges(path)
    if merges.dataset not in registry.NAMES:
        raise ValueError(f"{path}: unknown dataset {merges.dataset!r}")
    corpus = registry.load(merges.dataset, settings)
    problems = check_merges(merges, corpus.name, corpus.intents)
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return merges


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.merges", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sheet = commands.add_parser("sheet", help="write the annotation sheet and an empty file")
    sheet.add_argument("--dataset", default=registry.DEFAULT, choices=registry.NAMES)
    sheet.add_argument("--examples", type=int, default=5, help="example messages per intent")
    check = commands.add_parser("check", help="validate a filled-in merges file")
    check.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    settings = Settings()
    if args.command == "sheet":
        sheet_path, template = write_sheet(settings, args.dataset, args.examples)
        print(f"wrote {sheet_path}; fill in {template}")
        return 0
    try:
        merges = usable_merges(settings, args.path)
    except ValueError as exc:
        print(f"not usable: {exc}")
        return 1
    corpus = registry.load(merges.dataset, settings)
    print(
        f"{merges.dataset}: {len(merges.groups)} groups, {len(corpus.intents)} intents -> "
        f"{len({merges.label(i) for i in corpus.intents})} procedure-level labels; "
        f"annotator {merges.annotator or '(not given)'}; "
        f"{'blind' if merges.blind else 'NOT marked blind to the results'}"
    )
    for group in merges.groups:
        print(f"- {merges.label(group[0])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

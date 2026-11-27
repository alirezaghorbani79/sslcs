"""Procedure-level gold: intents that need the same procedure, merged for every method alike.

Dataset labels can be finer than procedures (Bitext's ``get_invoice`` and ``check_invoice`` share
one). An annotator groups such intents from ``annotation_sheet``, and ``merge_items`` replaces each
intent by its group for every method before scoring.

A merges file (``configs/merges/<dataset>.json``) holds the groups, the annotator, and whether the
groups were fixed blind to the results.
"""

import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Final

from pydantic import Field

from sslcs.domain.base import Frozen
from sslcs.domain.ids import NON_EMPTY
from sslcs.eval.data import LabeledTicket

SEPARATOR: Final = "+"
"""Joins a group's intents (sorted) into its label, e.g. ``check_invoice+get_invoice``."""


class IntentMerges(Frozen):
    dataset: Annotated[str, NON_EMPTY]
    groups: tuple[Annotated[tuple[str, ...], Field(min_length=2)], ...] = ()
    """Groups of intents that need the same procedure; intents in no group stay as they are."""
    annotator: str = ""
    blind: bool = False
    """True if the groups were fixed before the annotator saw any result."""
    note: str = ""

    def label(self, intent: str) -> str:
        """The procedure-level label of ``intent``."""
        for group in self.groups:
            if intent in group:
                return SEPARATOR.join(sorted(group))
        return intent


def load_merges(path: Path) -> IntentMerges:
    return IntentMerges.model_validate_json(path.read_text("utf-8"))


def check_merges(merges: IntentMerges, dataset: str, intents: Sequence[str]) -> list[str]:
    """Problems that make the file unusable for ``dataset`` (empty list = usable)."""
    problems: list[str] = []
    if merges.dataset != dataset:
        problems.append(f"the merges are for {merges.dataset!r}, not for {dataset!r}")
    known = set(intents)
    listed = Counter(intent for group in merges.groups for intent in group)
    problems += [f"unknown intent {i!r}" for i in sorted(listed) if i not in known]
    problems += [
        f"intent {i!r} is in {c} groups; an intent may be in one group only"
        for i, c in sorted(listed.items())
        if c > 1
    ]
    return problems


def merge_items(items: Sequence[LabeledTicket], merges: IntentMerges) -> list[LabeledTicket]:
    """The same tickets with procedure-level gold intents."""
    return [item.model_copy(update={"intent": merges.label(item.intent)}) for item in items]


def merged_intents(intents: Sequence[str], merges: IntentMerges) -> list[str]:
    return sorted({merges.label(i) for i in intents})


def annotation_sheet(
    dataset: str, items: Sequence[LabeledTicket], *, examples: int = 5, seed: int = 0
) -> str:
    """A Markdown sheet for the annotator: every intent with example messages from ``items``
    (pass the build split only, so the sheet shows nothing the evaluation is run on)."""
    by_intent: dict[str, list[LabeledTicket]] = defaultdict(list)
    for item in items:
        by_intent[item.intent].append(item)
    rng = random.Random(seed)
    lines = [
        f"# Which intents need the same procedure? ({dataset})",
        "",
        "Below is every intent of the dataset with example customer messages. Group the intents "
        "that a support agent would resolve **with the same steps**: the same information to "
        "collect, the same checks and the same actions. An intent that needs its own procedure "
        "stays alone. Judge the procedure, not the topic: in a hotel, 'what time is check-out?' "
        "and 'please extend my stay' share a topic but need different steps.",
        "",
        f"Write the groups into `configs/merges/{dataset}.json`, e.g. "
        '`"groups": [["intent_a", "intent_b"]]`, fill in `"annotator"`, and set `"blind": true` '
        "only if you have not seen any experiment result.",
        "",
    ]
    for intent in sorted(by_intent):
        members = by_intent[intent]
        shown = rng.sample(members, min(examples, len(members)))
        category = members[0].category
        lines += [f"## {intent}" + (f" ({category})" if category else ""), ""]
        lines += [f"- {item.ticket.text}" for item in shown]
        lines.append("")
    return "\n".join(lines)

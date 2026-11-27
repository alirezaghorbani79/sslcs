"""ABCD with its official train / dev / test parts as build / dev / test.

Same data as ``sslcs.adapters.datasets.abcd``, split as in published ABCD results, so a library
built on it never sees a conversation of the official test part.
"""

from pathlib import Path
from typing import Final

from sslcs.adapters.datasets import abcd
from sslcs.eval.data import LabeledTicket
from sslcs.eval.splits import Splits

DATASET: Final = "abcd-official"
DATA: Final = abcd.DATASET
"""The data directory it shares with ``abcd``."""
PARTS: Final = {"train": "build", "dev": "dev", "test": "test"}

load = abcd.load
guidelines = abcd.guidelines
held_out = abcd.held_out
tool_catalog = abcd.tool_catalog


def splits(items: list[LabeledTicket], directory: Path) -> Splits:
    """The official parts, each in the corpus order."""
    part = abcd.official_parts(directory)
    named: dict[str, list[LabeledTicket]] = {"build": [], "dev": [], "test": []}
    for item in items:
        named[PARTS[part[item.ticket.ticket_id]]].append(item)
    return Splits(build=tuple(named["build"]), dev=tuple(named["dev"]), test=tuple(named["test"]))

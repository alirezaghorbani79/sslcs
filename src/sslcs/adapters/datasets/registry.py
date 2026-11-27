"""The labelled corpora experiments can run on, by name.

Every corpus is loaded from a pinned, checksummed source and split by the same frozen stratified
protocol (``configs/splits/<name>.json``). A run records its dataset in ``config.json``, so the
evaluation tools always load the corpus the run was induced from.
"""

from pathlib import Path
from types import ModuleType
from typing import Final

from sslcs.adapters.datasets import abcd, abcd_official, banking77, bitext
from sslcs.config import Settings
from sslcs.domain.tools import ToolCatalog
from sslcs.eval.data import LabeledTicket
from sslcs.eval.splits import Splits, load_or_create_splits

MODULES: Final[dict[str, ModuleType]] = {
    bitext.DATASET: bitext,
    banking77.DATASET: banking77,
    abcd.DATASET: abcd,
    abcd_official.DATASET: abcd_official,
}
"""Each module provides ``load(directory) -> list[LabeledTicket]`` (looked up at call time); one
that sets ``DATA`` reads another corpus's data directory, and one that provides ``splits(items,
directory)`` brings its own splits instead of the frozen stratified ones."""
NAMES: Final = tuple(sorted(MODULES))
DEFAULT: Final = bitext.DATASET


def _load_items(module: ModuleType, directory: Path) -> list[LabeledTicket]:
    items: list[LabeledTicket] = module.load(directory)
    return items


class Corpus:
    """A loaded corpus with its frozen splits."""

    def __init__(self, name: str, items: list[LabeledTicket], splits: Splits) -> None:
        self.name = name
        self.items = items
        self.splits = splits

    @property
    def intents(self) -> list[str]:
        return sorted({item.intent for item in self.items})


def data_dir(name: str, settings: Settings) -> Path:
    return settings.data_dir / str(getattr(MODULES[name], "DATA", name))


def load(name: str, settings: Settings) -> Corpus:
    if name not in MODULES:
        raise ValueError(f"unknown dataset {name!r}; known: {', '.join(NAMES)}")
    module = MODULES[name]
    directory = data_dir(name, settings)
    items = _load_items(module, directory)
    if hasattr(module, "splits"):
        splits: Splits = module.splits(items, directory)
    else:
        splits = load_or_create_splits(name, items, settings.splits_dir / f"{name}.json")
    return Corpus(name, items, splits)


class CorpusCache:
    """Loads each corpus at most once (evaluation tools may meet runs of several datasets)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._loaded: dict[str, Corpus] = {}

    def get(self, name: str) -> Corpus:
        if name not in self._loaded:
            self._loaded[name] = load(name, self._settings)
        return self._loaded[name]


def tool_catalog(name: str, settings: Settings) -> ToolCatalog:
    """The corpus's own tool catalog (ABCD's agent buttons); ``ValueError`` if it has none."""
    module = MODULES[name]
    if not hasattr(module, "tool_catalog"):
        raise ValueError(f"{name} has no tool catalog of its own")
    catalog: ToolCatalog = module.tool_catalog(data_dir(name, settings))
    return catalog


def policy(
    name: str, settings: Settings, *, holdout: float = 0.0, seed: int = 0, corrupt: float = 0.0
) -> str:
    """The corpus's written guidelines (ABCD's agent guidelines); ``ValueError`` if it has none.
    ``holdout``: the share of documented procedures removed (seeded; see ``held_out_intents``);
    ``corrupt``: the share made wrong instead (the same seeded draw)."""
    module = MODULES[name]
    if not hasattr(module, "guidelines"):
        raise ValueError(f"{name} has no written guidelines")
    directory = data_dir(name, settings)
    if corrupt:
        text: str = module.guidelines(directory, corrupt=corrupt, seed=seed)
    elif holdout:
        text = module.guidelines(directory, holdout=holdout, seed=seed)
    else:
        text = module.guidelines(directory)
    return text


def held_out_intents(name: str, settings: Settings, holdout: float, seed: int) -> frozenset[str]:
    """The intents whose procedure ``policy(name, settings, holdout=..., seed=...)`` removes."""
    module = MODULES[name]
    if not hasattr(module, "held_out"):
        raise ValueError(f"{name} has no written guidelines")
    intents: frozenset[str] = module.held_out(data_dir(name, settings), holdout, seed)
    return intents

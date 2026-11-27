"""Frozen, stratified build / dev / test splits.

Splits are computed once, written to a manifest with a hash of each split's ticket ids, and
re-verified on every load, so no experiment can silently run on different data (and nothing is
ever tuned on the test split).
"""

import hashlib
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, model_validator

from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.eval.data import LabeledTicket


class SplitError(RuntimeError):
    pass


class SplitFractions(Frozen):
    build: Annotated[float, Field(gt=0, lt=1)] = 0.6
    dev: Annotated[float, Field(gt=0, lt=1)] = 0.2
    test: Annotated[float, Field(gt=0, lt=1)] = 0.2

    @model_validator(mode="after")
    def _sum_to_one(self) -> Self:
        if abs(self.build + self.dev + self.test - 1.0) > 1e-9:
            raise ValueError("split fractions must sum to 1")
        return self


class SplitManifest(Frozen):
    dataset: str
    seed: int
    fractions: SplitFractions
    counts: dict[str, int]
    sha256: dict[str, str]
    """Hash of the sorted ticket ids of each split."""


class Splits(Frozen):
    build: tuple[LabeledTicket, ...]
    dev: tuple[LabeledTicket, ...]
    test: tuple[LabeledTicket, ...]

    def named(self) -> dict[str, tuple[LabeledTicket, ...]]:
        return {"build": self.build, "dev": self.dev, "test": self.test}


def _hash_ids(ids: Sequence[TicketId]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def stratified_split(
    items: Sequence[LabeledTicket], fractions: SplitFractions, seed: int
) -> Splits:
    """Split every intent separately with the same proportions (deterministic for a seed)."""
    by_intent: dict[str, list[LabeledTicket]] = defaultdict(list)
    for item in sorted(items, key=lambda i: i.ticket.ticket_id):
        by_intent[item.intent].append(item)
    rng = random.Random(seed)
    build: list[LabeledTicket] = []
    dev: list[LabeledTicket] = []
    test: list[LabeledTicket] = []
    for intent in sorted(by_intent):
        group = by_intent[intent]
        rng.shuffle(group)
        n_dev = round(len(group) * fractions.dev)
        n_test = round(len(group) * fractions.test)
        dev += group[:n_dev]
        test += group[n_dev : n_dev + n_test]
        build += group[n_dev + n_test :]
    order = {item.ticket.ticket_id: i for i, item in enumerate(items)}

    def ordered(part: list[LabeledTicket]) -> tuple[LabeledTicket, ...]:
        return tuple(sorted(part, key=lambda i: order[i.ticket.ticket_id]))

    return Splits(build=ordered(build), dev=ordered(dev), test=ordered(test))


def manifest_for(
    dataset: str, splits: Splits, fractions: SplitFractions, seed: int
) -> SplitManifest:
    named = splits.named()
    return SplitManifest(
        dataset=dataset,
        seed=seed,
        fractions=fractions,
        counts={name: len(part) for name, part in named.items()},
        sha256={
            name: _hash_ids([i.ticket.ticket_id for i in part]) for name, part in named.items()
        },
    )


def load_or_create_splits(
    dataset: str,
    items: Sequence[LabeledTicket],
    manifest_path: Path,
    *,
    fractions: SplitFractions | None = None,
    seed: int = 13,
) -> Splits:
    """Create the splits the first time; afterwards recompute and verify against the manifest."""
    if manifest_path.exists():
        manifest = SplitManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        splits = stratified_split(items, manifest.fractions, manifest.seed)
        fresh = manifest_for(dataset, splits, manifest.fractions, manifest.seed)
        if fresh != manifest:
            raise SplitError(
                f"data no longer matches the frozen splits in {manifest_path}; "
                "refusing to continue (delete the manifest only if you mean to re-split)"
            )
        return splits
    chosen = fractions or SplitFractions()
    splits = stratified_split(items, chosen, seed)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = manifest_for(dataset, splits, chosen, seed)
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return splits


def sample(items: Sequence[LabeledTicket], n: int, seed: int) -> list[LabeledTicket]:
    """Uniform random sample without replacement (deterministic for a seed)."""
    if n > len(items):
        raise ValueError(f"cannot sample {n} of {len(items)} items")
    return random.Random(seed).sample(list(items), n)

"""Dialogue selection as a weighted dialogue-intent cover (WDIC), Orchestration-Free's Algorithm 1.

minimise  sum_i c_i x_i   subject to  sum_{i : intent in S_i} x_i >= 1  for every intent,
x_i in {0, 1}. Solved by LP relaxation, randomized rounding with alpha = ceil(ln |I|), and a
greedy completion that guarantees coverage (an O(log |I|)-approximation).
"""

import math
import random
from collections.abc import Iterable, Sequence
from typing import Protocol, cast

import numpy as np
import scipy.optimize  # pyright: ignore[reportMissingTypeStubs]
from numpy.typing import NDArray


class SelectionError(RuntimeError):
    pass


class _LPResult(Protocol):
    """The fields of ``scipy.optimize.OptimizeResult`` used here."""

    success: bool
    message: str
    x: NDArray[np.float64]


def _solve_lp_relaxation(weights: list[float], coverage: NDArray[np.float64]) -> list[float]:
    """min w.x  s.t.  coverage @ x >= 1,  0 <= x <= 1  (typed wrapper: scipy has no stubs)."""
    n_intents, n_dialogues = coverage.shape
    raw: object = scipy.optimize.linprog(  # pyright: ignore[reportUnknownMemberType]
        c=np.asarray(weights),
        A_ub=-coverage,
        b_ub=-np.ones(n_intents),
        bounds=[(0.0, 1.0)] * n_dialogues,
        method="highs",
    )
    result = cast("_LPResult", raw)
    if not result.success:  # pragma: no cover - a cover exists for a non-empty universe
        raise SelectionError(f"LP relaxation failed: {result.message}")
    solution: list[float] = result.x.tolist()
    return solution


def _union(sets: Iterable[frozenset[str]]) -> set[str]:
    merged: set[str] = set()
    for item in sets:
        merged |= item
    return merged


def select_dialogues(
    intent_sets: Sequence[frozenset[str]],
    costs: Sequence[float] | None = None,
    *,
    seed: int = 0,
) -> list[int]:
    """Indices of a small set of dialogues that together cover every intent.

    ``intent_sets[i]``: the (labelled) intents dialogue ``i`` exhibits. ``costs``: unit cost by
    default, or e.g. the number of utterances.
    """
    n = len(intent_sets)
    weights = [1.0] * n if costs is None else [float(c) for c in costs]
    if len(weights) != n:
        raise ValueError("one cost per dialogue is required")
    if any(w <= 0 for w in weights):
        raise ValueError("costs must be positive")
    universe = sorted(_union(intent_sets))
    if not universe:
        return []
    index = {intent: row for row, intent in enumerate(universe)}
    coverage: NDArray[np.float64] = np.zeros((len(universe), n), dtype=np.float64)
    for column, intents in enumerate(intent_sets):
        for intent in intents:
            coverage[index[intent], column] = 1.0

    fractional = _solve_lp_relaxation(weights, coverage)

    alpha = max(1, math.ceil(math.log(len(universe))))
    rng = random.Random(seed)
    chosen = {i for i in range(n) if rng.random() < min(1.0, alpha * fractional[i])}

    uncovered = set(universe) - _union(intent_sets[i] for i in chosen)
    while uncovered:
        best = max(
            (i for i in range(n) if i not in chosen),
            key=lambda i: (len(intent_sets[i] & uncovered) / weights[i], -i),
        )
        if not intent_sets[best] & uncovered:  # pragma: no cover - impossible, see above
            raise SelectionError("remaining intents cannot be covered")
        chosen.add(best)
        uncovered -= intent_sets[best]
    return sorted(chosen)

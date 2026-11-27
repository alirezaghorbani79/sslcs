"""Inter-rater agreement for ordinal ratings (the human rating of skill quality).

* ``krippendorff_alpha`` - Krippendorff's alpha with the nominal, ordinal or interval metric, for
  any number of raters and missing ratings (Krippendorff, 2011, "Computing Krippendorff's
  Alpha-Reliability");
* ``weighted_kappa`` - Cohen's kappa with quadratic weights for two raters.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import permutations
from typing import Literal

type Metric = Literal["nominal", "ordinal", "interval"]
type Ratings = Mapping[str, Mapping[str, int]]
"""rater -> unit -> rating (a rater may skip units)."""


def _coincidences(ratings: Ratings) -> dict[tuple[int, int], float]:
    """Coincidence matrix o_ck over pairable values (units rated by at least two raters)."""
    units: dict[str, list[int]] = {}
    for by_unit in ratings.values():
        for unit, value in by_unit.items():
            units.setdefault(unit, []).append(value)
    matrix: defaultdict[tuple[int, int], float] = defaultdict(float)
    for values in units.values():
        m = len(values)
        if m < 2:
            continue
        for a, b in permutations(range(m), 2):
            matrix[(values[a], values[b])] += 1 / (m - 1)
    return dict(matrix)


def _distance(metric: Metric, c: int, k: int, totals: Mapping[int, float]) -> float:
    if metric == "nominal":
        return 0.0 if c == k else 1.0
    if metric == "interval":
        return float((c - k) ** 2)
    low, high = min(c, k), max(c, k)
    between = sum(n for value, n in totals.items() if low <= value <= high)
    return (between - (totals[low] + totals[high]) / 2) ** 2


def krippendorff_alpha(ratings: Ratings, metric: Metric = "ordinal") -> float:
    """Alpha = 1 - D_observed / D_expected; 1 is perfect agreement, 0 is chance level.

    Raises ``ValueError`` when there is nothing to compare (fewer than two pairable values, or no
    variation at all)."""
    matrix = _coincidences(ratings)
    totals: defaultdict[int, float] = defaultdict(float)
    for (c, _), weight in matrix.items():
        totals[c] += weight
    n = sum(totals.values())
    if n < 2:
        raise ValueError("need at least two pairable ratings")
    values = sorted(totals)
    observed = sum(w * _distance(metric, c, k, totals) for (c, k), w in matrix.items())
    expected = sum(
        totals[c] * totals[k] * _distance(metric, c, k, totals) for c in values for k in values
    ) / (n - 1)
    if expected == 0:
        raise ValueError("no variation in the ratings: alpha is undefined")
    return 1 - observed / expected


def weighted_kappa(first: Sequence[int], second: Sequence[int], categories: Sequence[int]) -> float:
    """Cohen's kappa with quadratic weights for two raters over the same units."""
    if len(first) != len(second) or not first:
        raise ValueError("need the same, non-empty list of units for both raters")
    index = {c: i for i, c in enumerate(categories)}
    size = len(categories)
    if size < 2:
        raise ValueError("need at least two categories")
    n = len(first)
    observed = [[0.0] * size for _ in range(size)]
    for a, b in zip(first, second, strict=True):
        observed[index[a]][index[b]] += 1 / n
    rows = [sum(r) for r in observed]
    cols = [sum(observed[i][j] for i in range(size)) for j in range(size)]

    def weight(i: int, j: int) -> float:
        return ((i - j) / (size - 1)) ** 2

    disagreement = sum(weight(i, j) * observed[i][j] for i in range(size) for j in range(size))
    chance = sum(weight(i, j) * rows[i] * cols[j] for i in range(size) for j in range(size))
    if chance == 0:
        raise ValueError("no variation in the ratings: kappa is undefined")
    return 1 - disagreement / chance

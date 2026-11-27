"""Partition metrics: how well a grouping of tickets agrees with their gold intents.

Standard intent-discovery measures: Hungarian accuracy (``acc``), NMI with arithmetic-mean
normalisation, ARI, and homogeneity / completeness / V-measure.

A grouping is ``group id -> ticket ids``. Tickets in no group count as singleton groups, so
dropping hard tickets gains nothing; a ticket in several groups counts for the first. Only
labelled tickets are scored. Edge cases follow scikit-learn.
"""

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import (  # pyright: ignore[reportMissingTypeStubs]
    linear_sum_assignment,  # pyright: ignore[reportUnknownVariableType]
)

from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId

type Contingency = NDArray[np.int64]
"""Gold intents (rows) x groups (columns), ticket counts."""


class PartitionScores(Frozen):
    tickets: int
    """Labelled tickets scored."""
    assigned: int
    """Of these, tickets the method put into a group (the others count as singletons)."""
    overlapping: int
    """Tickets listed in more than one group (each counted for its first group)."""
    groups: int
    """Groups, singletons for unassigned tickets included."""
    gold_intents: int
    acc: float
    nmi: float
    ari: float
    homogeneity: float
    completeness: float
    v_measure: float


def contingency(
    groups: Mapping[str, Sequence[TicketId]],
    gold: Mapping[TicketId, str],
    tickets: Sequence[TicketId],
) -> tuple[Contingency, int, int]:
    """The contingency matrix of ``tickets`` (labelled ones only), plus the number of tickets the
    groups assign and the number listed in more than one group."""
    scored = list(dict.fromkeys(t for t in tickets if t in gold))
    wanted = set(scored)
    group_of: dict[TicketId, int] = {}
    overlapping: set[TicketId] = set()
    for index, members in enumerate(groups.values()):
        for ticket in members:
            if ticket not in wanted:
                continue
            if ticket in group_of:
                if group_of[ticket] != index:
                    overlapping.add(ticket)
                continue
            group_of[ticket] = index
    assigned = len(group_of)
    columns: dict[int, int] = {}
    cells: list[tuple[int, int]] = []
    intents = {intent: row for row, intent in enumerate(sorted({gold[t] for t in scored}))}
    for position, ticket in enumerate(scored):
        group = group_of.get(ticket, len(groups) + position)  # unassigned: its own singleton
        column = columns.setdefault(group, len(columns))
        cells.append((intents[gold[ticket]], column))
    table = np.zeros((len(intents), len(columns)), dtype=np.int64)
    for row, column in cells:
        table[row, column] += 1
    return table, assigned, len(overlapping)


def _entropy(counts: NDArray[np.int64]) -> float:
    """Entropy of non-empty counts (callers handle the empty table before)."""
    p = counts[counts > 0] / int(counts.sum())
    return float(-(p * np.log(p)).sum())


def _mutual_information(table: Contingency) -> float:
    total = int(table.sum())
    rows = table.sum(axis=1, keepdims=True)
    columns = table.sum(axis=0, keepdims=True)
    nonzero = table > 0
    joint = table[nonzero] / total
    expected = (rows @ columns)[nonzero] / (total * total)
    return max(0.0, float((joint * np.log(joint / expected)).sum()))


def hungarian_accuracy(table: Contingency) -> float:
    total = int(table.sum())
    if total == 0:
        return 1.0
    rows, columns = linear_sum_assignment(-table)  # pyright: ignore[reportUnknownVariableType]
    return float(table[rows, columns].sum()) / total  # pyright: ignore[reportUnknownArgumentType]


def adjusted_rand(table: Contingency) -> float:
    """From the pair-confusion matrix (as scikit-learn's ``adjusted_rand_score``)."""
    n = int(table.sum())
    sum_squares = int((table * table).sum())
    same_group = int((table.sum(axis=0) ** 2).sum()) - sum_squares  # same group, other intent
    same_intent = int((table.sum(axis=1) ** 2).sum()) - sum_squares  # same intent, other group
    both = sum_squares - n
    neither = n * n - same_group - same_intent - sum_squares
    if same_group == 0 and same_intent == 0:
        return 1.0
    numerator = 2.0 * (both * neither - same_intent * same_group)
    denominator = (both + same_intent) * (same_intent + neither) + (both + same_group) * (
        same_group + neither
    )
    return numerator / denominator


def normalised_mutual_information(table: Contingency) -> float:
    intents, groups = table.shape
    if intents == groups == 1 or intents == groups == 0:
        return 1.0
    mi = _mutual_information(table)
    if mi == 0:
        return 0.0
    normaliser = (_entropy(table.sum(axis=1)) + _entropy(table.sum(axis=0))) / 2
    return mi / normaliser


def homogeneity_completeness(table: Contingency) -> tuple[float, float, float]:
    if int(table.sum()) == 0:
        return 1.0, 1.0, 1.0
    mi = _mutual_information(table)
    h_intents = _entropy(table.sum(axis=1))
    h_groups = _entropy(table.sum(axis=0))
    homogeneity = mi / h_intents if h_intents else 1.0
    completeness = mi / h_groups if h_groups else 1.0
    total = homogeneity + completeness
    v_measure = 2 * homogeneity * completeness / total if total else 0.0
    return homogeneity, completeness, v_measure


def score_partition(
    groups: Mapping[str, Sequence[TicketId]],
    gold: Mapping[TicketId, str],
    tickets: Sequence[TicketId],
) -> PartitionScores:
    """Score the grouping of ``tickets`` against their gold intents (see the module docstring)."""
    table, assigned, overlapping = contingency(groups, gold, tickets)
    homogeneity, completeness, v_measure = homogeneity_completeness(table)
    return PartitionScores(
        tickets=int(table.sum()),
        assigned=assigned,
        overlapping=overlapping,
        groups=table.shape[1],
        gold_intents=table.shape[0],
        acc=round(hungarian_accuracy(table), 4),
        nmi=round(normalised_mutual_information(table), 4),
        ari=round(adjusted_rand(table), 4),
        homogeneity=round(homogeneity, 4),
        completeness=round(completeness, 4),
        v_measure=round(v_measure, 4),
    )

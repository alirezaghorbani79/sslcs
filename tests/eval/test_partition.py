import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sslcs.domain.ids import TicketId
from sslcs.eval.partition import (
    PartitionScores,
    adjusted_rand,
    contingency,
    homogeneity_completeness,
    normalised_mutual_information,
    score_partition,
)


def _case(
    truth: list[int], predicted: list[int]
) -> tuple[dict[str, list[TicketId]], dict[TicketId, str], list[TicketId]]:
    ids = [TicketId(f"t{i}") for i in range(len(truth))]
    groups: dict[str, list[TicketId]] = {}
    for ticket, group in zip(ids, predicted, strict=True):
        groups.setdefault(f"g{group}", []).append(ticket)
    gold = {ticket: f"intent{c}" for ticket, c in zip(ids, truth, strict=True)}
    return groups, gold, ids


# reference values computed with scikit-learn 1.9.1 (normalized_mutual_info_score,
# adjusted_rand_score, homogeneity_completeness_v_measure) on the same label vectors
REFERENCE = [
    (
        [0, 0, 0, 1, 1, 1, 2, 2],
        [0, 0, 1, 1, 1, 1, 2, 3],
        (0.75, 0.6980018100523221, 0.42857142857142855, 0.740187826963828, 0.6603651784168951),
    ),
    ([0, 0, 1, 1, 1], [0, 0, 0, 0, 0], (0.6, 0.0, 0.0, 0.0, 1.0)),
    ([0, 0, 1, 1, 1], [0, 1, 2, 3, 4], (0.4, 0.5897275217561565, 0.0, 1.0, 0.4181656600790515)),
]


@pytest.mark.parametrize(("truth", "predicted", "expected"), REFERENCE)
def test_matches_scikit_learn(
    truth: list[int], predicted: list[int], expected: tuple[float, float, float, float, float]
) -> None:
    scores = score_partition(*_case(truth, predicted))
    acc, nmi, ari, homogeneity, completeness = expected
    assert scores.acc == round(acc, 4)
    assert scores.nmi == round(nmi, 4)
    assert scores.ari == round(ari, 4)
    assert scores.homogeneity == round(homogeneity, 4)
    assert scores.completeness == round(completeness, 4)
    v = 2 * homogeneity * completeness / (homogeneity + completeness) if homogeneity else 0.0
    assert scores.v_measure == round(v, 4)


def test_identical_partition_scores_one_whatever_the_names() -> None:
    scores = score_partition(*_case([0, 0, 1, 1, 2], [7, 7, 3, 3, 5]))
    assert scores == PartitionScores(
        tickets=5,
        assigned=5,
        overlapping=0,
        groups=3,
        gold_intents=3,
        acc=1.0,
        nmi=1.0,
        ari=1.0,
        homogeneity=1.0,
        completeness=1.0,
        v_measure=1.0,
    )


def test_unassigned_tickets_count_as_singletons_and_unlabelled_ones_are_ignored() -> None:
    groups, gold, ids = _case([0, 0, 0, 1], [0, 0, 0, 1])
    del groups["g1"]  # ticket t3 left unassigned
    groups["g0"].append(TicketId("unlabelled"))
    scores = score_partition(groups, gold, [*ids, TicketId("unlabelled")])
    assert (scores.tickets, scores.assigned, scores.groups) == (4, 3, 2)
    assert scores.acc == 1.0  # the singleton is the best match for intent1
    # dropping a whole intent's tickets does not help: each becomes its own group
    groups, gold, ids = _case([0, 0, 1, 1], [0, 0, 1, 1])
    del groups["g1"]
    scores = score_partition(groups, gold, ids)
    assert scores.groups == 3
    assert scores.completeness < 1.0


def test_a_ticket_in_several_groups_counts_for_the_first() -> None:
    groups, gold, ids = _case([0, 0, 1, 1], [0, 0, 1, 1])
    groups["g1"].insert(0, ids[0])  # t0 also listed in the second group
    groups["g0"].append(ids[0])  # and twice in its own group: not an overlap
    scores = score_partition(groups, gold, ids)
    assert scores.overlapping == 1
    assert scores.acc == 1.0


def test_edge_cases() -> None:
    empty = score_partition({}, {}, [])
    assert (empty.tickets, empty.acc, empty.nmi, empty.ari, empty.v_measure) == (0, 1, 1, 1, 1)
    single = score_partition(*_case([0, 0, 0], [0, 0, 0]))
    assert (single.nmi, single.ari, single.homogeneity, single.completeness) == (1, 1, 1, 1)
    table, assigned, overlapping = contingency({}, {TicketId("a"): "x"}, [TicketId("a")] * 2)
    assert table.tolist() == [[1]]  # a ticket listed twice in ``tickets`` is scored once
    assert (assigned, overlapping) == (0, 0)


@settings(max_examples=60, deadline=None)
@given(
    st.integers(min_value=1, max_value=20).flatmap(
        lambda n: st.tuples(
            st.lists(st.integers(0, 4), min_size=n, max_size=n),
            st.lists(st.integers(0, 6), min_size=n, max_size=n),
        )
    )
)
def test_bounds_symmetry_and_renaming(case: tuple[list[int], list[int]]) -> None:
    truth, predicted = case
    scores = score_partition(*_case(truth, predicted))
    for value in (scores.acc, scores.nmi, scores.homogeneity, scores.completeness):
        assert 0.0 <= value <= 1.0
    assert -1.0 <= scores.ari <= 1.0
    renamed = score_partition(*_case(truth, [10 - p for p in predicted]))
    assert renamed == scores
    table, _, _ = contingency(*_case(truth, predicted))
    assert adjusted_rand(table) == pytest.approx(adjusted_rand(table.T))
    assert normalised_mutual_information(table) == pytest.approx(
        normalised_mutual_information(table.T)
    )
    homogeneity, completeness, _ = homogeneity_completeness(table)
    swapped_h, swapped_c, _ = homogeneity_completeness(np.ascontiguousarray(table.T))
    assert homogeneity == pytest.approx(swapped_c)
    assert completeness == pytest.approx(swapped_h)

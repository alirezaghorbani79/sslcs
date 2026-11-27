import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sslcs.baselines.clustering import (
    average_linkage,
    choose_k,
    cluster_units,
    silhouette,
    spherical_kmeans,
)
from sslcs.domain.ids import TicketId
from sslcs.domain.ticket import Ticket

# three tight, well separated directions, three points each (rows deliberately interleaved)
BLOBS = np.array(
    [
        [1.0, 0.02, 0.0],
        [0.0, 1.0, 0.03],
        [0.01, 0.0, 1.0],
        [0.98, 0.0, 0.05],
        [0.04, 0.97, 0.0],
        [0.0, 0.03, 0.99],
        [1.0, 0.05, 0.02],
        [0.02, 1.0, 0.0],
        [0.05, 0.01, 1.0],
    ],
    dtype=np.float32,
)
TRUTH = [0, 1, 2, 0, 1, 2, 0, 1, 2]


def _same_partition(a: list[int], b: list[int]) -> bool:
    pairs = {(x, y) for x, y in zip(a, b, strict=True)}
    return len(pairs) == len(set(a)) == len(set(b))


def test_kmeans_recovers_separated_groups_and_numbers_them_by_appearance() -> None:
    labels = spherical_kmeans(BLOBS, 3, seed=0).tolist()
    assert _same_partition(labels, TRUTH)
    assert labels[:3] == [0, 1, 2]  # relabelled by first appearance


def test_kmeans_is_deterministic_for_a_seed() -> None:
    first = spherical_kmeans(BLOBS, 2, seed=5)
    assert np.array_equal(first, spherical_kmeans(BLOBS, 2, seed=5))


def test_kmeans_edge_cases() -> None:
    assert spherical_kmeans(BLOBS, 1, seed=0).tolist() == [0] * 9
    assert sorted(spherical_kmeans(BLOBS, 9, seed=0).tolist()) == list(range(9))
    identical = np.ones((4, 3), dtype=np.float32)
    assert set(spherical_kmeans(identical, 3, seed=0).tolist()) == {0, 1, 2}  # duplicates split
    with pytest.raises(ValueError, match="k must be between"):
        spherical_kmeans(BLOBS, 10, seed=0)
    with pytest.raises(ValueError, match="k must be between"):
        spherical_kmeans(BLOBS, 0, seed=0)
    with pytest.raises(ValueError, match="non-empty"):
        spherical_kmeans(np.zeros((0, 3), dtype=np.float32), 1, seed=0)
    with pytest.raises(ValueError, match="n_init"):
        spherical_kmeans(BLOBS, 2, seed=0, n_init=0)


@settings(max_examples=40, deadline=None)
@given(
    st.integers(min_value=2, max_value=12).flatmap(
        lambda n: st.tuples(
            st.just(n),
            st.integers(min_value=1, max_value=n),
            st.lists(
                st.lists(st.floats(-1, 1, allow_nan=False), min_size=3, max_size=3),
                min_size=n,
                max_size=n,
            ),
        )
    ),
    st.integers(min_value=0, max_value=1000),
)
def test_kmeans_always_returns_exactly_k_non_empty_clusters(
    case: tuple[int, int, list[list[float]]], seed: int
) -> None:
    n, k, rows = case
    vectors = (np.array(rows) + np.eye(n, 3) * 1e-3).astype(np.float32)
    labels = spherical_kmeans(vectors, k, seed=seed, n_init=2)
    assert len(labels) == n
    assert set(labels.tolist()) == set(range(k))


def test_average_linkage_recovers_groups_deterministically() -> None:
    labels = average_linkage(BLOBS, 3).tolist()
    assert _same_partition(labels, TRUTH)
    assert average_linkage(BLOBS, 3).tolist() == labels
    assert average_linkage(BLOBS[:1], 1).tolist() == [0]


def test_silhouette() -> None:
    good = silhouette(BLOBS, np.array(TRUTH, dtype=np.int64))
    bad = silhouette(BLOBS, np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int64))
    assert good > 0.9 > bad
    assert silhouette(BLOBS, np.zeros(9, dtype=np.int64)) == 0.0  # one cluster
    assert silhouette(BLOBS, np.arange(9, dtype=np.int64)) == 0.0  # all singletons
    with pytest.raises(ValueError, match="one label per row"):
        silhouette(BLOBS, np.zeros(3, dtype=np.int64))


def test_choose_k_picks_the_natural_number_of_groups() -> None:
    k, labels = choose_k(BLOBS, [1, 2, 3, 4, 5, 99], seed=0)
    assert k == 3
    assert _same_partition(labels.tolist(), TRUTH)
    with pytest.raises(ValueError, match="no candidate"):
        choose_k(BLOBS, [1, 9], seed=0)


def test_cluster_units_keep_evidence_and_drop_duplicate_texts() -> None:
    tickets = [
        Ticket(ticket_id=TicketId("a"), text="refund"),
        Ticket(ticket_id=TicketId("b"), text="cancel"),
        Ticket(ticket_id=TicketId("c"), text="refund"),
    ]
    units, evidence = cluster_units(tickets, np.array([0, 1, 0], dtype=np.int64), prefix="km-")
    assert [(u.unit_id, u.texts) for u in units] == [
        ("km-000", ("refund",)),
        ("km-001", ("cancel",)),
    ]
    assert evidence == {"km-000": ["a", "c"], "km-001": ["b"]}
    with pytest.raises(ValueError, match="one label per ticket"):
        cluster_units(tickets, np.array([0], dtype=np.int64), prefix="x")

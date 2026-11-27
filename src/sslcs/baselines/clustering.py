"""Label-free clustering baselines: group raw tickets by embedding similarity, no LLM.

Each cluster becomes a routing unit whose texts are its tickets, so it is routed and scored by the
same code as a skill library.

* ``spherical_kmeans``: cosine k-means with k-means++ seeding, best of ``n_init`` restarts;
* ``average_linkage``: agglomerative clustering, average linkage on cosine distance;
* ``choose_k``: the candidate k with the best mean silhouette.

All functions are deterministic for a given seed.
"""

from collections import defaultdict
from collections.abc import Sequence
from typing import Final, cast

import numpy as np
import scipy.cluster.hierarchy  # pyright: ignore[reportMissingTypeStubs]
from numpy.typing import NDArray

from sslcs.application.routing import RoutingUnit
from sslcs.domain.ids import TicketId
from sslcs.domain.ticket import Ticket
from sslcs.ports.embedder import Vectors

type Labels = NDArray[np.int64]
"""Cluster index per row, ``0 .. k-1``."""

MAX_ITER: Final = 100


def _check(vectors: Vectors, k: int) -> None:
    if vectors.ndim != 2 or len(vectors) == 0:
        raise ValueError("need a non-empty (n, dimension) matrix")
    if not 1 <= k <= len(vectors):
        raise ValueError(f"k must be between 1 and {len(vectors)}, got {k}")


def _normalise(vectors: NDArray[np.floating]) -> NDArray[np.float64]:
    as64 = vectors.astype(np.float64)
    norms = np.linalg.norm(as64, axis=1, keepdims=True)
    return as64 / np.where(norms == 0, 1.0, norms)


def _plus_plus(points: NDArray[np.float64], k: int, rng: np.random.Generator) -> NDArray[np.int64]:
    """k-means++ seeding on cosine distance (1 - similarity)."""
    n = len(points)
    chosen = [int(rng.integers(n))]
    distance = 1.0 - points @ points[chosen[0]]
    for _ in range(1, k):
        weights = np.clip(distance, 0.0, None)
        total = float(weights.sum())
        if total <= 0:  # every point coincides with a chosen centre: take unused points in order
            unused = [i for i in range(n) if i not in chosen]
            chosen.append(unused[0])
        else:
            chosen.append(int(rng.choice(n, p=weights / total)))
        distance = np.minimum(distance, 1.0 - points @ points[chosen[-1]])
    return np.asarray(chosen, dtype=np.int64)


def _lloyd(points: NDArray[np.float64], centres: NDArray[np.float64]) -> tuple[Labels, float]:
    k = len(centres)
    labels = np.zeros(len(points), dtype=np.int64)
    for iteration in range(MAX_ITER):
        new = np.argmax(points @ centres.T, axis=1).astype(np.int64)
        if iteration and np.array_equal(new, labels):
            break
        labels = new
        for c in range(k):
            members = points[labels == c]
            if len(members) == 0:
                # re-seed an empty cluster with the point worst served by its centre
                fit = np.sum(points * centres[labels], axis=1)
                worst = int(np.argmin(fit))
                centres[c] = points[worst]
                labels[worst] = c
            else:
                mean = members.sum(axis=0)
                norm = float(np.linalg.norm(mean))
                centres[c] = mean / norm if norm > 0 else members[0]
    labels = _fill_empty(np.argmax(points @ centres.T, axis=1).astype(np.int64), points, centres)
    cohesion = float(np.sum(points * centres[labels]))
    return labels, cohesion


def _fill_empty(
    labels: Labels, points: NDArray[np.float64], centres: NDArray[np.float64]
) -> Labels:
    """Give every empty cluster the worst-fitting point of a cluster with several members, so
    exactly ``k`` groups come back even when points coincide (duplicate tickets)."""
    labels = labels.copy()
    for c in range(len(centres)):
        if np.any(labels == c):
            continue
        sizes = np.bincount(labels, minlength=len(centres))
        fit = np.sum(points * centres[labels], axis=1)
        fit[sizes[labels] < 2] = np.inf  # never empty another cluster
        worst = int(np.argmin(fit))
        labels[worst] = c
        centres[c] = points[worst]
    return labels


def _relabel(labels: Labels) -> Labels:
    """Number clusters by first appearance and close gaps, so equal partitions compare equal."""
    order: dict[int, int] = {}
    for value in labels.tolist():
        order.setdefault(int(value), len(order))
    return np.asarray([order[int(v)] for v in labels.tolist()], dtype=np.int64)


def spherical_kmeans(vectors: Vectors, k: int, *, seed: int, n_init: int = 10) -> Labels:
    """Cluster rows into ``k`` groups by cosine similarity; best of ``n_init`` restarts."""
    _check(vectors, k)
    if n_init < 1:
        raise ValueError("n_init must be at least 1")
    points = _normalise(vectors)
    rng = np.random.default_rng(seed)
    best: tuple[Labels, float] | None = None
    for _ in range(n_init):
        centres = points[_plus_plus(points, k, rng)].copy()
        labels, cohesion = _lloyd(points, centres)
        if best is None or cohesion > best[1] + 1e-12:
            best = (labels, cohesion)
    assert best is not None
    return _relabel(best[0])


def average_linkage(vectors: Vectors, k: int) -> Labels:
    """Agglomerative clustering (average linkage, cosine distance) cut into at most ``k``
    clusters. Deterministic."""
    _check(vectors, k)
    if len(vectors) == 1:
        return np.zeros(1, dtype=np.int64)
    points = _normalise(vectors)
    tree = cast(
        "NDArray[np.float64]",
        scipy.cluster.hierarchy.linkage(  # pyright: ignore[reportUnknownMemberType]
            points, method="average", metric="cosine"
        ),
    )
    raw: object = scipy.cluster.hierarchy.fcluster(  # pyright: ignore[reportUnknownMemberType]
        tree, t=k, criterion="maxclust"
    )
    return _relabel(np.asarray(cast("NDArray[np.int64]", raw), dtype=np.int64))


def silhouette(vectors: Vectors, labels: Labels) -> float:
    """Mean silhouette with cosine distance (singleton clusters score 0, as usual)."""
    points = _normalise(vectors)
    if len(points) != len(labels):
        raise ValueError("one label per row required")
    clusters = np.unique(labels)
    if len(clusters) < 2 or len(clusters) >= len(points):
        return 0.0
    distance = 1.0 - points @ points.T
    scores = np.zeros(len(points))
    for i in range(len(points)):
        own = labels == labels[i]
        if own.sum() == 1:
            continue
        a = float(distance[i, own].sum() / (own.sum() - 1))
        b = min(float(distance[i, labels == c].mean()) for c in clusters if c != labels[i])
        scores[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(scores.mean())


def choose_k(
    vectors: Vectors, candidates: Sequence[int], *, seed: int, n_init: int = 10
) -> tuple[int, Labels]:
    """The candidate k whose spherical k-means partition has the best silhouette (smallest k on
    ties)."""
    valid = sorted({k for k in candidates if 2 <= k < len(vectors)})
    if not valid:
        raise ValueError("no candidate k between 2 and n - 1")
    best: tuple[float, int, Labels] | None = None
    for k in valid:
        labels = spherical_kmeans(vectors, k, seed=seed, n_init=n_init)
        score = silhouette(vectors, labels)
        if best is None or score > best[0] + 1e-12:
            best = (score, k, labels)
    assert best is not None
    return best[1], best[2]


def cluster_units(
    tickets: Sequence[Ticket], labels: Labels, *, prefix: str
) -> tuple[list[RoutingUnit], dict[str, list[TicketId]]]:
    """One routing unit per cluster (texts: its tickets) and each unit's evidence tickets."""
    if len(tickets) != len(labels):
        raise ValueError("one label per ticket required")
    members: dict[int, list[Ticket]] = defaultdict(list)
    for ticket, label in zip(tickets, labels.tolist(), strict=True):
        members[int(label)].append(ticket)
    units: list[RoutingUnit] = []
    evidence: dict[str, list[TicketId]] = {}
    for label in sorted(members):
        unit_id = f"{prefix}{label:03d}"
        group = members[label]
        units.append(
            RoutingUnit(unit_id=unit_id, texts=tuple(dict.fromkeys(t.text for t in group)))
        )
        evidence[unit_id] = [t.ticket_id for t in group]
    return units, evidence

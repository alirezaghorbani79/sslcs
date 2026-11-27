"""Routing threshold calibrated on held-out in-domain requests from the training data.

Every request a library was induced from should be routed. Each one is scored with the texts of its
own ticket left out, so it cannot find itself; the threshold is the score that ``routed_share`` of
these requests reach. Scoring mirrors the router (mean of a unit's ``top_k`` best cosine scores).
Teacher-written intent examples stay in, since they cannot be traced to a ticket.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from sslcs.application.routing import routing_texts
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.skill import Skill
from sslcs.ports.embedder import Embedder


class Calibration(Frozen):
    threshold: float
    routed_share: float
    requests: int
    """Held-out requests the threshold was computed from."""
    top_scores: tuple[float, ...]
    """Each held-out request's best score (sorted), for reporting."""


def held_out_top_scores(
    skills: Sequence[Skill],
    requests: Mapping[TicketId, str],
    parents: Mapping[TicketId, TicketId],
    embedder: Embedder,
    *,
    top_k: int,
) -> list[float]:
    """Best routing score of each request with its own ticket's texts left out.

    ``requests``: id -> text of every request the skills cite as evidence; ``parents``: request
    id -> the ticket it came from (a request without an entry is its own ticket).
    """
    texts: list[str] = []
    owner: list[int] = []
    origin: list[TicketId | None] = []
    for index, skill in enumerate(skills):
        for text in routing_texts(skill):
            texts.append(text)
            owner.append(index)
            origin.append(None)
        for evidence in skill.provenance.evidence:
            if evidence in requests:
                texts.append(requests[evidence])
                owner.append(index)
                origin.append(parents.get(evidence, evidence))
    if not texts or not requests:
        return []
    ids = list(requests)
    query = embedder.embed_documents([requests[i] for i in ids])
    similarity = query @ embedder.embed_documents(texts).T
    owners = np.asarray(owner)
    best: list[float] = []
    for row, request_id in enumerate(ids):
        ticket = parents.get(request_id, request_id)
        keep = np.asarray([o != ticket for o in origin])
        scores: list[float] = []
        for index in range(len(skills)):
            columns = similarity[row, (owners == index) & keep]
            if columns.size:
                scores.append(float(np.sort(columns)[-top_k:].mean()))
        if scores:
            best.append(max(scores))
    return best


def calibrate_threshold(
    skills: Sequence[Skill],
    requests: Mapping[TicketId, str],
    parents: Mapping[TicketId, TicketId],
    embedder: Embedder,
    *,
    top_k: int,
    routed_share: float = 0.95,
) -> Calibration:
    if not 0 < routed_share <= 1:
        raise ValueError("routed_share must be in (0, 1]")
    scores = sorted(held_out_top_scores(skills, requests, parents, embedder, top_k=top_k))
    if not scores:
        raise ValueError("no held-out request to calibrate on")
    threshold = float(np.quantile(scores, 1 - routed_share))
    return Calibration(
        threshold=round(threshold, 4),
        routed_share=routed_share,
        requests=len(scores),
        top_scores=tuple(round(s, 4) for s in scores),
    )

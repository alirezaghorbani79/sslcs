"""Per-ticket paired comparison of two methods: top-1 hits and an exact McNemar test."""

import math
from collections.abc import Mapping, Sequence

from sslcs.application.routing import RouteResult
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.eval.coverage import UnitIntent


def top1_hits(
    routes: Sequence[RouteResult],
    gold: Mapping[TicketId, str],
    unit_intents: Mapping[str, UnitIntent],
    *,
    lenient: bool,
) -> dict[TicketId, bool]:
    """For every labelled ticket: does its best unit stand for the ticket's true intent?"""
    hits: dict[TicketId, bool] = {}
    for result in routes:
        if result.ticket_id not in gold:
            continue
        top = result.top
        mapping = unit_intents.get(top.unit_id) if top is not None else None
        if mapping is None:
            hits[result.ticket_id] = False
            continue
        stands_for = set(mapping.intents) if lenient else {mapping.intent}
        hits[result.ticket_id] = gold[result.ticket_id] in stands_for
    return hits


class McNemar(Frozen):
    both: int
    only_first: int
    only_second: int
    neither: int
    p_value: float
    """Exact two-sided p-value of the discordant counts under H0 (equal error rates)."""


def _log_binom_pmf(k: int, n: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2)


def exact_two_sided_p(k: int, n: int) -> float:
    """Two-sided exact binomial test of ``k`` successes in ``n`` trials with p = 0.5."""
    if n == 0:
        return 1.0
    tail = min(k, n - k)
    log_terms = [_log_binom_pmf(i, n) for i in range(tail + 1)]
    peak = max(log_terms)
    one_side = math.exp(peak) * sum(math.exp(t - peak) for t in log_terms)
    return min(1.0, 2 * one_side)


def mcnemar(first: Mapping[TicketId, bool], second: Mapping[TicketId, bool]) -> McNemar:
    """Paired test on the tickets both methods were scored on."""
    shared = sorted(set(first) & set(second))
    if not shared:
        raise ValueError("the two methods share no scored tickets")
    both = sum(first[t] and second[t] for t in shared)
    only_first = sum(first[t] and not second[t] for t in shared)
    only_second = sum(second[t] and not first[t] for t in shared)
    neither = len(shared) - both - only_first - only_second
    discordant = only_first + only_second
    return McNemar(
        both=both,
        only_first=only_first,
        only_second=only_second,
        neither=neither,
        p_value=exact_two_sided_p(only_first, discordant),
    )

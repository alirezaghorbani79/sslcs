"""Lexical router: Okapi BM25 over each unit's texts, no embeddings.

Each unit is one BM25 document (all its texts concatenated); negative keywords exclude a unit as in
the embedding router. Scores are raw BM25 values, so embedding route thresholds do not apply.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Final

from sslcs.application.routing import EXCLUDED, Route, RouteResult, RoutingUnit
from sslcs.domain.ticket import Ticket

_TOKEN: Final = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25:
    """Okapi BM25 with the usual parameters (k1 = 1.5, b = 0.75) and the non-negative IDF
    ``ln(1 + (N - df + 0.5) / (df + 0.5))``."""

    def __init__(self, documents: Sequence[Sequence[str]], *, k1: float = 1.5, b: float = 0.75):
        if not documents:
            raise ValueError("BM25 needs at least one document")
        self._k1, self._b = k1, b
        self._counts = [Counter(d) for d in documents]
        self._lengths = [len(d) for d in documents]
        self._average = sum(self._lengths) / len(documents) or 1.0
        frequency: Counter[str] = Counter()
        for counts in self._counts:
            frequency.update(counts.keys())
        n = len(documents)
        self._idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in frequency.items()}

    def scores(self, query: Sequence[str]) -> list[float]:
        terms = Counter(query)
        result: list[float] = []
        for counts, length in zip(self._counts, self._lengths, strict=True):
            norm = self._k1 * (1 - self._b + self._b * length / self._average)
            total = 0.0
            for term, repeats in terms.items():
                tf = counts.get(term, 0)
                if tf:
                    total += repeats * self._idf[term] * tf * (self._k1 + 1) / (tf + norm)
            result.append(total)
        return result


class LexicalRouter:
    """``TicketRouter`` that ranks units by BM25."""

    def __init__(self, units: Sequence[RoutingUnit]) -> None:
        self._units = [u for u in units if u.texts]
        self._index = (
            BM25([tokenize(" ".join(u.texts)) for u in self._units]) if self._units else None
        )
        self._negative = [tuple(k.lower() for k in u.negative_keywords) for u in self._units]

    @property
    def unit_ids(self) -> list[str]:
        return [u.unit_id for u in self._units]

    def route(self, tickets: Sequence[Ticket]) -> list[RouteResult]:
        results: list[RouteResult] = []
        for ticket in tickets:
            scores = self._index.scores(tokenize(ticket.text)) if self._index else []
            text = ticket.text.lower()
            for index, negatives in enumerate(self._negative):
                if any(keyword in text for keyword in negatives):
                    scores[index] = EXCLUDED
            order = sorted(range(len(scores)), key=lambda i: -scores[i])  # stable on ties
            ranked = tuple(
                Route(unit_id=self._units[i].unit_id, score=round(scores[i], 6)) for i in order
            )
            results.append(RouteResult(ticket_id=ticket.ticket_id, ranked=ranked))
        return results

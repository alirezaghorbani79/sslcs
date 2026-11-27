"""Coverage metrics: do held-out tickets reach a skill for their true intent?

Skills carry no intent label, so each skill is mapped to gold intents through its evidence
tickets, after induction. Two mappings are reported:

* **strict**: a skill stands for the majority intent of its evidence;
* **lenient**: a skill stands for every intent holding at least ``LENIENT_SHARE`` of its evidence,
  since one procedure can cover several dataset labels.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Annotated, Final

from pydantic import Field

from sslcs.application.routing import RouteResult
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.library import SkillLibrary

LENIENT_SHARE: Final = 0.30


class UnitIntent(Frozen):
    """The gold intents a knowledge unit (skill, flowchart node) stands for."""

    unit_id: str
    intent: str | None
    """Majority gold intent of the evidence (``None`` if no evidence ticket has a label)."""
    intents: tuple[str, ...]
    """Every intent with at least ``LENIENT_SHARE`` of the labelled evidence (sorted)."""
    purity: Annotated[float, Field(ge=0, le=1)]
    """Share of labelled evidence tickets with the majority intent."""
    evidence: int


class MappingScores(Frozen):
    intents_covered: int
    missing_intents: tuple[str, ...]
    coverage_at: dict[int, float]
    """k -> share of tickets whose true intent is among the intents of their top-k skills."""
    mrr: float
    """Mean reciprocal rank of the first skill standing for the true intent."""
    per_intent_coverage: dict[str, float]
    """Coverage@1 for each gold intent."""


class CoverageReport(Frozen):
    tickets: int
    threshold: float
    unrouted_rate: float
    """Diagnostic: share of tickets whose best score is below ``threshold``."""
    units: int
    """Knowledge units routed over (skills, or a baseline's flowchart nodes)."""
    intents_total: int
    lenient_share: float
    strict: MappingScores
    lenient: MappingScores
    unit_intents: dict[str, UnitIntent]


def map_unit_intents(
    evidence: Mapping[str, Sequence[TicketId]],
    gold: Mapping[TicketId, str],
    *,
    share: float = LENIENT_SHARE,
) -> dict[str, UnitIntent]:
    """Map each unit to gold intents through the tickets it was built from (its evidence)."""
    mapping: dict[str, UnitIntent] = {}
    for unit_id, tickets in evidence.items():
        labels = Counter(gold[t] for t in tickets if t in gold)
        total = sum(labels.values())
        if total:
            intent, count = labels.most_common(1)[0]
            mapping[unit_id] = UnitIntent(
                unit_id=unit_id,
                intent=intent,
                intents=tuple(sorted(i for i, c in labels.items() if c / total >= share)),
                purity=round(count / total, 4),
                evidence=total,
            )
        else:
            mapping[unit_id] = UnitIntent(
                unit_id=unit_id, intent=None, intents=(), purity=0.0, evidence=0
            )
    return mapping


def map_skill_intents(
    library: SkillLibrary, gold: Mapping[TicketId, str], *, share: float = LENIENT_SHARE
) -> dict[str, UnitIntent]:
    evidence: dict[str, Sequence[TicketId]] = {
        s.skill_id: s.provenance.evidence for s in library.active()
    }
    return map_unit_intents(evidence, gold, share=share)


def _scores(
    routes: Sequence[RouteResult],
    gold: Mapping[TicketId, str],
    stands_for: Mapping[str, frozenset[str]],
    inventory: Sequence[str],
    ks: Sequence[int],
) -> MappingScores:
    hits = dict.fromkeys(ks, 0)
    reciprocal = 0.0
    per_intent_total: Counter[str] = Counter()
    per_intent_hit: Counter[str] = Counter()
    for result in routes:
        truth = gold[result.ticket_id]
        per_intent_total[truth] += 1
        matches = [truth in stands_for.get(r.unit_id, frozenset()) for r in result.ranked]
        if True in matches:
            reciprocal += 1.0 / (matches.index(True) + 1)
        for k in ks:
            if any(matches[:k]):
                hits[k] += 1
        if matches[:1] == [True]:
            per_intent_hit[truth] += 1
    n = len(routes)
    covered: set[str] = set()
    for intents in stands_for.values():
        covered |= intents
    return MappingScores(
        intents_covered=len(covered & set(inventory)),
        missing_intents=tuple(i for i in inventory if i not in covered),
        coverage_at={k: round(hits[k] / n, 4) for k in ks},
        mrr=round(reciprocal / n, 4),
        per_intent_coverage={
            intent: round(per_intent_hit[intent] / per_intent_total[intent], 4)
            for intent in sorted(per_intent_total)
        },
    )


def evaluate_coverage(
    routes: Sequence[RouteResult],
    gold: Mapping[TicketId, str],
    unit_intents: Mapping[str, UnitIntent],
    *,
    threshold: float,
    ks: Sequence[int] = (1, 3),
    all_intents: Sequence[str] | None = None,
    lenient_share: float = LENIENT_SHARE,
) -> CoverageReport:
    """Score routing results against gold intents under both mappings.

    ``all_intents``: the intent inventory to report coverage against (default: intents present
    in ``gold`` for the routed tickets). ``lenient_share`` is recorded in the report; it must be
    the share ``skill_intents`` was computed with.
    """
    evaluated = [r for r in routes if r.ticket_id in gold]
    if not evaluated:
        raise ValueError("no routed ticket has a gold label")
    present = {gold[r.ticket_id] for r in evaluated}
    inventory = sorted(set(all_intents) if all_intents is not None else present)
    strict = {
        uid: frozenset({m.intent} if m.intent is not None else ())
        for uid, m in unit_intents.items()
    }
    lenient = {uid: frozenset(m.intents) for uid, m in unit_intents.items()}
    unrouted = sum(not r.routed(threshold) for r in evaluated)
    return CoverageReport(
        tickets=len(evaluated),
        threshold=threshold,
        unrouted_rate=round(unrouted / len(evaluated), 4),
        units=len(unit_intents),
        intents_total=len(inventory),
        lenient_share=lenient_share,
        strict=_scores(evaluated, gold, strict, inventory, ks),
        lenient=_scores(evaluated, gold, lenient, inventory, ks),
        unit_intents=dict(unit_intents),
    )

"""Coverage as a function of the number of raw tickets read.

Each run is compared with two references computed from the same sample:

* achievable ceiling: share of evaluation tickets whose intent appears in the sample at all;
* supervised ceiling: the same embedding router over the sample's tickets grouped by gold intent.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence

from sslcs.application.routing import Router, RouterConfig, RoutingUnit
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.eval.coverage import UnitIntent, evaluate_coverage
from sslcs.eval.data import LabeledTicket, gold_intents, tickets
from sslcs.ports.embedder import Embedder


class SampleReference(Frozen):
    intents_in_sample: int
    achievable_ceiling: float
    """Share of evaluation tickets whose intent occurs in the sample."""
    supervised_coverage_at_1: float


def intents_in(sample: Sequence[LabeledTicket]) -> set[str]:
    return {item.intent for item in sample}


def achievable_ceiling(present: set[str], evaluation: Sequence[LabeledTicket]) -> float:
    if not evaluation:
        raise ValueError("no evaluation tickets")
    return round(sum(item.intent in present for item in evaluation) / len(evaluation), 4)


def supervised_library(
    sample: Sequence[LabeledTicket],
) -> tuple[list[RoutingUnit], dict[str, UnitIntent]]:
    """One routing unit per gold intent, represented by the sample's tickets of that intent."""
    texts: dict[str, list[str]] = defaultdict(list)
    for item in sample:
        texts[item.intent].append(item.ticket.text)
    units = [RoutingUnit(unit_id=intent, texts=tuple(t)) for intent, t in sorted(texts.items())]
    mapping = {
        intent: UnitIntent(
            unit_id=intent, intent=intent, intents=(intent,), purity=1.0, evidence=len(t)
        )
        for intent, t in texts.items()
    }
    return units, mapping


def sample_reference(
    sample: Sequence[LabeledTicket],
    evaluation: Sequence[LabeledTicket],
    embedder: Embedder,
    config: RouterConfig | None = None,
) -> SampleReference:
    present = intents_in(sample)
    units, mapping = supervised_library(sample)
    routes = Router(units, embedder, config).route(tickets(evaluation))
    report = evaluate_coverage(routes, gold_intents(evaluation), mapping, threshold=0.0)
    return SampleReference(
        intents_in_sample=len(present),
        achievable_ceiling=achievable_ceiling(present, evaluation),
        supervised_coverage_at_1=report.lenient.coverage_at[1],
    )


class RunPoint(Frozen):
    name: str
    n: int
    seed: int
    skills: int
    intents_found: int
    """Intents the library covers (lenient mapping)."""
    intents_total: int
    """Intents in the whole dataset."""
    coverage_lenient: float
    coverage_strict: float
    mrr_lenient: float
    reference: SampleReference

    @property
    def found_share(self) -> float:
        """Intents covered / intents present in the sample."""
        return self.intents_found / self.reference.intents_in_sample

    @property
    def efficiency(self) -> float:
        """Coverage relative to the achievable ceiling of the sample."""
        return self.coverage_lenient / self.reference.achievable_ceiling

    @property
    def supervised_ratio(self) -> float:
        """Coverage relative to a labelled library built from the same tickets."""
        return self.coverage_lenient / self.reference.supervised_coverage_at_1


def sample_of(
    run_tickets: Sequence[TicketId], labelled: Mapping[TicketId, LabeledTicket]
) -> list[LabeledTicket]:
    return [labelled[t] for t in run_tickets]

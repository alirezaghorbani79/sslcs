"""A simulated operator for routing feedback.

Marks a ticket as *wrong skill* when it was routed away from a skill that handles its gold intent.
A skill handles an intent when that intent makes up at least ``LENIENT_SHARE`` of its evidence (the
lenient evaluation mapping). The teacher only sees the resulting labels, never the gold intents.
"""

from collections import Counter
from collections.abc import Mapping, Sequence

from sslcs.application.routing import RouteResult
from sslcs.domain.feedback import WrongSkill
from sslcs.domain.ids import SkillId, TicketId
from sslcs.domain.library import SkillLibrary
from sslcs.eval.coverage import LENIENT_SHARE


def intent_owners(
    library: SkillLibrary, gold: Mapping[TicketId, str], share: float = LENIENT_SHARE
) -> dict[str, list[SkillId]]:
    """intent -> skills that handle it, the one with most evidence of that intent first."""
    owners: dict[str, list[tuple[int, SkillId]]] = {}
    for skill in library.active():
        counts = Counter(gold[t] for t in skill.provenance.evidence if t in gold)
        total = sum(counts.values())
        for intent, count in counts.items():
            if count / total >= share:
                owners.setdefault(intent, []).append((count, skill.skill_id))
    return {
        intent: [sid for _, sid in sorted(pairs, key=lambda p: (-p[0], p[1]))]
        for intent, pairs in owners.items()
    }


class RoutingOperator:
    """Labels every misrouted ticket of a batch as ``WrongSkill``."""

    def __init__(self, gold: Mapping[TicketId, str], operator_id: str = "simulated") -> None:
        self._gold = gold
        self._operator_id = operator_id

    def label(self, routes: Sequence[RouteResult], library: SkillLibrary) -> list[WrongSkill]:
        owners = intent_owners(library, self._gold)
        labels: list[WrongSkill] = []
        for result in routes:
            intent = self._gold.get(result.ticket_id)
            if intent is None:
                continue  # the operator cannot judge a ticket it has no answer for
            handlers = owners.get(intent, [])
            top = result.top
            routed = SkillId(top.unit_id) if top is not None else None
            if routed is not None and routed in handlers:
                continue
            labels.append(
                WrongSkill(
                    ticket_id=result.ticket_id,
                    skill_id=routed,
                    expected_skill=handlers[0] if handlers else None,
                    operator_id=self._operator_id,
                )
            )
        return labels

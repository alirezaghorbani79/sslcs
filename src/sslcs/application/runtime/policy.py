"""Policy guard: the logical layer, enforced in code.

* Escalation rules are checked whenever the bindings change; natural-language parts only on new
  customer text, optionally with a stricter ``escalation_judge``.
* Invariants are checked before every tool they guard; an unverifiable condition (``UNKNOWN``)
  counts as violated.
* Tools declared with ``requires_confirmation`` need the customer's explicit agreement first.
"""

from sslcs.domain.base import Frozen
from sslcs.domain.conditions import Bindings, NLJudge, Truth, evaluate
from sslcs.domain.ids import QueueName, RuleId
from sslcs.domain.layers import PolicyLayer


class PolicyDecision(Frozen):
    rule_id: RuleId
    queue: QueueName
    reason: str


class PolicyGuard:
    def __init__(
        self,
        policy: PolicyLayer,
        judge: NLJudge | None = None,
        escalation_judge: NLJudge | None = None,
    ) -> None:
        self._policy = policy
        self._judge = judge
        self._escalation_judge = escalation_judge or judge

    def escalation(self, bindings: Bindings, *, include_nl: bool) -> PolicyDecision | None:
        """The first escalation rule that holds, if any."""
        judge = self._escalation_judge if include_nl else None
        for rule in self._policy.escalation_rules:
            if evaluate(rule.when, bindings, judge) is Truth.TRUE:
                return PolicyDecision(
                    rule_id=rule.rule_id, queue=rule.queue, reason=rule.description
                )
        return None

    def before_tool(self, tool: str, bindings: Bindings) -> PolicyDecision | None:
        """The first invariant guarding ``tool`` that does not provably hold, if any."""
        for invariant in self._policy.invariants:
            if tool not in invariant.guards:
                continue
            truth = evaluate(invariant.must_hold, bindings, self._judge)
            if truth is not Truth.TRUE:
                why = "does not hold" if truth is Truth.FALSE else "could not be verified"
                return PolicyDecision(
                    rule_id=invariant.rule_id,
                    queue=invariant.queue,
                    reason=f"{invariant.description} ({why})",
                )
        return None

    def confirmation_needed(self, tool: str) -> str | None:
        """The declared effect of ``tool`` if the customer must confirm it first, else ``None``."""
        for effect in self._policy.side_effects:
            if effect.tool == tool and effect.requires_confirmation:
                return effect.description
        return None

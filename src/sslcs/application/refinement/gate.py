"""Regression gate: a candidate library may not break cases that were already handled correctly.

The gate compares per-case correctness on a frozen regression set before and after a patch. A case
is *broken* if it was correct before and is wrong after, *fixed* if the opposite. The patch is
accepted only if the share of previously correct cases it breaks stays within the tolerance.
"""

from collections.abc import Callable, Mapping
from typing import Annotated, Final

from pydantic import Field

from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.library import SkillLibrary

type Evaluator = Callable[[SkillLibrary], Mapping[TicketId, bool]]
"""Per-case correctness of a library on the regression set."""

DEFAULT_TOLERANCE: Final = 0.01


class GateDecision(Frozen):
    accepted: bool
    correct_before: int
    correct_after: int
    fixed: int
    broken: int
    regression_rate: Annotated[float, Field(ge=0, le=1)]
    """broken / correct_before (0 when nothing was correct before)."""


def compare(
    before: Mapping[TicketId, bool], after: Mapping[TicketId, bool]
) -> tuple[int, int, int, int]:
    """(correct before, correct after, fixed, broken) over the cases both evaluations scored."""
    shared = set(before) & set(after)
    if not shared:
        raise ValueError("the two evaluations share no cases")
    correct_before = sum(before[t] for t in shared)
    correct_after = sum(after[t] for t in shared)
    fixed = sum(after[t] and not before[t] for t in shared)
    broken = sum(before[t] and not after[t] for t in shared)
    return correct_before, correct_after, fixed, broken


class RegressionGate:
    def __init__(self, evaluate: Evaluator, tolerance: float = DEFAULT_TOLERANCE) -> None:
        if not 0 <= tolerance < 1:
            raise ValueError("tolerance must be in [0, 1)")
        self._evaluate = evaluate
        self.tolerance = tolerance

    def evaluate(self, library: SkillLibrary) -> Mapping[TicketId, bool]:
        return self._evaluate(library)

    def judge(
        self, before: Mapping[TicketId, bool], candidate: SkillLibrary
    ) -> tuple[GateDecision, Mapping[TicketId, bool]]:
        """The decision for ``candidate`` and its per-case results (reused if it is accepted)."""
        after = self._evaluate(candidate)
        correct_before, correct_after, fixed, broken = compare(before, after)
        rate = broken / correct_before if correct_before else 0.0
        decision = GateDecision(
            accepted=rate <= self.tolerance,
            correct_before=correct_before,
            correct_after=correct_after,
            fixed=fixed,
            broken=broken,
            regression_rate=round(rate, 6),
        )
        return decision, after

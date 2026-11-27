"""One round of the operator-feedback loop.

    batch of tickets -> route with the current library -> operator labels the errors
    -> teacher proposes patches -> regression gate judges each patch in turn
    -> accepted patches form the next library version

Patches are judged one at a time against the library with the earlier accepted patches applied, so
the gate measures one patch at a time. A patch against a skill version that an accepted patch has
replaced is rejected by the library (optimistic versioning); it can be proposed again next round.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Literal, Protocol

from sslcs.application.refinement.gate import GateDecision, RegressionGate
from sslcs.application.refinement.proposer import (
    propose_new_skills,
    propose_rewrite,
    propose_routing_fix,
    sort_labels,
)
from sslcs.application.repair import RepairFailedError
from sslcs.application.routing import RouteResult, TicketRouter
from sslcs.application.teacher import Teacher
from sslcs.domain.base import Frozen
from sslcs.domain.feedback import FeedbackLabel
from sslcs.domain.ids import TicketId
from sslcs.domain.library import SkillLibrary
from sslcs.domain.patch import AddSkill, SkillPatch
from sslcs.domain.result import Err, Ok
from sslcs.domain.ticket import Ticket
from sslcs.domain.tools import ToolCatalog

type RouterFactory = Callable[[SkillLibrary], TicketRouter]
type PatchKind = Literal["routing_fix", "new_skill", "rewrite"]
type Progress = Callable[[str], None]


class Operator(Protocol):
    """Anything that labels the errors in a batch of routed tickets (simulated or human)."""

    def label(
        self, routes: Sequence[RouteResult], library: SkillLibrary
    ) -> Sequence[FeedbackLabel]: ...


class PatchRecord(Frozen):
    kind: PatchKind
    skill_id: str
    accepted: bool
    reason: str
    """Why it was rejected (gate, version conflict), or "accepted"."""
    decision: GateDecision | None = None


class RoundReport(Frozen):
    index: int
    tickets: int
    labels: int
    labels_by_kind: dict[str, int]
    proposed: int
    accepted: int
    failed: tuple[str, ...]
    """Proposals that could not be produced (the teacher's answer stayed invalid)."""
    patches: tuple[PatchRecord, ...]
    skills_before: int
    skills_after: int


def _noop(_: str) -> None:
    return None


class FeedbackLoop:
    def __init__(
        self,
        teacher: Teacher,
        router_for: RouterFactory,
        operator: Operator,
        gate: RegressionGate,
        *,
        catalog: ToolCatalog,
        tickets: Mapping[TicketId, Ticket],
        fixed_catalog: bool = False,
        max_repairs: int = 3,
        progress: Progress = _noop,
    ) -> None:
        self._teacher = teacher
        self._router_for = router_for
        self._operator = operator
        self._gate = gate
        self._catalog = catalog
        self._tickets = tickets
        self._fixed_catalog = fixed_catalog
        self._max_repairs = max_repairs
        self._progress = progress

    @property
    def catalog(self) -> ToolCatalog:
        """The tool catalog, including tools added for new skills in earlier rounds."""
        return self._catalog

    def run_round(
        self, index: int, library: SkillLibrary, batch: Sequence[Ticket]
    ) -> tuple[SkillLibrary, RoundReport]:
        routes = self._router_for(library).route(batch)
        labels = list(self._operator.label(routes, library))
        kinds: dict[str, int] = {}
        for label in labels:
            kinds[label.kind] = kinds.get(label.kind, 0) + 1
        self._progress(f"round {index}: {len(labels)} of {len(batch)} tickets labelled wrong")

        proposals, failed = self._propose(library, labels)
        self._progress(f"round {index}: {len(proposals)} patches proposed, {len(failed)} failed")

        current = library
        baseline = self._gate.evaluate(current)
        records: list[PatchRecord] = []
        for kind, patch in proposals:
            record, current, baseline = self._judge(kind, patch, current, baseline)
            records.append(record)
            verdict = "accepted" if record.accepted else f"rejected ({record.reason})"
            self._progress(f"  {kind} {record.skill_id}: {verdict}")
        report = RoundReport(
            index=index,
            tickets=len(batch),
            labels=len(labels),
            labels_by_kind=kinds,
            proposed=len(proposals),
            accepted=sum(r.accepted for r in records),
            failed=tuple(failed),
            patches=tuple(records),
            skills_before=len(library.active()),
            skills_after=len(current.active()),
        )
        return current, report

    def _propose(
        self, library: SkillLibrary, labels: Sequence[FeedbackLabel]
    ) -> tuple[list[tuple[PatchKind, SkillPatch]], list[str]]:
        work = sort_labels(labels, self._tickets)
        proposals: list[tuple[PatchKind, SkillPatch]] = []
        failed: list[str] = []
        if work.missing:
            new = propose_new_skills(
                self._teacher,
                work.missing,
                library,
                self._catalog,
                fixed_catalog=self._fixed_catalog,
                max_repairs=self._max_repairs,
            )
            self._catalog = new.catalog  # added tools are harmless even if no skill is accepted
            for added in new.added:
                proposals.append(("new_skill", added))
            failed += [f"new_skill {sid}" for sid in new.failed]
            for skill_id, joined in new.joined:  # tickets an existing skill handles after all
                work.incoming.setdefault(skill_id, []).extend((t, "no skill") for t in joined)
        for skill_id in work.skills_to_route:
            skill = library.get(skill_id)
            if skill is None or not skill.is_active:
                continue
            evidence = [
                self._tickets[t].text for t in skill.provenance.evidence if t in self._tickets
            ]
            try:
                fix = propose_routing_fix(
                    self._teacher,
                    skill,
                    work.incoming.get(skill_id, []),
                    work.outgoing.get(skill_id, []),
                    evidence,
                    max_repairs=self._max_repairs,
                )
            except RepairFailedError:
                failed.append(f"routing_fix {skill_id}")
                continue
            if fix is not None:
                proposals.append(("routing_fix", fix))
        others = frozenset(s.skill_id for s in library.active())
        for skill_id, skill_labels in sorted(work.execution.items()):
            skill = library.get(skill_id)
            if skill is None or not skill.is_active:
                continue
            try:
                rewrite = propose_rewrite(
                    self._teacher,
                    skill,
                    skill_labels,
                    self._tickets,
                    catalog=self._catalog,
                    other_skill_ids=others - {skill_id},
                    max_repairs=self._max_repairs,
                )
            except RepairFailedError:
                failed.append(f"rewrite {skill_id}")
                continue
            proposals.append(("rewrite", rewrite))
        return proposals, failed

    def _judge(
        self,
        kind: PatchKind,
        patch: SkillPatch,
        current: SkillLibrary,
        baseline: Mapping[TicketId, bool],
    ) -> tuple[PatchRecord, SkillLibrary, Mapping[TicketId, bool]]:
        skill_id = patch.skill.skill_id if isinstance(patch, AddSkill) else patch.skill_id
        match current.apply(patch):
            case Err(error=rejected):
                return (
                    PatchRecord(
                        kind=kind, skill_id=skill_id, accepted=False, reason=rejected.reason
                    ),
                    current,
                    baseline,
                )
            case Ok(value=candidate):
                pass
        decision, after = self._gate.judge(baseline, candidate)
        if decision.accepted:
            record = PatchRecord(
                kind=kind, skill_id=skill_id, accepted=True, reason="accepted", decision=decision
            )
            return record, candidate, after
        reason = f"regression {decision.regression_rate:.3f} > {self._gate.tolerance}"
        return (
            PatchRecord(
                kind=kind, skill_id=skill_id, accepted=False, reason=reason, decision=decision
            ),
            current,
            baseline,
        )

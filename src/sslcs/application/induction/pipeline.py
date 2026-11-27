"""Induction orchestration: an initial round, then gap-filling rounds.

Round 0: the teacher groups a sample of tickets into skills, proposes the shared tool catalog and
writes one validated skill per group; overlapping skills are merged.
Round r > 0: pool tickets the current library cannot route go back to the teacher. Tickets that
belong to an existing skill enrich it (evidence and intent examples); the rest become new skills.

Optional discovery steps audit each group for misfits and place left-over tickets into a known
group, a skill or a new group, using only the round's own tickets. The pipeline only sees ticket
text, never labels.
"""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Literal, TypedDict

from pydantic import Field

from sslcs.application.budget import TaskUsage
from sslcs.application.induction.models import TicketGroup
from sslcs.application.induction.steps import (
    PARENT,
    Group,
    Inventory,
    add_examples,
    audit_group,
    decide_merge,
    find_overlaps,
    place_leftovers,
    propose_catalog,
    propose_inventory,
    refine_group,
    split_requests,
    write_skill,
)
from sslcs.application.repair import RepairFailedError
from sslcs.application.routing import SkillRouter
from sslcs.application.teacher import Teacher
from sslcs.domain.base import Frozen
from sslcs.domain.ids import SkillId, TicketId, ToolName
from sslcs.domain.library import SkillLibrary
from sslcs.domain.skill import Skill
from sslcs.domain.ticket import Ticket
from sslcs.domain.tools import ToolCatalog
from sslcs.ports.embedder import Embedder

type Progress = Callable[[str], None]


class _DiscoveryReport(TypedDict):
    audited_out: int
    leftovers: int
    leftover_groups: tuple[SkillId, ...]
    refined: tuple[SkillId, ...]
    refined_into: int


class InductionConfig(Frozen):
    gap_rounds: Annotated[int, Field(ge=0)] = 1
    gap_sample_size: Annotated[int, Field(ge=1)] = 80
    """Unrouted tickets sent to the teacher per gap-filling round."""
    route_threshold: Annotated[float, Field(ge=-1, le=1)] = 0.82
    """A pool ticket whose best routing score is below this is a gap candidate.

    Set for recall: a covered ticket sent to the teacher just enriches its existing skill, while a
    missed gap loses an intent."""
    split_requests: bool = False
    """Split compound tickets into their separate requests before grouping."""
    split_batch_size: Annotated[int, Field(ge=1)] = 40
    audit_groups: bool = False
    """Discovery: take tickets needing a different outcome out of each proposed group."""
    place_leftovers: bool = False
    """Discovery: give unassigned and audited-out tickets a group or a skill of their own."""
    refine_groups: bool = False
    """Refinement: split groups whose tickets need different resolutions (granularity)."""
    refine_min_tickets: Annotated[int, Field(ge=2)] = 4
    """Only groups with at least this many tickets are checked for splitting."""
    merge_threshold: Annotated[float, Field(ge=-1, le=1)] = 0.92
    """Skills whose routing texts are at least this similar are checked for merging."""
    max_repairs: Annotated[int, Field(ge=0)] = 3
    max_tickets_per_skill: Annotated[int, Field(ge=1)] = 25
    max_intent_examples: Annotated[int, Field(ge=1)] = 12
    workers: Annotated[int, Field(ge=1)] = 4
    skill_input: Literal["tickets", "dialogues"] = "tickets"
    """What skills are written from: the group's tickets, or the whole past conversations they
    came from (ticket metadata ``DIALOGUE``; grouping always uses the ticket texts)."""
    backend_guidance: bool = True
    """With a fixed catalog, tell the teacher to look identifiers up instead of asking (off for
    catalogs of agent actions without lookups)."""


class WritingOptions(TypedDict):
    max_tickets: int
    max_repairs: int
    policy: str | None
    real_backend: bool
    dialogues: bool


class FailedGroup(Frozen):
    skill_id: str
    tickets: int
    problems: tuple[str, ...]


class MergeRecord(Frozen):
    first: SkillId
    second: SkillId
    similarity: float
    merged: bool
    reason: str


class RoundReport(Frozen):
    index: int
    kind: Literal["initial", "gap_fill"]
    tickets: int
    """Tickets the teacher analysed in this round."""
    groups: int
    created: tuple[SkillId, ...]
    failed: tuple[FailedGroup, ...]
    enriched: tuple[SkillId, ...]
    """Existing skills that received the round's tickets as evidence / examples."""
    unassigned: int
    """Tickets the round leaves without a skill (after leftover placement, if enabled)."""
    new_tools: tuple[ToolName, ...]
    merges: tuple[MergeRecord, ...]
    audited_out: int = 0
    """Tickets the group audit took out of their proposed group."""
    leftovers: int = 0
    """Tickets sent to leftover placement (audited out + unassigned)."""
    leftover_groups: tuple[SkillId, ...] = ()
    """New groups founded by leftover placement."""
    refined: tuple[SkillId, ...] = ()
    """Groups the refinement step split."""
    refined_into: int = 0
    """Groups the split groups became."""
    requests: int = 0
    """Requests the round's tickets were split into (0: splitting off)."""


class InductionResult(Frozen):
    library: SkillLibrary
    catalog: ToolCatalog
    rounds: tuple[RoundReport, ...]
    used_tickets: tuple[TicketId, ...]
    """Every ticket shown to the teacher."""
    teacher_usage: dict[str, TaskUsage]
    requests: tuple[Ticket, ...] = ()
    """Requests split off compound tickets (their ids end in ``#r<k>``; empty: splitting off)."""


def _noop(_: str) -> None:
    pass


class InductionPipeline:
    def __init__(
        self,
        teacher: Teacher,
        embedder: Embedder,
        config: InductionConfig | None = None,
        progress: Progress | None = None,
    ) -> None:
        self._teacher = teacher
        self._embedder = embedder
        self._config = config or InductionConfig()
        self._progress = progress or _noop
        self._seen: dict[TicketId, Ticket] = {}
        self._fixed_catalog: ToolCatalog | None = None
        self._policy: str | None = None
        self._split: list[Ticket] = []

    def run(
        self,
        sample: Sequence[Ticket],
        gap_pool: Sequence[Ticket] = (),
        *,
        catalog: ToolCatalog | None = None,
        policy: str | None = None,
    ) -> InductionResult:
        """``sample``: tickets for the initial round; ``gap_pool``: tickets to search for gaps.

        ``catalog``: a fixed tool catalog (a real backend's API); the teacher then writes skills
        against it instead of proposing tools. ``policy``: a written support policy shown to the
        teacher when it writes each skill.
        """
        self._fixed_catalog = catalog
        self._policy = policy
        skills: list[Skill] = []
        catalog = catalog or ToolCatalog()
        rounds: list[RoundReport] = []
        used: list[TicketId] = []
        self._seen = {}
        self._split = []

        batch: Sequence[Ticket] = sample
        for index in range(self._config.gap_rounds + 1):
            if index > 0:
                seen = set(used)
                batch = self._unrouted(skills, [t for t in gap_pool if t.ticket_id not in seen])
                if not batch:
                    self._progress(f"round {index}: no unrouted pool tickets left; stopping")
                    break
            used += [t.ticket_id for t in batch]
            self._seen.update({t.ticket_id: t for t in batch})
            skills, catalog, report = self._round(index, batch, skills, catalog)
            rounds.append(report)

        return InductionResult(
            library=SkillLibrary(skills=tuple(skills)),
            catalog=catalog,
            rounds=tuple(rounds),
            used_tickets=tuple(used),
            teacher_usage=self._teacher.meter.summary(),
            requests=tuple(self._split),
        )

    def _round(
        self, index: int, tickets: Sequence[Ticket], skills: list[Skill], catalog: ToolCatalog
    ) -> tuple[list[Skill], ToolCatalog, RoundReport]:
        config = self._config
        kind: Literal["initial", "gap_fill"] = "initial" if index == 0 else "gap_fill"
        n_tickets = len(tickets)
        n_requests = 0
        if config.split_requests:
            tickets = split_requests(
                self._teacher,
                tickets,
                max_repairs=config.max_repairs,
                batch_size=config.split_batch_size,
            )
            n_requests = len(tickets)
            self._split += [t for t in tickets if PARENT in t.metadata]
            self._seen.update({t.ticket_id: t for t in tickets})
            self._progress(f"round {index}: {n_tickets} tickets hold {n_requests} requests")
        self._progress(f"round {index} ({kind}): grouping {len(tickets)} tickets")
        inventory = propose_inventory(
            self._teacher, tickets, skills, max_repairs=config.max_repairs
        )

        groups, assignments, leftovers, discovery = self._discover(index, inventory, skills)

        enriched: list[SkillId] = []
        for skill_id, assigned in assignments:
            skills = [
                add_examples(s, assigned, config.max_intent_examples)
                if s.skill_id == skill_id
                else s
                for s in skills
            ]
            if skill_id not in enriched:
                enriched.append(skill_id)

        new_tools: tuple[ToolName, ...] = ()
        created: list[Skill] = []
        failed: list[FailedGroup] = []
        if groups:
            if self._fixed_catalog is None:
                before = catalog.names()
                self._progress(f"round {index}: {len(groups)} groups; updating tool catalog")
                catalog = propose_catalog(
                    self._teacher,
                    groups,
                    catalog if catalog.tools else None,
                    max_repairs=config.max_repairs,
                )
                new_tools = tuple(sorted(catalog.names() - before))
            else:
                self._progress(f"round {index}: {len(groups)} groups; fixed tool catalog")
            created, failed = self._write_all(groups, skills, catalog)
        skills = skills + created

        merges: list[MergeRecord] = []
        if created:
            skills, merges = self._merge(skills, {s.skill_id for s in created}, catalog)
        report = RoundReport(
            index=index,
            kind=kind,
            tickets=n_tickets,
            groups=len(groups),
            created=tuple(s.skill_id for s in created),
            failed=tuple(failed),
            enriched=tuple(enriched),
            unassigned=len(leftovers),
            new_tools=new_tools,
            merges=tuple(merges),
            **discovery,
            requests=n_requests,
        )
        self._progress(
            f"round {index}: {len(created)} skills created, {len(failed)} failed, "
            f"{len(enriched)} enriched, {sum(m.merged for m in merges)} merged"
        )
        return skills, catalog, report

    def _discover(
        self, index: int, inventory: Inventory, skills: Sequence[Skill]
    ) -> tuple[
        list[Group],
        list[tuple[SkillId, tuple[Ticket, ...]]],
        list[Ticket],
        _DiscoveryReport,
    ]:
        """The optional steps between grouping and writing: audit, left-over placement and
        refinement. Returns groups, assignments to existing skills, tickets still unassigned, and
        the report fields."""
        config = self._config
        groups = list(inventory.groups)
        assignments = list(inventory.existing)
        leftovers = list(inventory.unassigned)
        report: _DiscoveryReport = {
            "audited_out": 0,
            "leftovers": 0,
            "leftover_groups": (),
            "refined": (),
            "refined_into": 0,
        }
        if config.audit_groups and groups:
            groups, misfits = self._audit(groups)
            report["audited_out"] = len(misfits)
            leftovers += misfits
        if config.place_leftovers:
            report["leftovers"] = len(leftovers)
        if config.place_leftovers and leftovers:
            self._progress(f"round {index}: placing {len(leftovers)} left-over tickets")
            groups, placed, leftovers, founded = self._place(leftovers, groups, skills)
            report["leftover_groups"] = founded
            assignments += placed
        if config.refine_groups and groups:
            groups, report["refined"], report["refined_into"] = self._refine(groups, skills)
        return groups, assignments, leftovers, report

    def _audit(self, groups: Sequence[Group]) -> tuple[list[Group], list[Ticket]]:
        """Audit every group of two or more tickets; returns the trimmed groups and misfits."""

        def audit(group: Group) -> tuple[Ticket, ...]:
            if len(group.tickets) < 2:
                return ()
            return audit_group(self._teacher, group, max_repairs=self._config.max_repairs)

        with ThreadPoolExecutor(max_workers=self._config.workers) as pool:
            outcomes = list(pool.map(audit, groups))  # order preserved: deterministic output
        trimmed: list[Group] = []
        misfits: list[Ticket] = []
        for group, out in zip(groups, outcomes, strict=True):
            removed = {t.ticket_id for t in out}
            if removed:
                self._progress(f"  audit {group.spec.skill_id}: {len(removed)} misfit(s)")
            kept = tuple(t for t in group.tickets if t.ticket_id not in removed)
            trimmed.append(Group(spec=group.spec, tickets=kept))
            misfits += out
        return trimmed, misfits

    def _refine(
        self, groups: Sequence[Group], skills: Sequence[Skill]
    ) -> tuple[list[Group], tuple[SkillId, ...], int]:
        """Check every group of at least ``refine_min_tickets`` tickets for splitting.

        Returns the new groups (in the original order), the ids of split groups and their count.
        """
        taken = frozenset({s.skill_id for s in skills} | {g.spec.skill_id for g in groups})
        minimum = self._config.refine_min_tickets

        def refine(group: Group) -> tuple[Group, ...]:
            if len(group.tickets) < minimum:
                return (group,)
            return refine_group(self._teacher, group, taken, max_repairs=self._config.max_repairs)

        with ThreadPoolExecutor(max_workers=self._config.workers) as pool:
            outcomes = list(pool.map(refine, groups))  # order preserved: deterministic output
        result: list[Group] = []
        used: set[str] = {s.skill_id for s in skills}
        split: list[SkillId] = []
        parts = 0
        for group, out in zip(groups, outcomes, strict=True):
            if len(out) > 1:
                split.append(SkillId(group.spec.skill_id))
                parts += len(out)
                names = ", ".join(g.spec.skill_id for g in out)
                self._progress(f"  refine {group.spec.skill_id}: split into {names}")
            for sub in out:
                # subgroups of different groups were named independently: keep ids unique
                skill_id, k = sub.spec.skill_id, 2
                while skill_id in used:
                    skill_id, k = f"{sub.spec.skill_id}_{k}", k + 1
                used.add(skill_id)
                spec = sub.spec.model_copy(update={"skill_id": skill_id})
                result.append(Group(spec=spec, tickets=sub.tickets))
        return result, tuple(split), parts

    def _place(
        self, leftovers: Sequence[Ticket], groups: Sequence[Group], skills: Sequence[Skill]
    ) -> tuple[
        list[Group],
        list[tuple[SkillId, tuple[Ticket, ...]]],
        list[Ticket],
        tuple[SkillId, ...],
    ]:
        """Place left-over tickets. Returns the groups (joined tickets appended, new groups
        last), assignments to existing skills, tickets still unassigned, and new group ids."""
        known = [(s.skill_id, s.name, s.scheduling.goal) for s in skills]
        known += [(g.spec.skill_id, g.spec.name, g.spec.description) for g in groups]
        placement = place_leftovers(
            self._teacher, leftovers, known, max_repairs=self._config.max_repairs
        )
        joined: dict[str, tuple[Ticket, ...]] = {}
        to_skills: list[tuple[SkillId, tuple[Ticket, ...]]] = []
        group_ids = {g.spec.skill_id for g in groups}
        for skill_id, tickets in placement.existing:
            if skill_id in group_ids:
                joined[skill_id] = joined.get(skill_id, ()) + tickets
            else:
                to_skills.append((skill_id, tickets))
        updated = [
            Group(spec=g.spec, tickets=g.tickets + joined.get(g.spec.skill_id, ())) for g in groups
        ]
        founded = tuple(SkillId(g.spec.skill_id) for g in placement.groups)
        for skill_id in founded:
            self._progress(f"  + new group from left-overs: {skill_id}")
        return updated + list(placement.groups), to_skills, list(placement.unassigned), founded

    def _write_all(
        self, groups: Sequence[Group], existing: Sequence[Skill], catalog: ToolCatalog
    ) -> tuple[list[Skill], list[FailedGroup]]:
        others = [(s.skill_id, s.scheduling.goal) for s in existing]
        others += [(g.spec.skill_id, g.spec.description) for g in groups]

        def write(group: Group) -> Skill | FailedGroup:
            try:
                skill = write_skill(
                    self._teacher,
                    group,
                    catalog,
                    others,
                    **self._writing(),
                )
            except RepairFailedError as exc:
                self._progress(f"  x {group.spec.skill_id}: still invalid after repairs")
                problems = exc.attempts[-1].problems if exc.attempts else ()
                return FailedGroup(
                    skill_id=group.spec.skill_id, tickets=len(group.tickets), problems=problems
                )
            self._progress(f"  + {skill.skill_id} ({len(skill.steps())} steps)")
            return skill

        with ThreadPoolExecutor(max_workers=self._config.workers) as pool:
            outcomes = list(pool.map(write, groups))  # order preserved: deterministic output
        created = [o for o in outcomes if isinstance(o, Skill)]
        failed = [o for o in outcomes if isinstance(o, FailedGroup)]
        # a skill may name a group that failed as prerequisite: drop such references
        failed_ids = {f.skill_id for f in failed}
        return [_without_prerequisites(s, failed_ids) for s in created], failed

    def _merge(
        self, skills: list[Skill], new_ids: set[SkillId], catalog: ToolCatalog
    ) -> tuple[list[Skill], list[MergeRecord]]:
        records: list[MergeRecord] = []
        removed: set[SkillId] = set()
        for first, second, similarity in find_overlaps(
            skills, self._embedder, self._config.merge_threshold
        ):
            if first.skill_id in removed or second.skill_id in removed:
                continue
            if first.skill_id not in new_ids and second.skill_id not in new_ids:
                continue  # both were already checked in an earlier round
            decision = decide_merge(self._teacher, first, second)
            merged = False
            reason = decision.reason
            if decision.same_procedure:
                current = {s.skill_id: s for s in skills}
                try:
                    combined = self._combine(current[first.skill_id], second, catalog, skills)
                except RepairFailedError:
                    reason += " (merge attempted, but the merged skill stayed invalid)"
                else:
                    skills = [combined if s.skill_id == first.skill_id else s for s in skills]
                    skills = [s for s in skills if s.skill_id != second.skill_id]
                    removed.add(second.skill_id)
                    merged = True
            records.append(
                MergeRecord(
                    first=first.skill_id,
                    second=second.skill_id,
                    similarity=round(similarity, 4),
                    merged=merged,
                    reason=reason,
                )
            )
        return skills, records

    def _combine(
        self, keep: Skill, absorb: Skill, catalog: ToolCatalog, skills: Sequence[Skill]
    ) -> Skill:
        """Rewrite ``keep`` from the evidence tickets of both skills."""
        evidence = dict.fromkeys([*keep.provenance.evidence, *absorb.provenance.evidence])
        tickets = tuple(self._seen[e] for e in evidence if e in self._seen)
        spec = TicketGroup(
            skill_id=keep.skill_id,
            name=keep.name,
            description=f"{keep.scheduling.goal} Also covers: {absorb.scheduling.goal}",
            tickets=tuple(range(1, len(tickets) + 1)),
        )
        others = [
            (s.skill_id, s.scheduling.goal)
            for s in skills
            if s.skill_id not in {keep.skill_id, absorb.skill_id}
        ]
        combined = write_skill(
            self._teacher,
            Group(spec=spec, tickets=tickets),
            catalog,
            others,
            **self._writing(),
        )
        provenance = combined.provenance.model_copy(update={"note": f"merged {absorb.skill_id}"})
        return combined.model_copy(update={"provenance": provenance})

    def _writing(self) -> "WritingOptions":
        """How every skill of a run is written (new skills and merged ones alike)."""
        return WritingOptions(
            max_tickets=self._config.max_tickets_per_skill,
            max_repairs=self._config.max_repairs,
            policy=self._policy,
            real_backend=self._fixed_catalog is not None and self._config.backend_guidance,
            dialogues=self._config.skill_input == "dialogues",
        )

    def _unrouted(self, skills: Sequence[Skill], pool: Sequence[Ticket]) -> list[Ticket]:
        if not pool:
            return []
        if not skills:
            return list(pool[: self._config.gap_sample_size])
        router = SkillRouter(skills, self._embedder)
        results = router.route(pool)
        missed = [
            (result.top.score if result.top else -1.0, position, ticket)
            for position, (ticket, result) in enumerate(zip(pool, results, strict=True))
            if not result.routed(self._config.route_threshold)
        ]
        self._progress(f"gap search: {len(missed)}/{len(pool)} pool tickets unrouted")
        missed.sort(key=lambda item: (item[0], item[1]))  # least similar first: likeliest gaps
        return [ticket for _, _, ticket in missed[: self._config.gap_sample_size]]


def _without_prerequisites(skill: Skill, dropped: set[str]) -> Skill:
    kept = tuple(p for p in skill.scheduling.prerequisites if p not in dropped)
    if kept == skill.scheduling.prerequisites:
        return skill
    scheduling = skill.scheduling.model_copy(update={"prerequisites": kept})
    return skill.model_copy(update={"scheduling": scheduling})

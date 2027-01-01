"""Trace-verified repair: repair induced skills against recorded agent actions.

A trace is a past conversation with the agent's action sequence. The procedure check
(``sslcs.eval.procedure_match``) tells whether a skill can reproduce it, without running anything.

1. Classify each trace by routing its opening message: it *conforms* if the routed skill reproduces
   the actions, is a *routing* deviation if another skill does, else a *procedure* deviation of the
   closest skill (longest reproduced prefix, then routing score).
2. Group procedure deviations by (skill, first unreproduced action, action before it). A group is
   supported with at least ``min_traces`` traces and ``min_share`` of the skill's traces.
3. Repair: the teacher revises the skill from the written policy and supported counterexamples,
   and may refuse deviations that contradict the policy.
4. Accept a revision only if it is valid, reproduces more supporting traces and loses none it
   reproduced before. One retry gets the check's findings; otherwise the old skill stays.

``extra_groups`` and ``path_groups`` find the opposite cases (actions the skill forces, or action
sequences no walk produces exactly); their revisions must reproduce supporting traces exactly.
``blind_repair`` is the unverified baseline: any valid revision is accepted.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Literal

from pydantic import JsonValue

from sslcs.application.induction.models import TraceRepair
from sslcs.application.induction.prompts import (
    EXTRA_STEP_INSTRUCTION,
    PATH_INSTRUCTION,
    SKILL_SYSTEM,
    blind_repair_prompt,
    trace_repair_prompt,
)
from sslcs.application.induction.steps import draft_check, draft_to_skill
from sslcs.application.repair import generate_with_repair
from sslcs.application.routing import RouteResult
from sslcs.application.teacher import Teacher
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.render import to_markdown
from sslcs.domain.skill import Skill
from sslcs.domain.ticket import Ticket
from sslcs.domain.tools import ToolCatalog
from sslcs.eval.procedure_match import SkillGraph
from sslcs.ports.llm import TeacherRequest

START: Final = ""
"""``after`` of a deviation at the very first action."""
HANDOFF: Final = "hand-over"
TRANSCRIPT_CHARS: Final = 2500
"""A counterexample's transcript is cut to this many characters (prompt size)."""


@dataclass(frozen=True, slots=True)
class Trace:
    """A recorded conversation: its opening message (no label), the agent's actions, the text."""

    ticket: Ticket
    actions: tuple[str, ...]
    transcript: str


class Kind(StrEnum):
    CONFORMS = "conforms"
    ROUTING = "routing"
    PROCEDURE = "procedure"


class Verdict(Frozen):
    trace_id: TicketId
    kind: Kind
    routed: str
    target: str
    """Conforms: the routed skill; routing: the skill that reproduces the trace; procedure: the
    skill whose procedure comes closest."""
    reproduced: int
    """Actions the target reproduces in order (all of them unless a procedure deviation)."""
    missing: str | None = None
    after: str | None = None


type DeviationKind = Literal["missing", "extra", "path"]


class DeviationGroup(Frozen):
    skill_id: str
    missing: str
    """The action: the one the skill cannot produce (``missing``) or forces (``extra``)."""
    after: str
    traces: tuple[TicketId, ...]
    kind: DeviationKind = "missing"

    def describe(self) -> str:
        if self.kind == "path":
            return (
                f"agents took the actions `{self.missing}`, in this order and no others, which no "
                f"path of the skill produces exactly ({len(self.traces)} conversations)"
            )
        where = "at the start" if self.after == START else f"after `{self.after}`"
        if self.kind == "extra":
            return (
                f"{where}, the skill always uses `{self.missing}`, which agents did not use there "
                f"({len(self.traces)} conversations)"
            )
        return (
            f"{where}, agents used `{self.missing}`, which the skill cannot produce there "
            f"({len(self.traces)} conversations)"
        )


GUARD_WALKS: Final = 1000
"""Walks enumerated per skill when the check guard compares an old and a revised skill."""


def _paths(node: JsonValue) -> set[str]:
    """Every variable path a condition (dumped to JSON) mentions."""
    found: set[str] = set()
    if isinstance(node, dict):
        if "path" in node:
            found.add(str(node["path"]))
        for value in node.values():
            found |= _paths(value)
    elif isinstance(node, list):
        for value in node:
            found |= _paths(value)
    return found


def opened_skips(old: Skill, new: Skill) -> tuple[str, ...]:
    """Paths the revision opens to a consequential tool (irreversible or confirmed) that skip an
    action every old path ran before it, unless an invariant on the tool needs its output."""
    risky = {
        effect.tool
        for effect in (*old.policy.side_effects, *new.policy.side_effects)
        if effect.irreversible or effect.requires_confirmation
    }
    old_walks = SkillGraph(old, handoff=HANDOFF).walks(limit=GUARD_WALKS)
    new_walks = SkillGraph(new, handoff=HANDOFF).walks(limit=GUARD_WALKS)
    outputs: dict[str, set[str]] = defaultdict(set)
    for skill in (old, new):
        for scene in skill.structure.scenes:
            for step in scene.steps:
                if step.tool:
                    outputs[str(step.tool)].update(str(o) for o in step.outputs)
    found: set[str] = set()
    for tool in sorted(risky):
        before: list[set[str]] = [set(w[: w.index(tool)]) for w in old_walks if tool in w]
        if not before:
            continue
        required: set[str] = before[0].intersection(*before[1:])
        needed: set[str] = set()
        for inv in new.policy.invariants:
            if tool in inv.guards:
                needed |= _paths(inv.must_hold.model_dump(mode="json"))
        for walk in new_walks:
            if tool in walk:
                for action in required - set(walk[: walk.index(tool)]):
                    if not needed & outputs[action]:
                        found.add(f"{tool} without {action}")
    return tuple(sorted(found))


def graphs_of(skills: Sequence[Skill]) -> dict[str, SkillGraph]:
    return {str(s.skill_id): SkillGraph(s, handoff=HANDOFF) for s in skills}


def classify(
    traces: Sequence[Trace], routes: Sequence[RouteResult], graphs: Mapping[str, SkillGraph]
) -> list[Verdict]:
    """One verdict per trace with at least one action (``routes``: the traces' routings)."""
    verdicts: list[Verdict] = []
    for trace, route in zip(traces, routes, strict=True):
        if not trace.actions:
            continue
        scores = {r.unit_id: r.score for r in route.ranked}
        routed = route.top.unit_id if route.top else ""
        reach = {sid: graph.reach(trace.actions) for sid, graph in graphs.items()}
        whole = len(trace.actions)
        tid = trace.ticket.ticket_id
        if reach.get(routed, 0) == whole:
            verdicts.append(
                Verdict(
                    trace_id=tid, kind=Kind.CONFORMS, routed=routed, target=routed, reproduced=whole
                )
            )
            continue
        full = [sid for sid, n in reach.items() if n == whole]
        if full:
            target = max(full, key=lambda sid: scores.get(sid, -1.0))
            verdicts.append(
                Verdict(
                    trace_id=tid, kind=Kind.ROUTING, routed=routed, target=target, reproduced=whole
                )
            )
            continue
        target = max(reach, key=lambda sid: (reach[sid], scores.get(sid, -1.0)))
        done = reach[target]
        verdicts.append(
            Verdict(
                trace_id=tid,
                kind=Kind.PROCEDURE,
                routed=routed,
                target=target,
                reproduced=done,
                missing=trace.actions[done],
                after=trace.actions[done - 1] if done else START,
            )
        )
    return verdicts


def supported_groups(
    verdicts: Sequence[Verdict], *, min_traces: int, min_share: float
) -> dict[str, list[DeviationGroup]]:
    """Skill id -> its supported deviation groups, largest first."""
    assigned: dict[str, int] = defaultdict(int)
    signatures: dict[tuple[str, str, str], list[TicketId]] = defaultdict(list)
    for v in verdicts:
        assigned[v.target] += 1
        if v.kind is Kind.PROCEDURE and v.missing is not None and v.after is not None:
            signatures[v.target, v.missing, v.after].append(v.trace_id)
    groups: dict[str, list[DeviationGroup]] = defaultdict(list)
    for (skill_id, missing, after), ids in signatures.items():
        if len(ids) >= min_traces and len(ids) / assigned[skill_id] >= min_share:
            groups[skill_id].append(
                DeviationGroup(skill_id=skill_id, missing=missing, after=after, traces=tuple(ids))
            )
    return {sid: sorted(g, key=lambda d: (-len(d.traces), d.missing)) for sid, g in groups.items()}


def extra_groups(
    traces: Sequence[Trace],
    routes: Sequence[RouteResult],
    graphs: Mapping[str, SkillGraph],
    *,
    min_traces: int,
    min_share: float,
) -> dict[str, list[DeviationGroup]]:
    """Skill id -> supported groups of forced extra steps.

    Traces the routed skill reproduces only with actions the agent did not take, grouped by
    (skill, forced action, the agent's action before it); support is relative to the traces
    routed to the skill.
    """
    routed: dict[str, int] = defaultdict(int)
    signatures: dict[tuple[str, str, str], list[TicketId]] = defaultdict(list)
    for trace, route in zip(traces, routes, strict=True):
        if not trace.actions or route.top is None or route.top.unit_id not in graphs:
            continue
        skill_id = route.top.unit_id
        routed[skill_id] += 1
        extras = graphs[skill_id].fewest_extras(trace.actions)
        for tool, matched in dict.fromkeys(extras or ()):
            after = trace.actions[matched - 1] if matched else START
            signatures[skill_id, tool, after].append(trace.ticket.ticket_id)
    groups: dict[str, list[DeviationGroup]] = defaultdict(list)
    for (skill_id, tool, after), ids in signatures.items():
        if len(ids) >= min_traces and len(ids) / routed[skill_id] >= min_share:
            groups[skill_id].append(
                DeviationGroup(
                    skill_id=skill_id, missing=tool, after=after, traces=tuple(ids), kind="extra"
                )
            )
    return {sid: sorted(g, key=lambda d: (-len(d.traces), d.missing)) for sid, g in groups.items()}


def path_groups(
    traces: Sequence[Trace],
    routes: Sequence[RouteResult],
    graphs: Mapping[str, SkillGraph],
    *,
    min_traces: int,
    min_share: float,
    max_paths: int,
) -> dict[str, list[DeviationGroup]]:
    """Skill id -> supported action sequences of its traces that no walk produces exactly.

    Most frequent first, at most ``max_paths`` per skill.
    """
    routed: dict[str, int] = defaultdict(int)
    paths: dict[tuple[str, tuple[str, ...]], list[TicketId]] = defaultdict(list)
    for trace, route in zip(traces, routes, strict=True):
        if not trace.actions or route.top is None or route.top.unit_id not in graphs:
            continue
        skill_id = route.top.unit_id
        routed[skill_id] += 1
        if len(trace.actions) not in graphs[skill_id].ends(trace.actions):
            paths[skill_id, trace.actions].append(trace.ticket.ticket_id)
    groups: dict[str, list[DeviationGroup]] = defaultdict(list)
    for (skill_id, actions), ids in sorted(paths.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if (
            len(ids) >= min_traces
            and len(ids) / routed[skill_id] >= min_share
            and len(groups[skill_id]) < max_paths
        ):
            groups[skill_id].append(
                DeviationGroup(
                    skill_id=skill_id,
                    missing=" -> ".join(actions),
                    after=START,
                    traces=tuple(ids),
                    kind="path",
                )
            )
    return {skill_id: found for skill_id, found in groups.items() if found}


def exactly(skill: Skill, traces: Sequence[Trace]) -> frozenset[TicketId]:
    """The traces some walk of ``skill`` produces exactly, with no other action."""
    graph = SkillGraph(skill, handoff=HANDOFF)
    return frozenset(t.ticket.ticket_id for t in traces if len(t.actions) in graph.ends(t.actions))


def reproduced(skill: Skill, traces: Sequence[Trace]) -> frozenset[TicketId]:
    graph = SkillGraph(skill, handoff=HANDOFF)
    return frozenset(t.ticket.ticket_id for t in traces if graph.reach(t.actions) == len(t.actions))


class RepairOutcome(Frozen):
    skill_id: str
    accepted: bool
    attempts: int
    shown: tuple[TicketId, ...]
    """The conversations shown to the teacher."""
    gained: tuple[TicketId, ...] = ()
    """Supporting traces the accepted revision reproduces and the old skill did not."""
    lost: tuple[TicketId, ...] = ()
    """Traces the last revision no longer reproduced (why it was rejected; if accepted without the
    check, what that cost)."""
    refused: tuple[str, ...] = ()
    """Deviations the teacher refused as contradicting the policy (with its reason)."""
    note: str = ""


def _conversation(trace: Trace) -> tuple[str, Sequence[str], str]:
    return trace.ticket.text, trace.actions, trace.transcript[:TRANSCRIPT_CHARS]


def _revised(old: Skill, answer: TraceRepair, evidence: Sequence[TicketId]) -> Skill:
    new = draft_to_skill(answer.skill, old.skill_id, old.provenance.evidence)
    added = [t for t in evidence if t not in old.provenance.evidence]
    provenance = old.provenance.model_copy(update={"evidence": (*old.provenance.evidence, *added)})
    return new.model_copy(update={"version": old.version + 1, "provenance": provenance})


def _ask(
    teacher: Teacher,
    task: str,
    prompt: str,
    *,
    skill: Skill,
    catalog: ToolCatalog,
    known: frozenset[str],
    n_deviations: int,
) -> TraceRepair:
    check_draft = draft_check(skill.skill_id, skill.provenance.evidence, catalog, known)

    def check(answer: TraceRepair) -> list[str]:
        problems = check_draft(answer.skill)
        problems += [
            f"refused deviation {r.deviation} does not exist (there are {n_deviations})"
            for r in answer.refused
            if r.deviation > n_deviations
        ]
        return problems

    request = TeacherRequest(task=task, system=SKILL_SYSTEM, prompt=prompt)
    return generate_with_repair(teacher, request, TraceRepair, check=check).value


def repair_skill(
    teacher: Teacher,
    skill: Skill,
    groups: Sequence[DeviationGroup],
    traces: Mapping[TicketId, Trace],
    assigned: Sequence[Trace],
    *,
    catalog: ToolCatalog,
    policy: str | None,
    known_skills: frozenset[str],
    per_group: int = 3,
    max_shown: int = 8,
    check: bool = True,
    gate: bool = True,
) -> tuple[Skill, RepairOutcome]:
    """Revise ``skill`` against its supported deviation groups.

    Returns the accepted revision (or the old skill) and the outcome. ``assigned``: every trace
    whose target is the skill (the regression set). Two ablations: without ``check`` the first
    valid revision is accepted whatever it reproduces; without ``gate`` the teacher is told to
    encode every deviation.
    """
    picked: list[tuple[DeviationGroup, list[Trace]]] = []
    budget = max_shown
    for group in groups:
        take = [traces[t] for t in group.traces[: min(per_group, budget)]]
        if take:
            picked.append((group, take))
            budget -= len(take)
    groups = [group for group, _ in picked]  # the deviations shown this time
    shown = [examples for _, examples in picked]
    supporting = [traces[t] for g in groups for t in g.traces]
    kind = groups[0].kind if groups else "missing"
    extra = kind in ("extra", "path")  # accepted by exact reproduction
    gains = exactly if extra else reproduced  # what the revision must improve on the support

    def kept(candidate: Skill) -> frozenset[tuple[str, TicketId]]:  # not to lose on ``assigned``
        found = {("reproduced", t) for t in reproduced(candidate, assigned)}
        if extra:
            found |= {("exact", t) for t in exactly(candidate, assigned)}
        return frozenset(found)

    before_support = gains(skill, supporting)
    before_all = kept(skill)
    deviations = [
        (g.describe(), [_conversation(t) for t in examples])
        for g, examples in zip(groups, shown, strict=True)
    ]
    shown_ids = tuple(t.ticket.ticket_id for examples in shown for t in examples)
    feedback: list[str] = []
    lost: tuple[TicketId, ...] = ()
    refused: tuple[str, ...] = ()
    for attempt in (1, 2):
        base = {"extra": "extra_repair", "path": "path_repair"}.get(kind, "trace_repair")
        task = base if attempt == 1 else f"{base}:retry"
        prompt = trace_repair_prompt(
            to_markdown(skill),
            deviations,
            catalog,
            policy,
            feedback,
            instruction={"extra": EXTRA_STEP_INSTRUCTION, "path": PATH_INSTRUCTION}.get(kind),
            gate=gate,
        )
        answer = _ask(
            teacher,
            task,
            prompt,
            skill=skill,
            catalog=catalog,
            known=known_skills,
            n_deviations=len(deviations),
        )
        refused = tuple(f"{groups[r.deviation - 1].describe()}: {r.reason}" for r in answer.refused)
        new = _revised(skill, answer, [t.ticket.ticket_id for t in supporting])
        gained = gains(new, supporting) - before_support
        lost = tuple(sorted({ticket for _, ticket in before_all - kept(new)}))
        if not check or (gained and not lost):
            accepted = _revised(skill, answer, sorted(gained))
            return accepted, RepairOutcome(
                skill_id=skill.skill_id,
                accepted=True,
                attempts=attempt,
                shown=shown_ids,
                gained=tuple(sorted(gained)),
                lost=lost,
                refused=refused,
            )
        still = [t.ticket.ticket_id for t in supporting if t.ticket.ticket_id not in gained]
        feedback = []
        if not gained:
            feedback.append(
                f"- It still cannot follow those paths exactly in any of the {len(still)} "
                "conversations of the paths you did not refuse."
                if kind == "path"
                else f"- It still forces those actions in all {len(still)} conversations of the "
                "deviations you did not refuse."
                if extra
                else f"- It still cannot produce the agents' actions in any of the {len(still)} "
                "conversations of the deviations you did not refuse."
            )
        if lost:
            feedback.append(
                f"- It no longer produces the actions of {len(lost)} other conversations that "
                "the skill handled before: keep the paths it had."
            )
    return skill, RepairOutcome(
        skill_id=skill.skill_id,
        accepted=False,
        attempts=2,
        shown=shown_ids,
        lost=lost,
        refused=refused,
        note="no revision reproduced more supporting traces without losing others",
    )


def blind_repair(
    teacher: Teacher,
    skill: Skill,
    conversations: Sequence[Trace],
    *,
    catalog: ToolCatalog,
    policy: str | None,
    known_skills: frozenset[str],
) -> tuple[Skill, RepairOutcome]:
    """The unverified baseline: revise from ``conversations`` and accept any valid revision."""
    prompt = blind_repair_prompt(
        to_markdown(skill), [_conversation(t) for t in conversations], catalog, policy
    )
    answer = _ask(
        teacher,
        "blind_repair",
        prompt,
        skill=skill,
        catalog=catalog,
        known=known_skills,
        n_deviations=len(conversations),
    )
    new = _revised(skill, answer, ())
    return new, RepairOutcome(
        skill_id=skill.skill_id,
        accepted=True,
        attempts=1,
        shown=tuple(t.ticket.ticket_id for t in conversations),
        refused=tuple(f"conversation {r.deviation}: {r.reason}" for r in answer.refused),
    )

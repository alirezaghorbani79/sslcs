"""The individual induction steps, each a teacher call with a validity check and repair loop."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Final

import numpy as np
from pydantic import ValidationError

from sslcs.application.induction.models import (
    GroupAudit,
    GroupRefinement,
    ImaginedRequests,
    MergeDecision,
    RequestSplit,
    SkillDraft,
    SkillInventory,
    TicketGroup,
)
from sslcs.application.induction.prompts import (
    AUDIT_SYSTEM,
    CATALOG_SYSTEM,
    IMAGINE_SYSTEM,
    INVENTORY_SYSTEM,
    LEFTOVER_SYSTEM,
    MERGE_SYSTEM,
    PLACE_SYSTEM,
    REFINE_SYSTEM,
    SKILL_SYSTEM,
    SPLIT_SYSTEM,
    audit_prompt,
    catalog_prompt,
    imagine_prompt,
    inventory_prompt,
    leftover_prompt,
    merge_prompt,
    refine_prompt,
    skill_prompt,
    split_prompt,
)
from sslcs.application.repair import RepairFailedError, generate_with_repair
from sslcs.application.routing import routing_texts
from sslcs.application.teacher import Teacher, validation_messages
from sslcs.domain.ids import SkillId, TicketId
from sslcs.domain.layers import RuleSource
from sslcs.domain.skill import Origin, Provenance, Skill, SkillValidationError
from sslcs.domain.ticket import Ticket
from sslcs.domain.tools import ToolCatalog, check_tool_usage
from sslcs.ports.embedder import Embedder
from sslcs.ports.llm import TeacherRequest


@dataclass(frozen=True, slots=True)
class Group:
    """A proposed skill together with the tickets it was derived from."""

    spec: TicketGroup
    tickets: tuple[Ticket, ...]


@dataclass(frozen=True, slots=True)
class Inventory:
    groups: tuple[Group, ...]
    existing: tuple[tuple[SkillId, tuple[Ticket, ...]], ...]
    unassigned: tuple[Ticket, ...]


def check_inventory(
    inventory: SkillInventory, n_tickets: int, existing_ids: frozenset[str]
) -> list[str]:
    problems: list[str] = []
    numbers = [n for g in inventory.groups for n in g.tickets]
    numbers += [n for a in inventory.existing for n in a.tickets]
    numbers += list(inventory.unassigned)
    problems += [
        f"ticket number {n} does not exist (there are {n_tickets} tickets)"
        for n in sorted({n for n in numbers if n > n_tickets})
    ]
    counts = Counter(numbers)
    problems += [
        f"ticket {n} appears {c} times; each ticket may appear at most once"
        for n, c in sorted(counts.items())
        if c > 1
    ]
    ids = Counter(g.skill_id for g in inventory.groups)
    problems += [f"skill_id {sid!r} is used by {c} groups" for sid, c in ids.items() if c > 1]
    problems += [
        f"skill_id {g.skill_id!r} already exists; use 'existing' or choose a new id"
        for g in inventory.groups
        if g.skill_id in existing_ids
    ]
    problems += [
        f"'existing' names unknown skill {a.skill_id!r}; known: {sorted(existing_ids) or 'none'}"
        for a in inventory.existing
        if a.skill_id not in existing_ids
    ]
    return problems


def propose_inventory(
    teacher: Teacher,
    tickets: Sequence[Ticket],
    existing: Sequence[Skill] = (),
    *,
    max_repairs: int = 3,
) -> Inventory:
    existing_ids = frozenset(s.skill_id for s in existing)
    request = TeacherRequest(
        task="inventory",
        system=INVENTORY_SYSTEM,
        prompt=inventory_prompt(
            [t.text for t in tickets],
            [(s.skill_id, s.name, s.scheduling.goal) for s in existing],
        ),
    )
    answer = generate_with_repair(
        teacher,
        request,
        SkillInventory,
        check=lambda inv: check_inventory(inv, len(tickets), existing_ids),
        max_repairs=max_repairs,
    ).value

    return _as_inventory(answer, tickets)


def _as_inventory(answer: SkillInventory, tickets: Sequence[Ticket]) -> Inventory:
    """Ticket numbers -> tickets; every ticket the answer does not mention is unassigned."""

    def pick(numbers: Sequence[int]) -> tuple[Ticket, ...]:
        return tuple(tickets[n - 1] for n in numbers)

    mentioned = {n for g in answer.groups for n in g.tickets}
    mentioned |= {n for a in answer.existing for n in a.tickets}
    unassigned = [n for n in range(1, len(tickets) + 1) if n not in mentioned]
    return Inventory(
        groups=tuple(Group(spec=g, tickets=pick(g.tickets)) for g in answer.groups),
        existing=tuple((SkillId(a.skill_id), pick(a.tickets)) for a in answer.existing),
        unassigned=pick(unassigned),
    )


PARENT: Final = "parent_ticket"
DIALOGUE: Final = "dialogue"
"""Ticket metadata: the whole past conversation, shown only when skills are written from
conversations (``InductionConfig.skill_input``)."""
"""Metadata key of a split request: the id of the ticket it came from."""


def check_split(answer: RequestSplit, n_tickets: int) -> list[str]:
    numbers = [r.ticket for r in answer.requests]
    problems = [
        f"ticket number {n} does not exist (there are {n_tickets} tickets)"
        for n in sorted({n for n in numbers if n > n_tickets})
    ]
    missing = sorted(set(range(1, n_tickets + 1)) - set(numbers))
    if missing:
        problems.append(f"tickets without any request: {missing}; list each at least once")
    return problems


def split_requests(
    teacher: Teacher, tickets: Sequence[Ticket], *, max_repairs: int = 3, batch_size: int = 40
) -> list[Ticket]:
    """The separate requests of ``tickets``, in ticket order.

    A ticket with a single request is kept as is (original id and wording); each request of a
    compound ticket becomes a ticket ``<id>#r<k>`` whose metadata names its parent.
    """
    requests: list[Ticket] = []
    for start in range(0, len(tickets), batch_size):
        batch = tickets[start : start + batch_size]
        request = TeacherRequest(
            task="split_requests", system=SPLIT_SYSTEM, prompt=split_prompt([t.text for t in batch])
        )
        answer = generate_with_repair(
            teacher,
            request,
            RequestSplit,
            check=partial(check_split, n_tickets=len(batch)),
            max_repairs=max_repairs,
        ).value
        for number, ticket in enumerate(batch, start=1):
            texts = [r.text.strip() for r in answer.requests if r.ticket == number]
            if len(texts) == 1:
                requests.append(ticket)
                continue
            requests += [
                ticket.model_copy(
                    update={
                        "ticket_id": TicketId(f"{ticket.ticket_id}#r{k}"),
                        "text": text,
                        "metadata": {**ticket.metadata, PARENT: ticket.ticket_id},
                    }
                )
                for k, text in enumerate(texts, start=1)
            ]
    return requests


IMAGINED_PREFIX: Final = "imagined-"


def check_imagined(answer: ImaginedRequests, n: int) -> list[str]:
    problems: list[str] = []
    if len(answer.messages) != n:
        problems.append(f"write exactly {n} messages; you wrote {len(answer.messages)}")
    counts = Counter(m.strip().lower() for m in answer.messages)
    problems += [
        f"the message {text!r} appears {count} times; every message must be different"
        for text, count in counts.items()
        if count > 1
    ]
    return problems


def first_distinct(answer: ImaginedRequests, n: int) -> ImaginedRequests:
    """The first ``n`` messages of ``answer`` that differ from every earlier one (as
    ``check_imagined`` compares them: case and surrounding spaces ignored)."""
    kept: dict[str, str] = {}
    for message in answer.messages:
        kept.setdefault(message.strip().lower(), message)
    return ImaginedRequests(messages=tuple(kept.values())[:n])


def imagine_requests(
    teacher: Teacher,
    policy: str,
    catalog: ToolCatalog,
    n: int,
    *,
    seed: int = 0,
    max_repairs: int = 3,
) -> list[Ticket]:
    """``n`` customer requests the teacher writes from the policy and tools alone (no tickets).

    Each ``seed`` draws its own set. If the last answer is invalid only because it has too many or
    repeated messages, its first ``n`` distinct messages are kept (long lists get miscounted).
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    request = TeacherRequest(
        task="imagine_requests",
        system=IMAGINE_SYSTEM,
        prompt=imagine_prompt(policy, catalog, n, seed),
    )
    try:
        answer = generate_with_repair(
            teacher,
            request,
            ImaginedRequests,
            check=partial(check_imagined, n=n),
            max_repairs=max_repairs,
        ).value
    except RepairFailedError as exc:
        try:
            last = first_distinct(ImaginedRequests.model_validate(exc.attempts[-1].output), n)
        except ValidationError:
            raise exc from None
        if check_imagined(last, n):
            raise
        answer = last
    return [
        Ticket(ticket_id=TicketId(f"{IMAGINED_PREFIX}{k:03d}"), text=text.strip())
        for k, text in enumerate(answer.messages, start=1)
    ]


def check_audit(audit: GroupAudit, n_tickets: int) -> list[str]:
    problems = [
        f"ticket number {n} does not exist (the group has {n_tickets} tickets)"
        for n in sorted({n for n in audit.misfits if n > n_tickets})
    ]
    if len(set(audit.misfits)) >= n_tickets:
        problems.append("at least one ticket must stay: the skill was defined from them")
    return problems


def audit_group(teacher: Teacher, group: Group, *, max_repairs: int = 1) -> tuple[Ticket, ...]:
    """The group's tickets whose customer wants a different outcome than its skill (misfits)."""
    spec = group.spec
    request = TeacherRequest(
        task="audit_group",
        system=AUDIT_SYSTEM,
        prompt=audit_prompt(
            spec.skill_id, spec.name, spec.description, [t.text for t in group.tickets]
        ),
    )
    audit = generate_with_repair(
        teacher,
        request,
        GroupAudit,
        check=lambda a: check_audit(a, len(group.tickets)),
        max_repairs=max_repairs,
    ).value
    return tuple(group.tickets[n - 1] for n in sorted(set(audit.misfits)))


def check_refinement(
    refinement: GroupRefinement, n_tickets: int, own_id: str, taken: frozenset[str]
) -> list[str]:
    """The subgroups must partition the group's tickets and use free, distinct skill_ids."""
    problems: list[str] = []
    numbers = [n for g in refinement.subgroups for n in g.tickets]
    problems += [
        f"ticket number {n} does not exist (the group has {n_tickets} tickets)"
        for n in sorted({n for n in numbers if n > n_tickets})
    ]
    counts = Counter(numbers)
    problems += [
        f"ticket {n} appears {c} times; each ticket must be in exactly one subgroup"
        for n, c in sorted(counts.items())
        if c > 1
    ]
    missing = [n for n in range(1, n_tickets + 1) if n not in counts]
    if missing:
        problems.append(f"tickets {missing} are in no subgroup; every ticket must be placed")
    ids = Counter(g.skill_id for g in refinement.subgroups)
    problems += [f"skill_id {sid!r} is used by {c} subgroups" for sid, c in ids.items() if c > 1]
    problems += [
        f"skill_id {g.skill_id!r} is already taken; choose another"
        for g in refinement.subgroups
        if g.skill_id in taken and g.skill_id != own_id
    ]
    return problems


def refine_group(
    teacher: Teacher, group: Group, taken: frozenset[str], *, max_repairs: int = 3
) -> tuple[Group, ...]:
    """Split a group whose tickets need different resolutions; ``(group,)`` if it needs one
    procedure. ``taken``: skill_ids of every other group and skill."""
    spec = group.spec
    request = TeacherRequest(
        task="refine_group",
        system=REFINE_SYSTEM,
        prompt=refine_prompt(
            spec.skill_id,
            spec.name,
            spec.description,
            [t.text for t in group.tickets],
            sorted(taken - {spec.skill_id}),
        ),
    )
    refinement = generate_with_repair(
        teacher,
        request,
        GroupRefinement,
        check=lambda r: check_refinement(r, len(group.tickets), spec.skill_id, taken),
        max_repairs=max_repairs,
    ).value
    if len(refinement.subgroups) == 1:
        return (group,)
    return tuple(
        Group(spec=sub, tickets=tuple(group.tickets[n - 1] for n in sub.tickets))
        for sub in refinement.subgroups
    )


def place_leftovers(
    teacher: Teacher,
    tickets: Sequence[Ticket],
    known: Sequence[tuple[str, str, str]],
    *,
    max_repairs: int = 3,
) -> Inventory:
    """Place left-over tickets: into a known group or skill (``existing``), a new group, or
    ``unassigned`` (unintelligible only). ``known``: (skill_id, name, description)."""
    return _place(
        teacher,
        tickets,
        known,
        task="place_leftovers",
        system=LEFTOVER_SYSTEM,
        max_repairs=max_repairs,
    )


def place_messages(
    teacher: Teacher,
    tickets: Sequence[Ticket],
    known: Sequence[tuple[str, str, str]],
    *,
    max_repairs: int = 3,
) -> Inventory:
    """Place customer messages into skills written from the guidelines (``existing``: the skill
    whose procedure resolves the message), a new group for a request no skill resolves, or
    ``unassigned`` (not a support request). ``known``: (skill_id, name, description)."""
    return _place(
        teacher,
        tickets,
        known,
        task="place_messages",
        system=PLACE_SYSTEM,
        max_repairs=max_repairs,
    )


def _place(
    teacher: Teacher,
    tickets: Sequence[Ticket],
    known: Sequence[tuple[str, str, str]],
    *,
    task: str,
    system: str,
    max_repairs: int,
) -> Inventory:
    known_ids = frozenset(sid for sid, _, _ in known)
    request = TeacherRequest(
        task=task, system=system, prompt=leftover_prompt([t.text for t in tickets], known)
    )
    answer = generate_with_repair(
        teacher,
        request,
        SkillInventory,
        check=lambda inv: check_inventory(inv, len(tickets), known_ids),
        max_repairs=max_repairs,
    ).value
    return _as_inventory(answer, tickets)


def check_catalog_additions(additions: ToolCatalog, existing: ToolCatalog) -> list[str]:
    return [
        f"tool {tool.name!r} already exists; do not redefine it"
        for tool in additions.tools
        if tool.name in existing.names()
    ]


def propose_catalog(
    teacher: Teacher,
    groups: Sequence[Group],
    existing: ToolCatalog | None = None,
    *,
    examples_per_group: int = 3,
    max_repairs: int = 3,
) -> ToolCatalog:
    """The initial catalog, or ``existing`` extended with the tools ``groups`` additionally need."""
    base = existing or ToolCatalog()
    request = TeacherRequest(
        task="tool_catalog" if not base.tools else "tool_catalog_extension",
        system=CATALOG_SYSTEM,
        prompt=catalog_prompt(
            [(g.spec, [t.text for t in g.tickets[:examples_per_group]]) for g in groups],
            base if base.tools else None,
        ),
    )
    additions = generate_with_repair(
        teacher,
        request,
        ToolCatalog,
        check=lambda catalog: check_catalog_additions(catalog, base),
        max_repairs=max_repairs,
    ).value
    return base.extend(additions)


def draft_to_skill(
    draft: SkillDraft,
    skill_id: str,
    evidence: Sequence[TicketId],
    *,
    rule_source: RuleSource = RuleSource.TEACHER,
) -> Skill:
    """Give a draft its identity. Raises ``ValidationError`` if the skill is not well-formed.

    ``rule_source`` is stamped on every policy rule: without a written policy document in the
    prompt, every rule is the teacher's inference and must not claim to come from one.
    """
    data = draft.model_dump(mode="json")
    data["scheduling"]["intent"] = skill_id  # the intent label is the skill id, not a free choice
    for kind in ("invariants", "escalation_rules"):
        for rule in data["policy"][kind]:
            rule["source"] = rule_source.value
    return Skill.model_validate(
        {
            **data,
            "skill_id": skill_id,
            "version": 1,
            "provenance": Provenance(origin=Origin.INDUCED, evidence=tuple(evidence)).model_dump(
                mode="json"
            ),
        }
    )


def skill_problems(exc: ValidationError) -> list[str]:
    """Readable problems from a failed ``Skill`` construction (one line per graph issue)."""
    problems: list[str] = []
    for error in exc.errors():
        cause = error.get("ctx", {}).get("error")
        if isinstance(cause, SkillValidationError):
            problems += [str(issue) for issue in cause.issues]
    return problems or validation_messages(exc)


def draft_check(
    skill_id: str,
    evidence: Sequence[TicketId],
    catalog: ToolCatalog,
    known_skills: frozenset[str],
) -> Callable[[SkillDraft], list[str]]:
    def check(draft: SkillDraft) -> list[str]:
        try:
            skill = draft_to_skill(draft, skill_id, evidence)
        except ValidationError as exc:
            return skill_problems(exc)
        problems = check_tool_usage(skill, catalog)
        problems += [
            f"prerequisite {p!r} is not an existing skill; known: {sorted(known_skills) or 'none'}"
            for p in skill.scheduling.prerequisites
            if p not in known_skills
        ]
        return problems

    return check


def write_skill(
    teacher: Teacher,
    group: Group,
    catalog: ToolCatalog,
    other_skills: Sequence[tuple[str, str]] = (),
    *,
    max_tickets: int = 25,
    max_repairs: int = 3,
    policy: str | None = None,
    real_backend: bool = False,
    dialogues: bool = False,
) -> Skill:
    """Write, validate and repair one skill. Raises ``RepairFailedError`` if it stays invalid.

    ``dialogues``: write it from the whole past conversations of the group's tickets (their
    ``DIALOGUE`` metadata) instead of the tickets' texts; a ticket without one shows its text."""
    evidence = tuple(t.ticket_id for t in group.tickets)
    others = [(sid, d) for sid, d in other_skills if sid != group.spec.skill_id]
    shown = group.tickets[:max_tickets]
    texts = [t.metadata.get(DIALOGUE, t.text) if dialogues else t.text for t in shown]
    request = TeacherRequest(
        task="write_skill",
        system=SKILL_SYSTEM,
        prompt=skill_prompt(
            group.spec,
            texts,
            catalog,
            others,
            policy,
            real_backend=real_backend,
            dialogues=dialogues,
        ),
    )
    check = draft_check(group.spec.skill_id, evidence, catalog, frozenset(s for s, _ in others))
    draft = generate_with_repair(
        teacher, request, SkillDraft, check=check, max_repairs=max_repairs
    ).value
    return draft_to_skill(draft, group.spec.skill_id, evidence)


def attach_evidence(skill: Skill, tickets: Sequence[Ticket]) -> Skill:
    """The skill with ``tickets`` added to its evidence, its procedure unchanged."""
    evidence = list(skill.provenance.evidence)
    evidence += [t.ticket_id for t in tickets if t.ticket_id not in evidence]
    provenance = skill.provenance.model_copy(update={"evidence": tuple(evidence)})
    return skill.model_copy(update={"provenance": provenance})


def add_examples(skill: Skill, tickets: Sequence[Ticket], max_examples: int) -> Skill:
    """Attach tickets the router missed: as evidence, and as intent examples while there is room."""
    examples = list(skill.scheduling.intent_examples)
    for ticket in tickets:
        if len(examples) >= max_examples:
            break
        if ticket.text not in examples:
            examples.append(ticket.text)
    evidence = list(skill.provenance.evidence)
    evidence += [t.ticket_id for t in tickets if t.ticket_id not in evidence]
    scheduling = skill.scheduling.model_copy(update={"intent_examples": tuple(examples)})
    provenance = skill.provenance.model_copy(update={"evidence": tuple(evidence)})
    return skill.model_copy(update={"scheduling": scheduling, "provenance": provenance})


def find_overlaps(
    skills: Sequence[Skill], embedder: Embedder, threshold: float
) -> list[tuple[Skill, Skill, float]]:
    """Pairs of skills whose routing texts are nearly identical on average, most similar first."""
    if len(skills) < 2:
        return []
    centroids = np.stack(
        [embedder.embed_documents(routing_texts(skill)).mean(axis=0) for skill in skills]
    )
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids = centroids / np.where(norms == 0, 1, norms)
    similarity = centroids @ centroids.T
    pairs = [
        (skills[i], skills[j], float(similarity[i, j]))
        for i in range(len(skills))
        for j in range(i + 1, len(skills))
        if similarity[i, j] >= threshold
    ]
    return sorted(pairs, key=lambda pair: -pair[2])


def decide_merge(teacher: Teacher, first: Skill, second: Skill) -> MergeDecision:
    request = TeacherRequest(
        task="merge_decision", system=MERGE_SYSTEM, prompt=merge_prompt(first, second)
    )
    return generate_with_repair(teacher, request, MergeDecision, max_repairs=1).value

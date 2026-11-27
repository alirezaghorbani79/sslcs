"""Turn a batch of operator labels into typed skill patches with the teacher.

* wrong skill, right skill exists: ``EditSkill`` changing only routing texts (``RoutingFix``);
  the misrouted tickets become evidence of the right skill.
* wrong skill, no skill exists: ``AddSkill``, grouped and written as in induction (or joined to an
  existing skill the teacher finds fitting).
* wrong step, tool error, bad response: ``EditSkill`` with a rewritten, revalidated skill.

The regression gate decides which proposals are published.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from sslcs.application.induction.models import SkillDraft
from sslcs.application.induction.prompts import SKILL_SYSTEM
from sslcs.application.induction.steps import (
    draft_check,
    draft_to_skill,
    propose_catalog,
    propose_inventory,
    write_skill,
)
from sslcs.application.refinement.models import RoutingFix
from sslcs.application.refinement.prompts import (
    ROUTING_FIX_SYSTEM,
    rewrite_prompt,
    routing_fix_prompt,
)
from sslcs.application.repair import RepairFailedError, generate_with_repair
from sslcs.application.routing import profile_text
from sslcs.application.teacher import Teacher
from sslcs.domain.feedback import BadResponse, FeedbackLabel, ToolError, WrongSkill, WrongStep
from sslcs.domain.ids import SkillId, TicketId
from sslcs.domain.library import SkillLibrary
from sslcs.domain.patch import AddSkill, EditSkill
from sslcs.domain.render import to_markdown
from sslcs.domain.skill import Origin, Provenance, Skill
from sslcs.domain.ticket import Ticket
from sslcs.domain.tools import ToolCatalog
from sslcs.ports.llm import TeacherRequest


class RefinementWork:
    """A batch of labels sorted by what has to change."""

    def __init__(self) -> None:
        self.incoming: dict[SkillId, list[tuple[Ticket, str]]] = {}
        """skill -> (ticket that belongs to it, skill it was sent to instead or "no skill")."""
        self.outgoing: dict[SkillId, list[tuple[Ticket, str]]] = {}
        """skill -> (ticket wrongly sent to it, skill it belongs to)."""
        self.missing: list[Ticket] = []
        """Tickets no skill handles yet."""
        self.execution: dict[SkillId, list[FeedbackLabel]] = {}
        """skill -> labels about its steps, tools or replies."""

    @property
    def skills_to_route(self) -> list[SkillId]:
        return sorted(set(self.incoming) | set(self.outgoing))


def sort_labels(
    labels: Sequence[FeedbackLabel], tickets: Mapping[TicketId, Ticket]
) -> RefinementWork:
    work = RefinementWork()
    for label in labels:
        ticket = tickets[label.ticket_id]
        if isinstance(label, WrongSkill):
            sent = label.skill_id or "no skill"
            if label.expected_skill is None:
                work.missing.append(ticket)
            else:
                work.incoming.setdefault(label.expected_skill, []).append((ticket, sent))
            if label.skill_id is not None:
                owner = label.expected_skill or "a skill that does not exist yet"
                work.outgoing.setdefault(label.skill_id, []).append((ticket, owner))
        elif label.skill_id is not None:
            work.execution.setdefault(label.skill_id, []).append(label)
    return work


def _refined(skill: Skill, *, note: str, new_evidence: Sequence[TicketId]) -> Provenance:
    evidence = list(skill.provenance.evidence)
    evidence += [t for t in new_evidence if t not in evidence]
    return Provenance(origin=Origin.REFINED, note=note, evidence=tuple(evidence))


def check_routing_fix(fix: RoutingFix, own_texts: Sequence[str]) -> list[str]:
    """A negative keyword must not block a message that belongs to the skill."""
    lowered = [t.lower() for t in own_texts]
    return [
        f"negative keyword {keyword!r} occurs in a message that belongs to this skill: "
        f"{next(t for t in own_texts if keyword.lower() in t.lower())!r}"
        for keyword in fix.add_negative_keywords
        if any(keyword.lower() in text for text in lowered)
    ]


def apply_routing_fix(skill: Skill, fix: RoutingFix, belongs: Sequence[Ticket]) -> Skill:
    """The skill with the fix applied, one version later; ``belongs`` become its evidence."""
    scheduling = skill.scheduling
    examples = list(scheduling.intent_examples)
    examples += [e for e in fix.add_intent_examples if e not in examples]
    negatives = list(scheduling.negative_keywords)
    negatives += [k for k in fix.add_negative_keywords if k not in negatives]
    return skill.model_copy(
        update={
            "version": skill.version + 1,
            "scheduling": scheduling.model_copy(
                update={"intent_examples": tuple(examples), "negative_keywords": tuple(negatives)}
            ),
            "provenance": _refined(
                skill,
                note=f"routing fix: {fix.rationale}",
                new_evidence=[t.ticket_id for t in belongs],
            ),
        }
    )


def propose_routing_fix(
    teacher: Teacher,
    skill: Skill,
    incoming: Sequence[tuple[Ticket, str]],
    outgoing: Sequence[tuple[Ticket, str]],
    evidence_texts: Sequence[str] = (),
    *,
    max_repairs: int = 3,
) -> EditSkill | None:
    """``None`` if the teacher proposes no change at all."""
    own = [*skill.scheduling.intent_examples, *(t.text for t, _ in incoming), *evidence_texts]
    request = TeacherRequest(
        task="routing_fix",
        system=ROUTING_FIX_SYSTEM,
        prompt=routing_fix_prompt(
            profile_text(skill),
            skill.scheduling.intent_examples,
            [(t.text, sent) for t, sent in incoming],
            [(t.text, owner) for t, owner in outgoing],
        ),
    )
    fix = generate_with_repair(
        teacher,
        request,
        RoutingFix,
        check=lambda f: check_routing_fix(f, own),
        max_repairs=max_repairs,
    ).value
    if not fix.add_intent_examples and not fix.add_negative_keywords and not incoming:
        return None
    belongs = [t for t, _ in incoming]
    return EditSkill(
        skill_id=skill.skill_id,
        base_version=skill.version,
        new_skill=apply_routing_fix(skill, fix, belongs),
        rationale=fix.rationale,
        evidence=tuple(t.ticket_id for t, _ in (*incoming, *outgoing)),
    )


@dataclass(frozen=True)
class NewSkillProposals:
    added: tuple[AddSkill, ...]
    joined: tuple[tuple[SkillId, tuple[Ticket, ...]], ...]
    """Tickets the teacher assigned to an existing skill instead."""
    failed: tuple[str, ...]
    """Groups whose skill could not be written validly."""
    catalog: ToolCatalog
    """The catalog the new skills were written against (extended if they needed new tools)."""


def propose_new_skills(
    teacher: Teacher,
    tickets: Sequence[Ticket],
    library: SkillLibrary,
    catalog: ToolCatalog,
    *,
    fixed_catalog: bool = False,
    max_repairs: int = 3,
) -> NewSkillProposals:
    """Group the tickets no skill handles and write a skill per group, as in induction.

    Unless ``fixed_catalog`` (a real backend's API), the catalog is first extended with the tools
    the new groups need.
    """
    existing = list(library.active())
    inventory = propose_inventory(teacher, tickets, existing, max_repairs=max_repairs)
    if inventory.groups and not fixed_catalog:
        catalog = propose_catalog(teacher, inventory.groups, catalog, max_repairs=max_repairs)
    others = [(s.skill_id, s.scheduling.goal) for s in existing]
    others += [(g.spec.skill_id, g.spec.description) for g in inventory.groups]
    added: list[AddSkill] = []
    failed: list[str] = []
    for group in inventory.groups:
        try:
            skill = write_skill(teacher, group, catalog, others, max_repairs=max_repairs)
        except RepairFailedError:
            failed.append(group.spec.skill_id)
            continue
        refined = skill.model_copy(
            update={
                "provenance": skill.provenance.model_copy(
                    update={"origin": Origin.REFINED, "note": "new skill from operator feedback"}
                )
            }
        )
        added.append(
            AddSkill(
                skill=refined,
                rationale=f"operators reported requests no skill handles: {group.spec.description}",
                evidence=tuple(t.ticket_id for t in group.tickets),
            )
        )
    return NewSkillProposals(
        added=tuple(added), joined=inventory.existing, failed=tuple(failed), catalog=catalog
    )


def feedback_line(label: FeedbackLabel, text: str) -> str:
    note = f" Operator note: {label.note}" if label.note else ""
    match label:
        case WrongStep(step_id=step):
            return f"Wrong step '{step}' for the message {text!r}.{note}"
        case ToolError(step_id=step, tool=tool):
            return f"Tool error: '{tool}' in step '{step}' for the message {text!r}.{note}"
        case BadResponse(better_response=better):
            hint = f" A better reply: {better!r}." if better else ""
            return f"Bad final reply to the message {text!r}.{hint}{note}"
        case WrongSkill():
            return f"The message {text!r} was routed to the wrong skill.{note}"


def propose_rewrite(
    teacher: Teacher,
    skill: Skill,
    labels: Sequence[FeedbackLabel],
    tickets: Mapping[TicketId, Ticket],
    *,
    catalog: ToolCatalog,
    other_skill_ids: frozenset[str] = frozenset(),
    max_repairs: int = 3,
) -> EditSkill:
    """A corrected skill, validated like an induced one. Raises ``RepairFailedError``."""
    texts = [tickets[label.ticket_id].text for label in labels]
    request = TeacherRequest(
        task="rewrite_skill",
        system=SKILL_SYSTEM,
        prompt=rewrite_prompt(
            to_markdown(skill),
            [feedback_line(label, tickets[label.ticket_id].text) for label in labels],
            sorted(set(texts)),
        ),
    )
    new_ids = [label.ticket_id for label in labels]
    check = draft_check(
        skill.skill_id, (*skill.provenance.evidence, *new_ids), catalog, other_skill_ids
    )
    draft = generate_with_repair(
        teacher, request, SkillDraft, check=check, max_repairs=max_repairs
    ).value
    rewritten = draft_to_skill(draft, skill.skill_id, skill.provenance.evidence)
    revised = rewritten.model_copy(
        update={
            "version": skill.version + 1,
            "provenance": _refined(
                skill, note=f"rewritten after {len(labels)} operator label(s)", new_evidence=new_ids
            ),
        }
    )
    return EditSkill(
        skill_id=skill.skill_id,
        base_version=skill.version,
        new_skill=revised,
        rationale=f"operators reported {len(labels)} execution error(s)",
        evidence=tuple(new_ids),
    )

"""Lean skills: an SSL skill rewritten for a small model's context window.

A lean rewrite keeps the three layers but at most ``max_steps`` steps, covering only what the model
would otherwise get wrong (lookups, outcome-changing decisions, the action), and adds plain-language
pitfalls inferred from the tickets. The teacher sees the skill and its tickets; a policy document
only if one is passed explicitly.
"""

from collections.abc import Callable, Sequence
from typing import Final

from sslcs.application.induction.models import SkillDraft
from sslcs.application.induction.prompts import SKILL_SYSTEM
from sslcs.application.induction.steps import draft_check, draft_to_skill
from sslcs.application.repair import generate_with_repair
from sslcs.application.teacher import Teacher
from sslcs.domain.render import to_markdown, to_prompt
from sslcs.domain.skill import Origin, Provenance, Skill
from sslcs.domain.tools import ToolCatalog, tool_catalog_summary
from sslcs.ports.llm import TeacherRequest

LEAN_NOTE: Final = "lean rewrite"
"""Prefix of a lean skill's provenance note."""
MAX_STEPS: Final = 8
MAX_PITFALLS: Final = 5
MAX_STEP_WORDS: Final = 25
"""Per-step limit, so steps cannot be merged into long paragraphs."""
MAX_CHARS: Final = 2200
"""Limit on the whole skill as the small model reads it (``to_prompt``)."""

LEAN_SYSTEM: Final = f"""\
{SKILL_SYSTEM}

## Lean skills
You now REWRITE an existing skill for a small (8B) tool-calling model that reads it in its \
context window and follows it itself. The model already greets, notes what the customer says \
and writes replies; do NOT spell those out as steps. Keep only what it would otherwise get wrong:
- where every value the lookups and the action need comes from. Ask the customer for what only \
they know (their email, or name and zip code, before looking them up; a choice the policy \
leaves to them, such as a cancellation reason) - never let the model fill it in. Look up what \
the store knows (the customer's orders from their user details when they do not know the order \
id; the product's variants before choosing a new item);
- the lookups that are needed, in the right order (e.g. identify the customer, then the order);
- the decisions that change the outcome (e.g. pending vs. delivered, which item, which payment);
- the action itself (the CALL_TOOL step), once per order, and what to do if it fails.
At most MAX_STEPS steps in total, in 1-3 scenes, and each step's instruction at most \
MAX_STEP_WORDS words: say what to do, not how to phrase it. The whole skill as the model reads it \
must stay under MAX_CHARS characters, so keep the goal to one short sentence, keep only the \
invariants and escalation rules that matter for this request, and keep descriptions short. Keep \
the scheduling layer (intent, examples, keywords) for routing, with no real order numbers, item \
ids, emails or addresses in the examples (the model takes them for the customer's).
Add 'pitfalls' to the policy: 1-{MAX_PITFALLS} short sentences, each one concrete trap of this \
kind of request that the tickets show or imply (which payment method a refund goes to, that only \
the items the customer names are included, that an order can be changed only once, ...). No \
generic advice ("be polite", "verify the customer")."""


def lean_system(max_steps: int = MAX_STEPS, max_chars: int = MAX_CHARS) -> str:
    return (
        LEAN_SYSTEM.replace("MAX_STEPS steps", f"{max_steps} steps")
        .replace("MAX_STEP_WORDS words", f"{MAX_STEP_WORDS} words")
        .replace("MAX_CHARS characters", f"{max_chars} characters")
    )


def lean_prompt(
    skill: Skill, tickets: Sequence[str], catalog: ToolCatalog, policy: str | None = None
) -> str:
    """``policy``: the company's written policy, if the agent will have it too."""
    parts = [
        f"Rewrite the skill '{skill.skill_id}' as a lean skill.",
        "",
        "## The current skill",
        to_markdown(skill),
        f"## Tickets this skill handles ({len(tickets)})",
        *[f"- {text}" for text in tickets],
        "",
        "## Tool catalog (use only these tools)",
        tool_catalog_summary(catalog) or "(no tools)",
    ]
    if policy:
        parts += [
            "",
            "## Company policy (the skill's steps, rules and pitfalls must agree with it)",
            policy,
        ]
    return "\n".join(parts)


def lean_check(
    skill: Skill,
    catalog: ToolCatalog,
    known_skills: frozenset[str],
    max_steps: int,
    max_chars: int = MAX_CHARS,
) -> Callable[[SkillDraft], list[str]]:
    """The validator every skill passes, plus the lean limits."""
    valid = draft_check(skill.skill_id, skill.provenance.evidence, catalog, known_skills)

    def check(draft: SkillDraft) -> list[str]:
        problems = valid(draft)
        steps = [step for scene in draft.structure.scenes for step in scene.steps]
        if len(steps) > max_steps:
            problems.append(
                f"the skill has {len(steps)} steps; a lean skill has at most {max_steps}"
            )
        wordy = [st.step_id for st in steps if len(st.instruction.split()) > MAX_STEP_WORDS]
        if wordy:
            problems.append(
                f"instructions over {MAX_STEP_WORDS} words in steps {', '.join(wordy)}: "
                "shorten them"
            )
        if not problems:
            size = len(to_prompt(draft_to_skill(draft, skill.skill_id, skill.provenance.evidence)))
            if size > max_chars:
                problems.append(
                    f"the skill reads as {size} characters; at most {max_chars}: shorten the goal, "
                    "instructions and rule descriptions, and drop rules that do not matter here"
                )
        if not 1 <= len(draft.policy.pitfalls) <= MAX_PITFALLS:
            problems.append(f"give 1-{MAX_PITFALLS} pitfalls (got {len(draft.policy.pitfalls)})")
        return problems

    return check


def lean_skill(
    teacher: Teacher,
    skill: Skill,
    tickets: Sequence[str],
    catalog: ToolCatalog,
    *,
    known_skills: frozenset[str] = frozenset(),
    max_steps: int = MAX_STEPS,
    max_chars: int = MAX_CHARS,
    max_tickets: int = 25,
    max_repairs: int = 3,
    policy: str | None = None,
) -> Skill:
    """The lean version of ``skill`` (same id and evidence, one version later).

    Raises ``RepairFailedError`` if the teacher's rewrite stays invalid.
    """
    request = TeacherRequest(
        task="lean_skill",
        system=lean_system(max_steps, max_chars),
        prompt=lean_prompt(skill, tickets[:max_tickets], catalog, policy),
    )
    others = known_skills - {skill.skill_id}
    draft = generate_with_repair(
        teacher,
        request,
        SkillDraft,
        check=lean_check(skill, catalog, others, max_steps, max_chars),
        max_repairs=max_repairs,
    ).value
    lean = draft_to_skill(draft, skill.skill_id, skill.provenance.evidence)
    provenance = Provenance(
        origin=Origin.REFINED,
        note=f"{LEAN_NOTE} of v{skill.version} (at most {max_steps} steps, with pitfalls)",
        evidence=skill.provenance.evidence,
    )
    return lean.model_copy(update={"version": skill.version + 1, "provenance": provenance})

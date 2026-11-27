"""Prompts for refining skills from operator feedback.

Rewriting a whole skill reuses the induction guide (``SKILL_SYSTEM``), which states every rule the
validator enforces, so a refined skill is held to exactly the same standard as an induced one.
"""

from collections.abc import Sequence
from typing import Final

ROUTING_FIX_SYSTEM: Final = """\
You maintain the routing texts of one skill in a customer-support automation system. A router \
picks the skill for a new customer message by comparing the message with the skill's intent \
examples; a message containing one of the skill's negative keywords is never routed to it.

Operators reported misrouted messages. Propose the smallest change to THIS skill's routing texts:
- add_intent_examples: short paraphrases (in the customers' style) of the messages that belong to \
this skill but were sent elsewhere; do not copy them verbatim, and do not add examples for the \
other kind of message;
- add_negative_keywords: short phrases (two or three words) that appear in the messages that were \
wrongly sent to this skill and that signal a different request. A negative keyword must never \
occur in a message that belongs to this skill or in its own intent examples, otherwise it would \
block them;
- leave a list empty if nothing should be added there."""


def routing_fix_prompt(
    skill_summary: str,
    examples: Sequence[str],
    incoming: Sequence[tuple[str, str]],
    outgoing: Sequence[tuple[str, str]],
) -> str:
    """``incoming``: (message, skill it was sent to instead); ``outgoing``: (message, skill it
    belongs to)."""
    parts = [
        "## Skill",
        skill_summary,
        "",
        "## Current intent examples",
        *[f"- {e}" for e in examples],
    ]
    if incoming:
        parts += ["", "## Messages that belong to this skill but were sent elsewhere"]
        parts += [f"- {text}  (sent to: {target})" for text, target in incoming]
    if outgoing:
        parts += ["", "## Messages wrongly sent to this skill"]
        parts += [f"- {text}  (belongs to: {owner})" for text, owner in outgoing]
    parts += ["", "Propose the routing change."]
    return "\n".join(parts)


def rewrite_prompt(skill_markdown: str, feedback: Sequence[str], tickets: Sequence[str]) -> str:
    """Ask for a corrected version of one skill. ``feedback``: one line per operator label."""
    return "\n".join(
        [
            "Revise the existing skill below so that it no longer makes the errors operators "
            "reported. Keep everything that works; change only what the feedback requires. Keep "
            "the same skill purpose and the same tool names.",
            "",
            "## Current skill",
            skill_markdown,
            "",
            "## Operator feedback",
            *[f"- {line}" for line in feedback],
            "",
            "## Customer messages involved",
            *[f"- {t}" for t in tickets],
            "",
            "Return the complete revised skill.",
        ]
    )

"""Skill guidance for a tool-calling small model that tracks its own position in a procedure.

The model sees a catalog of every skill's scheduling layer, ranked by the router for the latest
customer message, and opens a skill (structural and logical layers) once it knows what the customer
needs. Opening can wait for a lookup: "modify my order" means an exchange for a delivered order but
a modification for a pending one.
"""

import re
from collections.abc import Callable, Sequence
from typing import Final

from sslcs.application.routing import TicketRouter
from sslcs.domain.ids import SkillId, TicketId
from sslcs.domain.render import to_prompt
from sslcs.domain.skill import Skill
from sslcs.domain.ticket import Ticket

SKILL_PREFIX: Final = "skill_"
"""Each skill is a tool named ``skill_<id>`` (some skill ids equal a store tool's name)."""
CATALOG: Final = """\
The company's skill library: one procedure per kind of request. Each skill is a tool: when you \
know what the customer needs (after verifying them and looking up what you need), call the \
matching `skill_...` tool to get its procedure, then follow it step by step, keeping track of \
which step you are at. Calling a skill tool only shows you the procedure; it changes nothing in \
the store. For another request, call its skill. If no skill fits, rely on the policy."""
_ID: Final = re.compile(r"#?\b[A-Za-z]{0,2}\d{4,}\b")
"""Ids in example requests are masked, or the model takes them for the customer's own."""

type Render = Callable[[Skill], str]


class SkillGuide:
    def __init__(
        self,
        skills: Sequence[Skill],
        router: TicketRouter,
        *,
        render: Render = to_prompt,
    ) -> None:
        self._skills: dict[SkillId, Skill] = {s.skill_id: s for s in skills if s.is_active}
        if not self._skills:
            raise ValueError("a skill guide needs at least one active skill")
        self._router = router
        self._render = render

    @property
    def skill_ids(self) -> list[SkillId]:
        return sorted(self._skills)

    @staticmethod
    def tool_name(skill_id: str) -> str:
        return f"{SKILL_PREFIX}{skill_id}"

    def skill_of(self, tool: str) -> SkillId | None:
        """The skill a ``skill_<id>`` tool stands for (``None`` for any other tool)."""
        if not tool.startswith(SKILL_PREFIX):
            return None
        skill_id = SkillId(tool.removeprefix(SKILL_PREFIX))
        return skill_id if skill_id in self._skills else None

    def tools(self) -> list[tuple[str, str]]:
        """(tool name, description) per skill: its scheduling layer, which is all a choice needs."""
        return [
            (self.tool_name(s), f"Get the procedure for: {self._skills[s].scheduling.goal}")
            for s in self.skill_ids
        ]

    def rank(self, text: str, conversation_id: str) -> list[SkillId]:
        """Every skill, best match for ``text`` first (alphabetical if ``text`` is blank)."""
        if not text.strip():
            return self.skill_ids
        (route,) = self._router.route([Ticket(ticket_id=TicketId(conversation_id), text=text)])
        ranked = [SkillId(r.unit_id) for r in route.ranked if r.unit_id in self._skills]
        return ranked + [s for s in self.skill_ids if s not in ranked]

    def catalog(self, order: Sequence[SkillId]) -> str:
        """The scheduling layer of every skill, in ``order`` (ids in the examples left out)."""
        lines = [CATALOG, ""]
        for skill_id in order:
            sch = self._skills[skill_id].scheduling
            shown = _ID.sub("...", sch.intent_examples[0]) if sch.intent_examples else ""
            example = f' (e.g. "{shown}")' if shown else ""
            lines.append(f"- `{self.tool_name(skill_id)}`: {sch.goal}{example}")
        return "\n".join(lines)

    def tools_of(self, skill_id: str) -> frozenset[str]:
        """The tools the skill's steps call (its account-changing action among them)."""
        skill = self._skills.get(SkillId(skill_id))
        steps = skill.steps() if skill is not None else ()
        return frozenset(str(step.tool) for step in steps if step.tool is not None)

    def open(self, skill_id: str) -> str:
        """The skill's rendered procedure, or a correction if the id is unknown."""
        skill = self._skills.get(SkillId(skill_id))
        if skill is None:
            known = ", ".join(self.skill_ids)
            return f"There is no skill `{skill_id}`. The skill ids are: {known}."
        return self._render(skill)

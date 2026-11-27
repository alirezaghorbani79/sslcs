"""A tiny scripted world for induction tests: three intents recognised by one keyword each.

``WorldTeacher`` answers every induction task the way a competent teacher would, deterministically,
by parsing the prompts it receives. Tests customise behaviour through its attributes.
"""

import re
from typing import Any

from pydantic import JsonValue

from sslcs.domain.ids import TicketId
from sslcs.domain.ticket import Ticket
from sslcs.eval.data import LabeledTicket
from sslcs.ports.llm import JsonSchema, TeacherRequest

KEYWORDS = {"cancel": "cancel_order", "refund": "track_refund", "password": "reset_password"}
VOCABULARY = list(KEYWORDS)


def ticket(n: int, text: str) -> Ticket:
    return Ticket(ticket_id=TicketId(f"w{n:03d}"), text=text)


def simple_draft(skill_id: str, examples: list[str]) -> dict[str, Any]:
    """A small valid skill: look the case up with the skill's own read tool, then reply."""
    return {
        "name": skill_id.replace("_", " ").capitalize(),
        "scheduling": {
            "intent": "whatever",  # the pipeline overwrites it with the skill id
            "goal": f"Resolve {skill_id.replace('_', ' ')} requests.",
            "intent_examples": examples[:8] or [skill_id],
        },
        "structure": {
            "entry_scene": "S_MAIN",
            "scenes": [
                {
                    "scene_id": "S_MAIN",
                    "type": "ACT",
                    "goal": "Look up and answer.",
                    "entry_step": "look_up",
                    "steps": [
                        {
                            "step_id": "look_up",
                            "act": "LOOKUP",
                            "tool": f"lookup_{skill_id}",
                            "instruction": "Look up the case.",
                            "inputs": ["ticket"],
                            "outputs": ["record"],
                            "next": [{"to": "reply"}],
                        },
                        {
                            "step_id": "reply",
                            "act": "RESPOND",
                            "instruction": "Answer the customer.",
                            "inputs": ["record"],
                            "next": [{"to": "YIELD_SUCCESS"}],
                        },
                    ],
                    "on_success": "END_SUCCESS",
                }
            ],
        },
        "policy": {"risk_level": "LOW"},
    }


def chain_draft(name: str, tools: list[str], examples: list[str]) -> dict[str, Any]:
    """A valid skill that looks up with each of ``tools`` in turn, then replies."""
    steps: list[dict[str, Any]] = [
        {
            "step_id": f"look_{k}",
            "act": "LOOKUP",
            "tool": tool,
            "instruction": f"Look up with {tool}.",
            "inputs": ["ticket"],
            "outputs": [f"record_{k}"],
            "next": [{"to": f"look_{k + 1}" if k + 1 < len(tools) else "reply"}],
        }
        for k, tool in enumerate(tools)
    ]
    steps.append(
        {
            "step_id": "reply",
            "act": "RESPOND",
            "instruction": "Answer the customer.",
            "inputs": [f"record_{len(tools) - 1}"] if tools else ["ticket"],
            "next": [{"to": "YIELD_SUCCESS"}],
        }
    )
    return {
        "name": name,
        "scheduling": {
            "intent": "whatever",
            "goal": f"Resolve {name} requests.",
            "intent_examples": examples[:8] or [name],
        },
        "structure": {
            "entry_scene": "S_MAIN",
            "scenes": [
                {
                    "scene_id": "S_MAIN",
                    "type": "ACT",
                    "goal": "Look up and answer.",
                    "entry_step": steps[0]["step_id"],
                    "steps": steps,
                    "on_success": "END_SUCCESS",
                }
            ],
        },
        "policy": {"risk_level": "LOW"},
    }


def optional_last_draft(name: str, tools: list[str], optional: str) -> dict[str, Any]:
    """``tools`` in turn, then ``optional``, which a branch may skip."""
    draft = chain_draft(name, [*tools, optional], [])
    last = draft["structure"]["scenes"][0]["steps"][len(tools) - 1]
    last["next"] = [
        {"to": f"look_{len(tools)}", "when": f"exists($record_{len(tools) - 1})"},
        {"to": "reply"},
    ]
    return draft


def _section(prompt: str, title: str) -> list[str]:
    """Lines of a '## title' section (until the next blank line)."""
    lines = prompt.split("\n")
    for i, line in enumerate(lines):
        if line.startswith(f"## {title}"):
            body: list[str] = []
            for next_line in lines[i + 1 :]:
                if not next_line.strip():
                    break
                body.append(next_line)
            return body
    return []


def skill_for(text: str) -> str | None:
    lowered = text.lower()
    for keyword, skill_id in KEYWORDS.items():
        if keyword in lowered:
            return skill_id
    return None


class WorldTeacher:
    """Handler for ``FunctionTeacherBackend``."""

    def __init__(self) -> None:
        self.invalid_first_draft: set[str] = set()
        """Skills whose first draft is invalid (repaired on the next attempt)."""
        self.always_invalid: set[str] = set()
        self.merge_pairs: set[frozenset[str]] = set()
        self.prerequisites: dict[str, list[str]] = {}
        self.no_groups = False
        self.absorb: dict[str, str] = {}
        """Inventory puts tickets of skill key into the group of skill value (absorption)."""
        self.drop: set[str] = set()
        """Inventory leaves tickets of these skills unassigned."""
        self.drop_texts: set[str] = set()
        """Inventory leaves these individual tickets unassigned."""
        self.audit_keeps_all = False
        """The audit finds no misfits (a teacher that misses the problem)."""
        self.split_misses_first = False
        """The first split answer leaves out ticket 1 (repaired on the next attempt)."""
        self.refine_keeps_all = False
        """Refinement never splits (a teacher that misses the problem)."""
        self.refine_first_drops: bool = False
        """The first refinement answer leaves out ticket 1 (repaired on the next attempt)."""
        self.refine_names: dict[str, str] = {}
        """Refinement names the subgroup of skill key with this id instead."""
        self.refine_split_last: str | None = None
        """Refinement moves every group's last ticket into a subgroup with this id."""
        self.fix_negative_keywords: list[str] = []
        """Negative keywords every routing fix proposes."""
        self.fix_bad_first: str | None = None
        """A negative keyword proposed on the first attempt only (rejected, then repaired)."""
        self.rewrite_invalid = False
        """Every rewritten skill uses a tool that does not exist."""

    def __call__(self, request: TeacherRequest, schema: JsonSchema) -> JsonValue:
        task, _, suffix = request.task.partition(":")
        repair = suffix == "repair"
        if task == "inventory":
            return self.inventory(request.prompt)
        if task.startswith("tool_catalog"):
            return self.catalog(request.prompt)
        if task == "write_skill":
            return self.draft(request.prompt, repair)
        if task == "split_requests":
            return self.split(request.prompt, repair)
        if task == "audit_group":
            return self.audit(request.prompt)
        if task == "refine_group":
            return self.refine(request.prompt, repair)
        if task in ("place_leftovers", "place_messages"):
            return self.place(request.prompt)
        if task == "routing_fix":
            return self.routing_fix(request.prompt, repair)
        if task == "rewrite_skill":
            return self.rewrite(request.prompt)
        if task == "imagine_requests":
            return self.imagine(request.prompt)
        if task in ("trace_repair", "blind_repair"):
            return self.repair_from_traces(request.prompt)
        if task == "extra_repair":
            return self.repair_extra(request.prompt)
        if task == "path_repair":
            return self.repair_from_traces(request.prompt)
        if task == "intent_grouping":
            return self.intent_grouping(request.prompt)
        if task in ("idas_prototypes", "idas_labels"):
            return self.idas_labels(request.prompt)
        if task == "merge_decision":
            ids = frozenset(re.findall(r"^### (\w+):", request.prompt, flags=re.MULTILINE))
            return {"same_procedure": ids in self.merge_pairs, "reason": "scripted"}
        raise AssertionError(f"unexpected task {request.task}")

    def inventory(self, prompt: str) -> JsonValue:
        existing = {
            line[2:].split(":", 1)[0] for line in _section(prompt, "Skills that already exist")
        }
        groups: dict[str, list[int]] = {}
        assigned: dict[str, list[int]] = {}
        unassigned: list[int] = []
        for line in _section(prompt, "Tickets"):
            number, text = line.split(". ", 1)
            skill_id = skill_for(text)
            if skill_id in self.drop or text in self.drop_texts:
                skill_id = None
            elif skill_id is not None and skill_id not in existing:
                skill_id = self.absorb.get(skill_id, skill_id)
            if skill_id is None or self.no_groups:
                unassigned.append(int(number))
            elif skill_id in existing:
                assigned.setdefault(skill_id, []).append(int(number))
            else:
                groups.setdefault(skill_id, []).append(int(number))
        answer: dict[str, Any] = {
            "groups": [
                {
                    "skill_id": sid,
                    "name": sid,
                    "description": f"Customers who {sid}.",
                    "tickets": numbers,
                }
                for sid, numbers in groups.items()
            ],
            "existing": [{"skill_id": sid, "tickets": n} for sid, n in assigned.items()],
            "unassigned": unassigned,
        }
        return answer

    def imagine(self, prompt: str) -> JsonValue:
        """Requests imagined from the policy: the world's three kinds of request, in turn."""
        n = int(re.findall(r"Write exactly (\d+) customer messages", prompt)[0])
        kinds = ["I want to cancel my order", "Where is my refund", "Please reset my password"]
        messages: list[JsonValue] = [f"{kinds[k % 3]} (case {k})" for k in range(n)]
        return {"messages": messages}

    def repair_from_traces(self, prompt: str) -> JsonValue:
        """A revision that follows the agents of the first conversation shown, step by step."""
        line = next(x for x in prompt.split("\n") if x.startswith("Agent's actions, in order: "))
        tools = line.split(": ", 1)[1].split(" -> ")
        return {"skill": chain_draft("repaired", tools, []), "refused": []}

    def repair_extra(self, prompt: str) -> JsonValue:
        """The agents' actions of the first conversation, then the forced step made optional."""
        line = next(x for x in prompt.split("\n") if x.startswith("Agent's actions, in order: "))
        tools = line.split(": ", 1)[1].split(" -> ")
        forced = re.findall(r"the skill always uses `([^`]+)`", prompt)[0]
        return {"skill": optional_last_draft("repaired", tools, forced), "refused": []}

    def intent_grouping(self, prompt: str) -> JsonValue:
        """The one-prompt LLM baseline: groups by keyword, messages without one unassigned."""
        groups: dict[str, list[int]] = {}
        unassigned: list[int] = []
        for line in _section(prompt, "Messages"):
            number, text = line.split(". ", 1)
            skill_id = skill_for(text)
            if skill_id is None:
                unassigned.append(int(number))
            else:
                groups.setdefault(skill_id, []).append(int(number))
        answer: dict[str, Any] = {
            "groups": [
                {"name": sid.replace("_", " "), "messages": numbers}
                for sid, numbers in groups.items()
            ],
            "unassigned": unassigned,
        }
        return answer

    def idas_labels(self, prompt: str) -> JsonValue:
        """IDAS labels: the keyword's skill in words, or a generic label."""
        labels: list[JsonValue] = []
        for line in _section(prompt, "Messages"):
            number, text = line.split(". ", 1)
            label = (skill_for(text) or "other_request").replace("_", " ")
            labels.append({"message": int(number), "label": label})
        return {"labels": labels}

    def split(self, prompt: str, repair: bool) -> JsonValue:
        """Requests are separated by " ; " in the scripted tickets."""
        requests: list[JsonValue] = []
        for line in _section(prompt, "Tickets"):
            number, text = line.split(". ", 1)
            if self.split_misses_first and not repair and number == "1":
                continue
            for part in text.split(" ; "):
                requests.append({"ticket": int(number), "text": part})
        return {"requests": requests}

    def audit(self, prompt: str) -> JsonValue:
        (header,) = _section(prompt, "Skill")
        group_skill = header.split(":", 1)[0]
        misfits: list[JsonValue] = []
        for line in _section(prompt, "Tickets"):
            number, text = line.split(". ", 1)
            if not self.audit_keeps_all and skill_for(text) not in (group_skill, None):
                misfits.append(int(number))
        return {"misfits": misfits, "reason": "scripted"}

    def refine(self, prompt: str, repair: bool) -> JsonValue:
        """Split a group by the keyword each ticket needs (tickets without one join the first)."""
        (header,) = _section(prompt, "Group")
        group_skill = header.split(":", 1)[0]
        parts: dict[str, list[int]] = {}
        for line in _section(prompt, "Tickets"):
            number, text = line.split(". ", 1)
            key = group_skill if self.refine_keeps_all else (skill_for(text) or group_skill)
            parts.setdefault(key, []).append(int(number))
        if self.refine_split_last is not None:
            numbers = [n for ns in parts.values() for n in ns]
            last = max(numbers)
            for ns in parts.values():
                if last in ns:
                    ns.remove(last)
            parts[self.refine_split_last] = [last]
        if self.refine_first_drops and not repair:
            for numbers in parts.values():
                if 1 in numbers:
                    numbers.remove(1)
        subgroups: list[dict[str, Any]] = [
            {
                "skill_id": self.refine_names.get(sid, sid),
                "name": sid,
                "description": f"Customers who {sid}.",
                "tickets": numbers,
            }
            for sid, numbers in parts.items()
            if numbers
        ]
        answer: dict[str, Any] = {"subgroups": subgroups, "reason": "scripted"}
        return answer

    def place(self, prompt: str) -> JsonValue:
        known = {
            line[2:].split(":", 1)[0] for line in _section(prompt, "Skills that already exist")
        }
        groups: dict[str, list[int]] = {}
        assigned: dict[str, list[int]] = {}
        unassigned: list[int] = []
        for line in _section(prompt, "Tickets"):
            number, text = line.split(". ", 1)
            skill_id = skill_for(text)
            if skill_id is None:
                unassigned.append(int(number))
            elif skill_id in known:
                assigned.setdefault(skill_id, []).append(int(number))
            else:
                groups.setdefault(skill_id, []).append(int(number))
        answer: dict[str, Any] = {
            "groups": [
                {"skill_id": sid, "name": sid, "description": f"Customers who {sid}.", "tickets": n}
                for sid, n in groups.items()
            ],
            "existing": [{"skill_id": sid, "tickets": n} for sid, n in assigned.items()],
            "unassigned": unassigned,
        }
        return answer

    def catalog(self, prompt: str) -> JsonValue:
        existing = {line[2:].split("(", 1)[0] for line in _section(prompt, "Tools that already")}
        skill_ids = [
            line[2:].split(":", 1)[0]
            for line in _section(prompt, "Skills")
            if line.startswith("- ")
        ]
        return {
            "tools": [
                {"name": f"lookup_{sid}", "description": f"Look up {sid}.", "kind": "read"}
                for sid in skill_ids
                if f"lookup_{sid}" not in existing
            ]
        }

    def routing_fix(self, prompt: str, repair: bool) -> JsonValue:
        """Paraphrase incoming messages as examples ("also: ..."); scripted negative keywords."""
        incoming = _section(prompt, "Messages that belong to this skill but were sent elsewhere")
        examples = [f"also: {line[2:].split('  (sent to:')[0]}" for line in incoming][:6]
        negatives = list(self.fix_negative_keywords)
        if self.fix_bad_first is not None and not repair:
            negatives.append(self.fix_bad_first)
        answer: dict[str, Any] = {
            "add_intent_examples": examples,
            "add_negative_keywords": negatives,
            "rationale": "scripted",
        }
        return answer

    def rewrite(self, prompt: str) -> JsonValue:
        match = re.search(r"\(`(\w+)` v\d+", prompt)
        assert match is not None
        skill_id = match.group(1)
        draft = simple_draft(skill_id, [f"revised {skill_id}"])
        if self.rewrite_invalid:
            draft["structure"]["scenes"][0]["steps"][0]["tool"] = "no_such_tool"
        return draft

    def draft(self, prompt: str, repair: bool) -> JsonValue:
        match = re.search(r"Write the skill '(\w+)'", prompt)
        assert match is not None
        skill_id = match.group(1)
        examples = [line[2:] for line in _section(prompt, "Tickets this skill must handle")]
        draft = simple_draft(skill_id, examples)
        draft["scheduling"]["prerequisites"] = self.prerequisites.get(skill_id, [])
        broken = skill_id in self.always_invalid or (
            skill_id in self.invalid_first_draft and not repair
        )
        if broken:
            draft["structure"]["scenes"][0]["steps"][0]["tool"] = "no_such_tool"
        return draft


SECRETS = {
    "cancel": "SECRET_INTENT_CANCEL",
    "refund": "SECRET_INTENT_REFUND",
    "password": "SECRET_INTENT_PASSWORD",
}


def labeled_items() -> list[LabeledTicket]:
    """90 labelled tickets, 30 per keyword; gold intents are secret strings (leak tests)."""
    phrasings = ["please {} now", "i need help, {}", "{} asap", "can you {}", "{} thanks"]
    actions = {
        "cancel": "cancel my order",
        "refund": "where is my refund",
        "password": "reset my password",
    }
    items: list[LabeledTicket] = []
    for keyword, action in actions.items():
        for i in range(30):
            text = phrasings[i % len(phrasings)].format(action) + f" #{i}"
            items.append(
                LabeledTicket(
                    ticket=Ticket(ticket_id=TicketId(f"{keyword}-{i:02d}"), text=text),
                    intent=SECRETS[keyword],
                    category="SECRET_CATEGORY",
                )
            )
    return items

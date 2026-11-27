"""The language work of the executor, done by the local small model.

Every call has one narrow job and, where possible, a constrained output (JSON schema or a tool
call). The executor decides which step runs next; the model only extracts, phrases, fills
arguments and judges.
"""

import json
import re
from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import JsonValue

from sslcs.domain.graph import compared_constants
from sslcs.domain.layers import EntitySpec, EntityType, Step
from sslcs.domain.skill import Skill
from sslcs.domain.tools import ToolDef
from sslcs.ports.llm import ChatModel, ChatOptions, Message, ToolSpec, Usage

_JSON_TYPES: Final = {
    EntityType.STRING: "string",
    EntityType.IDENTIFIER: "string",
    EntityType.EMAIL: "string",
    EntityType.DATE: "string",
    EntityType.INTEGER: "integer",
    EntityType.NUMBER: "number",
    EntityType.BOOLEAN: "boolean",
}

SYSTEM: Final = """\
You are a customer-support agent following a fixed procedure (a skill). You only do the single \
task you are asked to do now. Never invent facts: use only the conversation and the known data. \
Personal data may appear as placeholders like {{Order Number}}; treat them as the value. Copy \
identifiers (order, item, user ids, emails) exactly as written, including symbols such as '#'."""


def tool_spec(tool: ToolDef) -> ToolSpec:
    properties: dict[str, JsonValue] = {}
    for p in tool.parameters:
        value: dict[str, JsonValue] = {"type": _JSON_TYPES[p.type]}
        if p.is_list:
            value = {"type": "array", "items": value}
        properties[p.name] = {**value, "description": p.description}
    required: list[JsonValue] = [p.name for p in tool.parameters if p.required]
    return ToolSpec(
        name=tool.name,
        description=tool.description,
        parameters={"type": "object", "properties": properties, "required": required},
    )


def _context(skill: Skill, step: Step, bindings: Mapping[str, JsonValue]) -> str:
    known = {k: v for k, v in bindings.items() if k != "ticket"}
    return (
        f"Skill: {skill.name} - {skill.scheduling.goal}\n"
        f"Current step ({step.act.value}): {step.instruction}\n"
        f"Known data: {json.dumps(known, ensure_ascii=False, default=str) if known else 'none'}"
    )


def _from_conditions(values: Sequence[JsonValue]) -> dict[str, JsonValue] | None:
    """The schema a variable's compared constants imply (boolean or string enum), if any."""
    if not values:
        return None
    if all(isinstance(v, bool) for v in values):
        return {"type": ["boolean", "null"]}
    if all(isinstance(v, str) for v in values):
        return {"enum": [*values, None]}
    return None


def _output_schema(skill: Skill, step: Step, *, untyped: str | None) -> dict[str, JsonValue]:
    """JSON schema for a step's outputs.

    Declared entities are typed (or null). Other outputs take the type implied by the skill's
    conditions (``$confirmed == true`` makes a boolean), so an extracted "yes" can still equal
    ``true``; failing that, ``untyped``, or any JSON value if ``untyped`` is ``None``.
    """
    entities: dict[str, EntitySpec] = {
        e.name: e
        for e in (*skill.scheduling.required_entities, *skill.scheduling.optional_entities)
    }
    compared = compared_constants(skill.structure, skill.policy)
    properties: dict[str, JsonValue] = {}
    for name in step.outputs:
        entity = entities.get(name)
        description = entity.description if entity else name.replace("_", " ")
        implied = None if entity else _from_conditions(compared.get(name, []))
        json_type = _JSON_TYPES[entity.type] if entity else untyped
        if implied is not None:
            properties[name] = {**implied, "description": description}
        elif json_type is not None:
            properties[name] = {"type": [json_type, "null"], "description": description}
        else:
            properties[name] = {"description": description}
    return {
        "type": "object",
        "properties": properties,
        "required": list(step.outputs),
        "additionalProperties": False,
    }


_EDGE = re.compile(r"^[^\w]+|[^\w]+$")


def _strings(value: JsonValue) -> list[str]:
    """Every string in a JSON value, dictionary keys included (tool results hold ids as keys)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in (k, *_strings(v))]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def restore_identifier(
    value: str, conversation: Sequence[Message], known: Mapping[str, JsonValue] | None = None
) -> str:
    """The exact spelling of an identifier whose symbols were dropped ("W2378156").

    Returns a customer token or a tool-result string that equals ``value`` up to leading and
    trailing symbols, else ``value`` itself.
    """
    if not value or any(c.isspace() for c in value):
        return value
    value = (
        value.strip("\"'`") or value
    )  # a quote copied from the conversation is never part of an id
    for message in conversation:
        if message.role.value != "user":
            continue
        for word in message.content.split():
            token = word.rstrip(".,;:!?)]}\"'")
            if token != value and _EDGE.sub("", token) == value:
                return token
    for name, data in (known or {}).items():
        if name == "ticket":
            continue
        for candidate in _strings(data):
            if candidate != value and _EDGE.sub("", candidate) == value:
                return candidate
    return value


_EXAMPLE = re.compile(r"such as '([^'\s]+)'")


def _shape(text: str) -> str:
    return "".join("9" if c.isdigit() else "A" if c.isalpha() else c for c in text)


def apply_example_format(value: str, description: str) -> str:
    """``value`` with the documented example's leading symbols, if it otherwise has its shape.

    "W2378156" with "such as '#W0000000'" becomes "#W2378156"; other values are unchanged.
    """
    found = _EXAMPLE.search(description)
    if found is None:
        return value
    example = found.group(1)
    core = _EDGE.sub("", example)
    prefix = example[: example.find(core)] if core else ""
    if prefix and not value.startswith(prefix) and _shape(value) == _shape(core):
        return prefix + value
    return value


def restore_identifiers(
    values: dict[str, JsonValue],
    conversation: Sequence[Message],
    known: Mapping[str, JsonValue] | None = None,
) -> dict[str, JsonValue]:
    """``restore_identifier`` on every string (and list of strings) in ``values``."""
    restored: dict[str, JsonValue] = {}
    for key, value in values.items():
        if isinstance(value, str):
            restored[key] = restore_identifier(value, conversation, known)
        elif isinstance(value, list):
            restored[key] = [
                restore_identifier(v, conversation, known) if isinstance(v, str) else v
                for v in value
            ]
        else:
            restored[key] = value
    return restored


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def quote_is_customers(quote: str, conversation: Sequence[Message]) -> bool:
    """True if ``quote`` (case, punctuation and spacing aside) occurs in a customer message."""
    needle = _normalise(quote)
    if len(needle) < 3:
        return False
    return any(needle in _normalise(m.content) for m in conversation if m.role.value == "user")


def _transcript(conversation: Sequence[Message]) -> str:
    speaker = {"user": "Customer", "assistant": "Agent"}
    return "\n".join(
        f"{speaker.get(m.role.value, m.role.value)}: {m.content}" for m in conversation
    )


class StepActor:
    def __init__(self, chat: ChatModel, options: ChatOptions | None = None) -> None:
        self._chat = chat
        self._options = options or ChatOptions()
        self.usage = Usage()

    def _ask(
        self,
        prompt: str,
        *,
        max_tokens: int,
        schema: Mapping[str, JsonValue] | None = None,
        tools: Sequence[ToolSpec] = (),
    ) -> tuple[str, dict[str, JsonValue] | None]:
        response = self._chat.chat(
            [Message.system(SYSTEM), Message.user(prompt)],
            tools=tools,
            response_schema=schema,
            options=self._options.model_copy(update={"max_tokens": max_tokens}),
        )
        self.usage = self.usage + response.usage
        arguments = response.tool_calls[0].arguments if response.tool_calls else None
        return response.content.strip(), arguments

    def _json(self, prompt: str, schema: Mapping[str, JsonValue], max_tokens: int) -> JsonValue:
        content, _ = self._ask(prompt, max_tokens=max_tokens, schema=schema)
        try:
            parsed: JsonValue = json.loads(content)
        except json.JSONDecodeError:
            return None
        return parsed

    def extract(
        self,
        skill: Skill,
        step: Step,
        conversation: Sequence[Message],
        bindings: Mapping[str, JsonValue],
    ) -> dict[str, JsonValue]:
        """Values for the step's outputs found in the conversation (missing ones omitted)."""
        prompt = (
            f"{_context(skill, step, bindings)}\n\nConversation:\n{_transcript(conversation)}\n\n"
            "Fill in each field with the value the customer gave, or null if it is not stated."
        )
        values = self._fill(prompt, _output_schema(skill, step, untyped="string"), step, 200)
        return restore_identifiers(values, conversation, bindings)

    def decide(
        self,
        skill: Skill,
        step: Step,
        conversation: Sequence[Message],
        bindings: Mapping[str, JsonValue],
    ) -> dict[str, JsonValue]:
        """A DECIDE step's outputs, worked out from the known data and the conversation.

        Outputs that are not declared entities may take any JSON value.
        """
        prompt = (
            f"{_context(skill, step, bindings)}\n\nConversation:\n{_transcript(conversation)}\n\n"
            "Carry out the current step: determine each field from the known data and the "
            "conversation, following the step's instruction exactly. Use null for a field you "
            "cannot determine."
        )
        values = self._fill(prompt, _output_schema(skill, step, untyped=None), step, 400)
        return restore_identifiers(values, conversation, bindings)

    def _fill(
        self, prompt: str, schema: Mapping[str, JsonValue], step: Step, max_tokens: int
    ) -> dict[str, JsonValue]:
        answer = self._json(prompt, schema, max_tokens=max_tokens)
        if not isinstance(answer, dict):
            return {}
        return {k: v for k, v in answer.items() if k in step.outputs and v not in (None, "")}

    def question(
        self,
        skill: Skill,
        step: Step,
        conversation: Sequence[Message],
        bindings: Mapping[str, JsonValue],
    ) -> str:
        prompt = (
            f"{_context(skill, step, bindings)}\n\nConversation:\n{_transcript(conversation)}\n\n"
            "Write the single, polite question to send to the customer now. "
            "Output only the question."
        )
        text, _ = self._ask(prompt, max_tokens=150)
        return text

    def confirmation(
        self,
        skill: Skill,
        step: Step,
        conversation: Sequence[Message],
        bindings: Mapping[str, JsonValue],
        *,
        tool: ToolDef,
        effect: str,
    ) -> str:
        """The question asking the customer to explicitly approve an action with side effects."""
        prompt = (
            f"{_context(skill, step, bindings)}\n\nConversation:\n{_transcript(conversation)}\n\n"
            f"Before doing it ({tool.name}: {effect}), ask the customer to explicitly confirm. "
            "State exactly what will happen and ask for a yes or no. Output only the question."
        )
        text, _ = self._ask(prompt, max_tokens=150)
        return text

    def reply(
        self,
        skill: Skill,
        step: Step,
        conversation: Sequence[Message],
        bindings: Mapping[str, JsonValue],
        *,
        actions: Sequence[str] = (),
        failures: Sequence[str] = (),
    ) -> str:
        """``actions``: successful write-tool calls of this execution; ``failures``: failed calls.

        Both go into the prompt so the reply reports only what actually happened.
        """
        done = "\n".join(f"- {a}" for a in actions) if actions else "- none"
        failed = "\n".join(f"- {f}" for f in failures) if failures else "- none"
        prompt = (
            f"{_context(skill, step, bindings)}\n\nConversation:\n{_transcript(conversation)}\n\n"
            f"Changes actually made for the customer so far:\n{done}\n"
            f"Tool calls that failed:\n{failed}\n\n"
            "Write the message to send to the customer now, following the current step. If the "
            "step's instruction gives alternatives (if ... otherwise ...), follow the one that "
            "matches what actually happened above. Be concise and use only the known data. "
            "Never say that something was changed, cancelled, returned, exchanged, refunded or "
            "processed unless it is listed above as a change actually made. Output only the "
            "message."
        )
        text, _ = self._ask(prompt, max_tokens=400)
        return text

    def tool_arguments(
        self,
        skill: Skill,
        step: Step,
        tool: ToolDef,
        conversation: Sequence[Message],
        bindings: Mapping[str, JsonValue],
    ) -> dict[str, JsonValue]:
        """Arguments for ``tool``; parameters the model leaves out are filled from bindings of the
        same name (deterministic fallback)."""
        prompt = (
            f"{_context(skill, step, bindings)}\n\nConversation:\n{_transcript(conversation)}\n\n"
            f"Call the tool {tool.name} with the right arguments for this step."
        )
        _, arguments = self._ask(prompt, max_tokens=200, tools=[tool_spec(tool)])
        filled: dict[str, JsonValue] = dict(arguments or {})
        for parameter in tool.parameters:
            if filled.get(parameter.name) in (None, "") and parameter.name in bindings:
                filled[parameter.name] = bindings[parameter.name]
        allowed = {p.name for p in tool.parameters}
        chosen = restore_identifiers(
            {k: v for k, v in filled.items() if k in allowed}, conversation, bindings
        )
        descriptions: dict[str, str] = {p.name: p.description for p in tool.parameters}
        for name, value in chosen.items():
            if isinstance(value, str):
                chosen[name] = apply_example_format(value, descriptions[name])
            elif isinstance(value, list):
                chosen[name] = [
                    apply_example_format(v, descriptions[name]) if isinstance(v, str) else v
                    for v in value
                ]
        return chosen

    def requests(self, message: str, conversation: Sequence[Message]) -> list[str] | None:
        """The separate requests in ``message`` (``[]``: none, e.g. only thanks; ``None``: no
        usable answer)."""
        schema: dict[str, JsonValue] = {
            "type": "object",
            "properties": {"requests": {"type": "array", "items": {"type": "string"}}},
            "required": ["requests"],
            "additionalProperties": False,
        }
        prompt = (
            f"Conversation so far:\n{_transcript(conversation) or '(none)'}\n\n"
            f"Latest customer message: {message!r}\n\n"
            "List each separate request the customer makes in the latest message, as short "
            "self-contained sentences that keep the customer's details (order ids, items, "
            "preferences). Several items handled by the same kind of action (for example "
            "exchanging two items, or returning three items) are ONE request. If the message "
            "makes no request at all (it only thanks, agrees or says goodbye), return an empty "
            "list."
        )
        answer = self._json(prompt, schema, max_tokens=300)
        found = answer.get("requests") if isinstance(answer, dict) else None
        if not isinstance(found, list):
            return None
        return [r for r in found if isinstance(r, str)]

    def judge_with_evidence(self, statement: str, conversation: Sequence[Message]) -> bool | None:
        """Does the customer's own text show every part of ``statement``?

        Used for escalation rules, where a wrong "yes" hands the customer over. The model splits
        the statement into parts and quotes the customer for each; every quote is checked in code.
        True only if every part has a verified quote; ``None`` if the model cannot answer.
        """
        schema: dict[str, JsonValue] = {
            "type": "object",
            "properties": {
                "parts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "part": {"type": "string"},
                            "shown": {"type": "boolean"},
                            "quote": {"type": "string"},
                        },
                        "required": ["part", "shown", "quote"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["parts"],
            "additionalProperties": False,
        }
        prompt = (
            f"Conversation:\n{_transcript(conversation)}\n\n"
            f"Statement: {statement!r}\n"
            "Split the statement into its parts (each separate claim, e.g. who, what, how many "
            "times). For each part say whether the CUSTOMER's own words show it, quoting those "
            "exact words. A part about something that has not happened yet in the conversation "
            "is not shown."
        )
        answer = self._json(prompt, schema, max_tokens=400)
        parts = answer.get("parts") if isinstance(answer, dict) else None
        if not isinstance(parts, list) or not parts:
            return None
        for part in parts:
            if not isinstance(part, dict) or not isinstance(part.get("shown"), bool):
                return None
            quote = part.get("quote")
            if not part["shown"] or not isinstance(quote, str):
                return False
            if not quote_is_customers(quote, conversation):
                return False
        return True

    def judge(
        self,
        statement: str,
        conversation: Sequence[Message],
        bindings: Mapping[str, JsonValue] | None = None,
    ) -> bool | None:
        """Does ``statement`` hold for the conversation and known data (``None``: cannot say)?"""
        schema: dict[str, JsonValue] = {
            "type": "object",
            "properties": {"holds": {"type": "boolean"}},
            "required": ["holds"],
            "additionalProperties": False,
        }
        known = {k: v for k, v in (bindings or {}).items() if k != "ticket"}
        data = json.dumps(known, ensure_ascii=False, default=str) if known else "none"
        prompt = (
            f"Known data: {data}\n\nConversation:\n{_transcript(conversation)}\n\n"
            "Is the following statement true for this conversation and the known data? A "
            "statement of the form 'if X, then Y' is true when X does not apply.\n"
            f"Statement: {statement!r}"
        )
        answer = self._json(prompt, schema, max_tokens=30)
        holds = answer.get("holds") if isinstance(answer, dict) else None
        return holds if isinstance(holds, bool) else None

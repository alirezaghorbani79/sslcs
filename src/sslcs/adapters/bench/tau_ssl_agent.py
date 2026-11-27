"""τ-bench's own tool-calling agent (``llm_agent``) with the SSL skill library.

Same instructions, tools, model and model call as ``llm_agent``, with these options:

* **skills**: the system prompt ends with the skill catalog, and every skill is an extra tool,
  ``skill_<id>``, which this agent answers itself with the skill's procedure (``guide.py``);
* **enforcement**: tools the skills mark as needing confirmation do not reach the store until
  the customer has agreed to exactly that action; otherwise the call is turned back with the
  reason;
* **tool-call hygiene** (always on): identifiers are normalised to their documented form; calls
  with copied example ids, ungrounded ids, several ids in one field, or an item swapped for itself
  are turned back; a reply that reports a change no tool made is not sent;
* **no policy**: the store's written policy is withheld.

Empty model answers are retried by sampling.
"""

import importlib
import itertools
import json
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol

from sslcs.application.runtime.claims import (
    agrees,
    announces,
    asks_to_confirm,
    closes,
    unbacked,
)
from sslcs.application.runtime.confirmation import describe
from sslcs.application.runtime.guide import SkillGuide
from sslcs.application.runtime.hygiene import (
    merged,
    normalise,
    placeholders,
    tokens,
    unchanged,
    ungrounded,
)
from sslcs.domain.base import Frozen

GUIDED_AGENT: Final = "sslcs_guided_agent"
NO_POLICY: Final = "No written policy is available for this store."
EMPTY_RETRIES: Final = 2
"""Retries of an empty answer (no text, no tool call), which τ-bench would reject and count as a
failed trial."""
RETRY_TEMPERATURE: Final = 0.7
"""Greedy decoding repeats the empty answer; a retry samples instead."""
EMPTY_NOTE: Final = (
    "Your previous answer was empty. Now either write a message to the customer or call one tool."
)
SAFE_REPLY: Final = "Sorry, could you tell me once more what you would like me to do?"
"""Sent if the model still answers with nothing: the conversation goes on instead of crashing."""
PLACEHOLDER: Final = (
    "NOT EXECUTED: {values} in `{tool}` is the example from the tool's description, not a real "
    "id. Use the id from the customer's data (look it up if needed)."
)
UNGROUNDED: Final = (
    "NOT EXECUTED: {values} in `{tool}` did not come from the customer or from a tool result. "
    "Do not guess identifiers: ask the customer (for example for their email, or their name and "
    "zip code) or look it up first."
)
MERGED: Final = (
    "NOT EXECUTED: {values} in `{tool}` holds several ids. Call `{tool}` once for each order, "
    "with a single id in each field."
)
UNCHANGED: Final = (
    "NOT EXECUTED: `{tool}` would swap {values} for the very same item. The new item must be "
    "another variant of the same product: look up the product's variants and use the item id "
    "of the one the customer wants."
)
NOTE: Final = "[Note from the support system, not from the customer] "
"""Starts a note appended after the conversation for one model call. It is a user message because
Ollama moves every system message to the top, which would invalidate the prompt cache."""
UNBACKED: Final = (
    "Your reply was NOT sent. It tells the customer that a change is done ({kinds}), but no tool "
    "call in this conversation made it. If the customer agreed to it, call the tool now; if not, "
    "tell them exactly what you will do and ask for their yes. If the store already showed it as "
    "done, say so instead."
)
AGREED: Final = (
    "The customer has just said yes to your question. If they agreed to an account change you "
    "proposed, call its tool now instead of only replying."
)
ANNOUNCED: Final = (
    "Your reply was NOT sent: it says you will look something up, but you called no tool. Call "
    "the tool now (the customer is waiting for the result); do not only announce it."
)
PENDING: Final = (
    "Your reply was NOT sent: it closes the conversation, but these procedures you opened have "
    "no completed change yet: {items}. If the customer still wants one, continue with it "
    "(confirm the details, then call the tool); if they declined it or it cannot be done, tell "
    "them so clearly, then close."
)
NOT_YET: Final = "I have not made that change yet. Would you like me to go ahead with it now?"
"""Sent instead of a false report of a change when the model keeps writing it."""
OPENED: Final = (
    "Procedure `{skill}`, for you to follow. Opening it changed nothing in the store: carry out "
    "its steps with the store's tools.\n\n{text}"
)
REOPENED: Final = (
    "You already opened `{skill}`: the procedure is above in this conversation, and opening it "
    "again changes nothing. Do not open it again; continue with its next step (reply to the "
    "customer or call a store tool)."
)
"""A note, not an answer kept in the conversation. A second re-open in one turn withdraws the
skill tools for the rest of it, so re-opening cannot use up the turn's internal answers."""
MAX_INTERNAL: Final = 4
"""Answers the agent handles itself per turn (skills opened, calls turned back, replies not
sent) before the model must act."""
NOT_CONFIRMED: Final = (
    "NOT EXECUTED: `{tool}` changes the customer's account and the skill's rules require the "
    "customer's explicit yes to exactly this action first. Tell the customer exactly what you are "
    "about to do (which order, which items, which payment method) and ask them to confirm with "
    "yes or no. Call the tool only after they agree."
)
CONFIRM_QUESTION: Final = (
    "Before I go ahead, please confirm that you want me to do the following: {actions}. "
    "Shall I proceed? (yes/no)"
)


class Sink[T](Protocol):
    """Where the agent's analysis records go (a list, or a log written line by line)."""

    def append(self, item: T, /) -> None: ...


@dataclass(frozen=True)
class Enforcement:
    """The skills' logical layer enforced in code: these tools run only once the customer has
    agreed to exactly the action (``judge(action, agent_message, customer_reply)``)."""

    tools: frozenset[str]
    judge: Callable[[str, str, str], bool]


class EmptyReply(Frozen):
    """An empty model answer that was retried (analysis: how often, and with which prompt)."""

    conversation: str
    turn: int
    attempt: int
    prompt_chars: int
    messages: int
    """Messages in the history when the model answered with nothing."""
    raw: str = ""
    """What the model actually returned (its message and finish reason), to find the cause."""


class SkillEvent(Frozen):
    """The skill ranking for a customer message, or a skill the model opened (analysis)."""

    conversation: str
    turn: int
    event: Literal[
        "ranked",
        "opened",
        "reopened",
        "confirmed",
        "blocked",
        "placeholder",
        "ungrounded",
        "merged",
        "unchanged",
        "unbacked",
        "agreed",
        "announced",
        "pending",
    ]
    skills: tuple[str, ...]
    """``ranked``: the top three; ``opened`` / ``reopened``: the skill id the model asked for;
    ``confirmed`` / ``blocked``: the confirmation-required tool the model called; a turned-back
    call (``placeholder``, ``ungrounded``, ``merged``, ``unchanged``): its tool; ``unbacked``:
    the changes a reply reported as done; ``agreed``: the model was reminded of the customer's
    yes; ``announced``: to make the lookup it announced; ``pending``: of the opened skills whose
    change is not made, as it closed."""
    message: str = ""


def _raw(answer: Any) -> str:
    """The model's raw message and finish reason, as returned by the API."""
    raw: dict[str, Any] = getattr(answer, "raw_data", None) or {}
    choices: list[dict[str, Any]] = raw.get("choices") or []
    if not choices:
        return ""
    first = choices[0]
    text = json.dumps(
        {"finish_reason": first.get("finish_reason"), "message": first.get("message")},
        ensure_ascii=False,
        default=str,
    )
    return text[:1000]


def with_skills(system_prompt: str, skills: str) -> str:
    return f"{system_prompt}\n<skills>\n{skills}\n</skills>" if skills else system_prompt


def skill_tool(as_tool: Callable[[Callable[[], str]], Any], name: str, description: str) -> Any:
    """A τ-bench tool for one skill, without arguments, answered by this agent with the
    procedure. One tool per skill because with a generic ``open_skill(skill_id)`` small models
    call skill ids as tool names."""

    def procedure() -> str:
        return name  # answered by the agent itself, never executed

    procedure.__name__ = name
    procedure.__doc__ = description
    return as_tool(procedure)


def _kind(tool: Any) -> str | None:
    """The kind τ-bench marks a store tool with on its function (``ToolType``: "read",
    "write", ...)."""
    kind = getattr(getattr(tool, "_func", None), "__tool_type__", None)
    value = getattr(kind, "value", None)
    return value if isinstance(value, str) else None


def _refusal(
    tool: str,
    arguments: dict[str, Any],
    descriptions: dict[str, str],
    seen: set[str],
    lookups: str = "",
) -> tuple[Literal["placeholder", "ungrounded", "merged", "unchanged"], str] | None:
    """Why a call's identifiers are not real (the event and the notice for the model), if so.
    ``lookups`` names the store's lookup tools in the notice, so the model looks ids up instead
    of asking the customer for them."""

    def shown(values: list[tuple[str, str]]) -> str:
        return ", ".join(f"{name}={value!r}" for name, value in values)

    where = f" The store's lookup tools: {lookups}." if lookups else ""
    if copied := placeholders(arguments, descriptions):
        return "placeholder", PLACEHOLDER.format(tool=tool, values=shown(copied)) + where
    if several := merged(arguments, descriptions):
        return "merged", MERGED.format(tool=tool, values=shown(several))
    if invented := ungrounded(arguments, descriptions, seen):
        return "ungrounded", UNGROUNDED.format(tool=tool, values=shown(invented)) + where
    if same := unchanged(arguments):
        notice = UNCHANGED.format(tool=tool, values=", ".join(map(repr, same)))
        return "unchanged", notice + where
    return None


def register(
    guide: Callable[[], SkillGuide] | None,
    *,
    name: str = GUIDED_AGENT,
    policy: bool = True,
    events: Sink[SkillEvent] | None = None,
    empties: Sink[EmptyReply] | None = None,
    enforce: Enforcement | None = None,
) -> None:
    """Register the agent with τ-bench. ``guide`` builds the skill guide (once); ``None`` runs
    without skills. ``events`` collects rankings and opened skills, ``empties`` the retried empty
    answers."""
    llm_agent: Any = importlib.import_module("tau2.agent.llm_agent")
    message_types: Any = importlib.import_module("tau2.data_model.message")
    as_tool: Any = importlib.import_module("tau2.environment.tool").as_tool
    registry: Any = importlib.import_module("tau2.registry").registry
    base: Any = llm_agent.LLMAgent
    built: list[SkillGuide] = []
    event_log: Sink[SkillEvent] = events if events is not None else []
    empty_log: Sink[EmptyReply] = empties if empties is not None else []
    counter = itertools.count(1)  # thread-safe: conversations may run in parallel
    lock = threading.Lock()  # the guide (router, embedding model) is shared by all of them

    class GuidedAgent(base):
        def __init__(self, tools: Any, domain_policy: str, llm: str, llm_args: Any) -> None:
            text = domain_policy if policy else NO_POLICY
            base.__init__(self, tools=tools, domain_policy=text, llm=llm, llm_args=llm_args)
            with lock:
                if guide is not None and not built:
                    built.append(guide())
            self._guide = built[0] if guide is not None else None
            self._env_tools = list(tools)
            self._descriptions: dict[str, dict[str, str]] = {
                t.name: {
                    name: str(spec.get("description", ""))
                    for name, spec in t.openai_schema["function"]["parameters"]
                    .get("properties", {})
                    .items()
                }
                for t in tools
            }
            confirmed: frozenset[str] = enforce.tools if enforce is not None else frozenset()
            self._writes: frozenset[str] = (
                frozenset(str(t.name) for t in tools if _kind(t) == "write") | confirmed
            )
            self._lookups = ", ".join(str(t.name) for t in tools if _kind(t) == "read")
            if self._guide is not None:
                self.tools = [
                    *tools,
                    *(skill_tool(as_tool, n, d) for n, d in self._guide.tools()),
                ]
            self._conversation = f"guided-{next(counter)}"
            self._turn = 0
            self._internal: set[str] = set()
            """Ids of the tool calls this agent answered itself (skills opened, calls turned
            back): their answers are not tool results."""
            self._opened: dict[str, int] = {}
            """Skill id -> where in the conversation it was opened."""

        def _generate(self, state: Any, tools: Any, note: str | None, **overrides: Any) -> Any:
            tail = [message_types.UserMessage(role="user", content=NOTE + note)] if note else []
            return llm_agent.generate(
                model=self.llm,
                tools=tools,
                messages=state.system_messages + state.messages + tail,
                call_name="agent_response",
                **{**self.llm_args, **overrides},
            )

        def _call(self, state: Any, tools: Any, note: str | None = None) -> Any:
            """One model answer. An empty one is retried by sampling, then once more with a note
            that the answer was empty; if the model still says nothing, a short safe reply is sent
            instead of an empty message (which τ-bench rejects, failing the whole trial)."""
            answer = self._generate(state, tools, note)
            for attempt in range(1, EMPTY_RETRIES + 2):
                if answer.has_content() or answer.is_tool_call():
                    return answer
                empty_log.append(
                    EmptyReply(
                        conversation=self._conversation,
                        turn=self._turn,
                        attempt=attempt,
                        prompt_chars=sum(len(str(m.content)) for m in state.system_messages),
                        messages=len(state.messages),
                        raw=_raw(answer),
                    )
                )
                retry_note = note if attempt <= EMPTY_RETRIES else EMPTY_NOTE
                answer = self._generate(state, tools, retry_note, temperature=RETRY_TEMPERATURE)
            if answer.has_content() or answer.is_tool_call():
                return answer
            return message_types.AssistantMessage(role="assistant", content=SAFE_REPLY)

        def _generate_next_message(self, message: Any, state: Any) -> Any:
            if isinstance(message, message_types.UserMessage) and message.content:
                self._turn += 1
                self._show_catalog(str(message.content), state)
            if isinstance(message, message_types.MultiToolMessage):
                state.messages.extend(message.tool_messages)
            else:
                state.messages.append(message)
            note: str | None = None
            used: set[str] = set()
            tools = self.tools
            for _ in range(MAX_INTERNAL):
                answer = self._call(state, tools, note)
                note = None
                calls = list(answer.tool_calls or [])
                opens = [c for c in calls if self._skill_of(c.name) is not None]
                if opens and len(opens) == len(calls):
                    again = sorted({s for c in opens if (s := self._skill(c)) in self._opened})
                    new = [c for c in opens if self._skill(c) not in self._opened]
                    if new:
                        answer.tool_calls = new
                        self._open(answer, new, state)
                    if again:  # not kept: a note for the next call only
                        for skill_id in again:
                            self._log("reopened", skill_id)
                        note = REOPENED.format(skill="`, `".join(again))
                        if "reopened" in used:  # again in this turn: no more skills now
                            tools = self._env_tools
                        used.add("reopened")
                    continue
                if opens:  # opened and acted at once: keep the action
                    calls = [c for c in calls if self._skill_of(c.name) is None]
                    answer.tool_calls = calls
                refused = self._check(calls, state)
                if refused:
                    self._block(answer, calls, refused, state)
                    continue
                blocked = self._unconfirmed(calls, state)
                if blocked:
                    notices = {c.id: NOT_CONFIRMED.format(tool=c.name) for c in blocked}
                    self._block(answer, calls, notices, state)
                    continue
                note = self._unsent(answer, state, used)
                if note is None:
                    return answer
            return self._last_answer(state, note)

        def _last_answer(self, state: Any, note: str | None) -> Any:
            """Enough handled internally: the model now answers without skill tools, and what
            would still be turned back is replaced by a question to the customer."""
            answer = self._call(state, self._env_tools, note)
            calls = list(answer.tool_calls or [])
            if self._check(calls, state):
                return message_types.AssistantMessage(role="assistant", content=SAFE_REPLY)
            blocked = self._unconfirmed(calls, state)
            if blocked:  # still unconfirmed: ask the customer directly, with the exact action
                actions = "; ".join(describe(c.name, c.arguments or {}) for c in blocked)
                return message_types.AssistantMessage(
                    role="assistant", content=CONFIRM_QUESTION.format(actions=actions)
                )
            if self._unsent(answer, state, {"agreed", "announced", "pending"}) is not None:
                return message_types.AssistantMessage(role="assistant", content=NOT_YET)
            return answer

        def _open(self, answer: Any, opens: list[Any], state: Any) -> None:
            assert self._guide is not None
            state.messages.append(answer)
            for call in opens:
                skill_id = str(self._skill_of(call.name))
                if skill_id in self._opened:
                    self._log("reopened", skill_id)
                    content = REOPENED.format(skill=skill_id)
                else:
                    self._log("opened", skill_id)
                    self._opened[skill_id] = len(state.messages)
                    content = OPENED.format(skill=skill_id, text=self._guide.open(skill_id))
                self._internal.add(call.id)
                state.messages.append(
                    message_types.ToolMessage(
                        id=call.id, role="tool", content=content, requestor="assistant"
                    )
                )

        def _skill_of(self, tool: str) -> str | None:
            return self._guide.skill_of(tool) if self._guide is not None else None

        def _skill(self, call: Any) -> str:
            return str(self._skill_of(call.name))

        @staticmethod
        def _customer(state: Any) -> list[Any]:
            return [m for m in state.messages if isinstance(m, message_types.UserMessage)]

        def _results(self, state: Any) -> list[Any]:
            """The tool results from the store (not the agent's own answers)."""
            return [
                m
                for m in state.messages
                if isinstance(m, message_types.ToolMessage) and m.id not in self._internal
            ]

        def _changes(self, messages: list[Any]) -> list[str]:
            """The account-changing tools that succeeded in ``messages``."""
            names: dict[str, str] = {}
            for m in messages:
                if isinstance(m, message_types.AssistantMessage):
                    calls: list[Any] = list(m.tool_calls or [])
                    names.update((str(c.id), str(c.name)) for c in calls)
            return [
                names[m.id]
                for m in messages
                if isinstance(m, message_types.ToolMessage)
                and m.id not in self._internal
                and not m.error
                and names.get(m.id) in self._writes
            ]

        def _unsent(self, answer: Any, state: Any, used: set[str]) -> str | None:
            """Why a text reply should not go out yet: it reports a change no tool made; or, once
            per turn each (``used``), it ignores the customer's plain yes to a confirmation
            question, announces a lookup without calling it, or closes the conversation while an
            opened procedure's change is still not made."""
            if answer.tool_calls or not answer.has_content():
                return None
            text = str(answer.content)
            kinds = unbacked(text, self._changes(state.messages)) if self._writes else []
            if kinds:
                self._log("unbacked", ",".join(kinds))
                return UNBACKED.format(kinds=", ".join(kinds))
            if "agreed" not in used and self._ignored_yes(state):
                used.add("agreed")
                self._log("agreed", "")
                return AGREED
            if "announced" not in used and announces(text):
                used.add("announced")
                self._log("announced", "")
                return ANNOUNCED
            if "pending" not in used and closes(text) and (pending := self._pending(state)):
                used.add("pending")
                self._log("pending", ",".join(pending))
                items = "; ".join(f"`{s}` ({', '.join(t)})" for s, t in pending.items())
                return PENDING.format(items=items)
            return None

        def _ignored_yes(self, state: Any) -> bool:
            """The customer's latest message is a plain yes to the agent's confirmation question
            and no change has been made since."""
            said = [
                i
                for i, m in enumerate(state.messages)
                if isinstance(m, message_types.AssistantMessage) and m.has_content()
            ]
            if not said or not asks_to_confirm(str(state.messages[said[-1]].content)):
                return False
            after = state.messages[said[-1] + 1 :]
            replies = [m for m in after if isinstance(m, message_types.UserMessage) and m.content]
            return (
                len(replies) == 1 and agrees(str(replies[0].content)) and not self._changes(after)
            )

        def _pending(self, state: Any) -> dict[str, list[str]]:
            """The opened procedures whose account-changing tools have not succeeded since they
            were opened (skill id -> those tools): the requests still open."""
            if self._guide is None:
                return {}
            pending: dict[str, list[str]] = {}
            for skill_id, at in self._opened.items():
                tools = sorted(self._guide.tools_of(skill_id) & self._writes)
                if tools and not set(self._changes(state.messages[at:])) & set(tools):
                    pending[skill_id] = tools
            return pending

        def _unconfirmed(self, calls: list[Any], state: Any) -> list[Any]:
            """The calls of confirmation-required tools the customer has not agreed to."""
            if enforce is None:
                return []
            guarded = [c for c in calls if c.name in enforce.tools]
            if not guarded:
                return []
            said = [
                i
                for i, m in enumerate(state.messages)
                if isinstance(m, message_types.AssistantMessage) and m.has_content()
            ]
            replies = (
                [
                    m
                    for m in state.messages[said[-1] + 1 :]
                    if isinstance(m, message_types.UserMessage) and m.has_content()
                ]
                if said
                else []
            )
            unconfirmed: list[Any] = []
            for call in guarded:
                action = describe(call.name, call.arguments or {})
                ok = bool(replies) and enforce.judge(
                    action, str(state.messages[said[-1]].content), str(replies[0].content)
                )
                self._log("confirmed" if ok else "blocked", call.name)
                if not ok:
                    unconfirmed.append(call)
            return unconfirmed

        def _check(self, calls: list[Any], state: Any) -> dict[str, str]:
            """Put every identifier in its documented form; return a notice for each call whose
            identifiers are not real: a copied documented example, several ids in one field, an
            id nobody gave, or an item swapped for itself (that call is not run)."""
            seen: set[str] = set()
            for m in [*self._customer(state), *self._results(state)]:
                seen |= tokens(str(m.content or ""))
            notices: dict[str, str] = {}
            for call in calls:
                descriptions = self._descriptions.get(call.name)
                if descriptions is None:
                    continue
                call.arguments = normalise(call.arguments or {}, descriptions)
                found = _refusal(call.name, call.arguments, descriptions, seen, self._lookups)
                if found is not None:
                    event, notice = found
                    self._log(event, call.name)
                    notices[call.id] = notice
            return notices

        def _block(
            self, answer: Any, calls: list[Any], notices: dict[str, str], state: Any
        ) -> None:
            """Turn the answer back: the store never sees it; the model is told why."""
            state.messages.append(answer)
            for call in calls:
                notice = notices.get(
                    call.id,
                    "Not executed: it was sent together with an action that was turned back. "
                    "Call it again if it is still needed.",
                )
                self._internal.add(call.id)
                state.messages.append(
                    message_types.ToolMessage(
                        id=call.id, role="tool", content=notice, requestor="assistant"
                    )
                )

        def _log(self, event: Any, name: str) -> None:
            event_log.append(
                SkillEvent(
                    conversation=self._conversation, turn=self._turn, event=event, skills=(name,)
                )
            )

        def _show_catalog(self, text: str, state: Any) -> None:
            """The catalog in a fixed order (the system prompt stays the same all conversation,
            so the model server reuses the processed prompt); the ranking is only logged."""
            if self._guide is None:
                return
            with lock:
                ranked = self._guide.rank(text, self._conversation)
            prompt = with_skills(self.system_prompt, self._guide.catalog(self._guide.skill_ids))
            state.system_messages = [message_types.SystemMessage(role="system", content=prompt)]
            event_log.append(
                SkillEvent(
                    conversation=self._conversation,
                    turn=self._turn,
                    event="ranked",
                    skills=tuple(ranked[:3]),
                    message=text[:300],
                )
            )

    def factory(tools: Any, domain_policy: str, **kwargs: Any) -> Any:
        return GuidedAgent(tools, domain_policy, kwargs["llm"], kwargs.get("llm_args"))

    if registry.get_agent_factory(name) is None:
        registry.register_agent_factory(factory, name)

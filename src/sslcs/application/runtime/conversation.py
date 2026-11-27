"""A turn-based support agent over a skill library: one conversation, possibly many requests.

Each turn the agent receives a customer message or the result of its last tool call and answers
with exactly one action: a text to the customer or one tool call.

* A new request is routed to a skill and run as a session (``executor.start``) that sees the
  earlier conversation. When a skill finishes, an unconsumed customer reply is routed as the next
  request.
* With a request reader, a message holding several requests is split; parts that route to the same
  skill stay together. A message with no request gets a closing line.
* A skill already run ``max_runs_per_skill`` times is not restarted; the customer is handed over.
* An unmatched request gets one clarifying question, then a hand-over. A skill that escalates or
  fails also hands over: the hand-over tool call, then the hand-over message. After a hand-over
  every further message gets the hand-over message again.
"""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Final

from pydantic import JsonValue

from sslcs.application.routing import RouteResult, TicketRouter
from sslcs.application.runtime.executor import ExecutionResult, GraphExecutor
from sslcs.application.runtime.session import Ask, CallTool, Reply, Request, Say, Session
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.skill import Skill
from sslcs.domain.ticket import Ticket
from sslcs.domain.trace import Outcome
from sslcs.ports.llm import Message
from sslcs.ports.runtime import ToolResult

CLARIFY: Final = "Could you tell me a bit more about what you would like me to help you with?"
ANYTHING_ELSE: Final = "Is there anything else I can help you with?"
GLAD_TO_HELP: Final = "You're welcome! Is there anything else I can help you with?"
GOODBYE: Final = "Thank you for contacting us. Have a great day!"

type RequestReader = Callable[[str, Sequence[Message]], list[str] | None]
"""The separate requests in a customer message (given the conversation before it): ``[]`` if it
makes none (thanks, goodbye), ``None`` if the reader cannot tell."""


class Handoff(Frozen):
    """How the deployment hands a customer to a human."""

    tool: str
    """Tool to call first (e.g. ``transfer_to_human_agents``)."""
    summary_parameter: str = "summary"
    message: str
    """Message to send after the tool call."""


class AgentText(Frozen):
    text: str


class AgentToolCall(Frozen):
    tool: str
    arguments: dict[str, JsonValue]


type AgentAction = AgentText | AgentToolCall


class CustomerTurn(Frozen):
    text: str


class ToolTurn(Frozen):
    result: ToolResult


type Turn = CustomerTurn | ToolTurn


class AgentError(Frozen):
    """An exception raised inside the agent during a conversation."""

    conversation_id: str
    error: str
    traceback: str


class SkillRun(Frozen):
    """One request of the conversation and what became of it (for analysis)."""

    request: str
    route: RouteResult
    skill_id: str | None
    """``None``: no skill matched the request."""
    outcome: Outcome | None = None
    reason: str = ""


@dataclass
class ConversationState:
    conversation_id: str
    history: list[Message] = field(default_factory=list[Message])
    session: Session[ExecutionResult] | None = None
    pending: Request | None = None
    """What the session is waiting for (its last yielded request)."""
    outbox: deque[AgentAction] = field(default_factory=deque[AgentAction])
    """Actions owed before anything else (the hand-over message after the hand-over call)."""
    unrouted_in_a_row: int = 0
    runs: list[SkillRun] = field(default_factory=list[SkillRun])
    queued: deque[str] = field(default_factory=deque[str])
    """Further requests of an earlier message, served when the current skill finishes."""
    handed_over: bool = False
    """The customer was transferred to a human: the agent takes no further action."""


class ConversationAgent:
    def __init__(
        self,
        skills: list[Skill],
        router: TicketRouter,
        executor: GraphExecutor,
        *,
        route_threshold: float,
        handoff: Handoff,
        max_chained_requests: int = 10,
        max_runs_per_skill: int = 2,
        read_requests: RequestReader | None = None,
    ) -> None:
        self._skills: dict[str, Skill] = {s.skill_id: s for s in skills if s.is_active}
        unknown = set(router.unit_ids) - set(self._skills)
        if unknown:
            raise ValueError(f"router ranks units that are not active skills: {sorted(unknown)}")
        self._router = router
        self._executor = executor
        self._threshold = route_threshold
        self._handoff = handoff
        self._max_chained = max_chained_requests
        self._max_runs = max_runs_per_skill
        self._read_requests = read_requests

    def start(
        self, conversation_id: str, history: list[Message] | None = None
    ) -> ConversationState:
        """``history``: messages before the first customer turn (e.g. a fixed greeting)."""
        return ConversationState(conversation_id=conversation_id, history=list(history or []))

    def respond(self, state: ConversationState, turn: Turn) -> AgentAction:
        action = self._respond(state, turn)
        if isinstance(action, AgentText):
            state.history.append(Message.assistant(action.text))
        return action

    def _respond(self, state: ConversationState, turn: Turn) -> AgentAction:
        if state.outbox:  # e.g. the hand-over tool returned: now the hand-over message
            return state.outbox.popleft()
        match turn:
            case ToolTurn(result=result):
                if not isinstance(state.pending, CallTool) or state.session is None:
                    raise RuntimeError("a tool result arrived but no tool call is pending")
                return self._advance(state, result)
            case CustomerTurn(text=text):
                if isinstance(state.pending, CallTool):
                    raise RuntimeError("a customer message arrived while a tool call is pending")
                state.history.append(Message.user(text))
                if state.handed_over:  # a human takes it from here; the agent does not resume
                    return AgentText(text=self._handoff.message)
                if state.session is not None and isinstance(state.pending, Say | Ask):
                    return self._advance(state, text)
                return self._new_request(state, text, chained=0)

    def _route(self, state: ConversationState, text: str) -> RouteResult:
        if not text.strip():
            return RouteResult(ticket_id=TicketId(state.conversation_id), ranked=())
        (route,) = self._router.route(
            [Ticket(ticket_id=TicketId(state.conversation_id), text=text)]
        )
        return route

    def _read(self, state: ConversationState, text: str) -> list[str] | None:
        """The message's requests, grouped by the skill they route to (in order of appearance);
        ``[]`` for a message without a request; ``None`` to route the message as it is."""
        if self._read_requests is None:
            return None
        parts = self._read_requests(text, state.history[:-1])
        if parts is None:
            return None
        parts = [p.strip() for p in parts if p.strip()]
        if not parts:
            return []
        if len(parts) == 1:
            return None  # route the customer's own words, not the reader's paraphrase
        groups: dict[str, list[str]] = {}
        for part in parts:
            route = self._route(state, part)
            key = route.top.unit_id if route.top and route.routed(self._threshold) else part
            groups.setdefault(key, []).append(part)
        if len(groups) < 2:
            return None  # one request after all (e.g. two items of one exchange)
        return [" ".join(group) for group in groups.values()]

    def _closing(self, state: ConversationState) -> AgentAction:
        said = next((m.content for m in reversed(state.history) if m.role.value == "assistant"), "")
        return AgentText(text=GOODBYE if said in (GLAD_TO_HELP, GOODBYE) else GLAD_TO_HELP)

    def _new_request(
        self, state: ConversationState, text: str, *, chained: int, read: bool = True
    ) -> AgentAction:
        if read:
            requests = self._read(state, text)
            if requests == [] and not self._route(state, text).routed(self._threshold):
                return self._closing(state)  # a reader's "no request" alone is not trusted
            if requests == []:
                requests = None
            if requests is not None:
                text, *rest = requests
                state.queued.extend(rest)
        route = self._route(state, text)
        top = route.top
        if top is None or not route.routed(self._threshold):
            state.runs.append(SkillRun(request=text, route=route, skill_id=None))
            state.unrouted_in_a_row += 1
            if state.unrouted_in_a_row >= 2:
                return self._hand_over(state, f"no skill handles the request: {text}")
            return AgentText(text=CLARIFY)
        state.unrouted_in_a_row = 0
        skill = self._skills[top.unit_id]
        runs = sum(r.skill_id == skill.skill_id for r in state.runs)
        if runs >= self._max_runs:
            state.runs.append(SkillRun(request=text, route=route, skill_id=skill.skill_id))
            return self._hand_over(
                state, f"{skill.skill_id} already ran {runs} times in this conversation"
            )
        state.runs.append(SkillRun(request=text, route=route, skill_id=skill.skill_id))
        ticket = Ticket(ticket_id=TicketId(f"{state.conversation_id}-{len(state.runs)}"), text=text)
        state.session = self._executor.start(skill, ticket, history=state.history[:-1])
        state.pending = None
        return self._advance(state, None, chained=chained)

    def _advance(self, state: ConversationState, reply: Reply, *, chained: int = 0) -> AgentAction:
        session = state.session
        assert session is not None
        answered = state.pending
        try:
            request = next(session) if answered is None else session.send(reply)
        except StopIteration as finished:
            result: ExecutionResult = finished.value
            state.session = None
            state.pending = None
            run = state.runs[-1]
            state.runs[-1] = run.model_copy(
                update={"outcome": result.outcome, "reason": result.reason}
            )
            if result.outcome in (Outcome.ESCALATED, Outcome.FAILED):
                return self._hand_over(state, f"{run.skill_id}: {result.reason}")
            if state.queued and chained < self._max_chained:
                # the next request of an earlier message; the reply (if any) is in the history
                return self._new_request(
                    state, state.queued.popleft(), chained=chained + 1, read=False
                )
            if isinstance(answered, Say) and isinstance(reply, str) and chained < self._max_chained:
                # the customer's reply to the skill's last message is their next request
                return self._new_request(state, reply, chained=chained + 1)
            return AgentText(text=ANYTHING_ELSE)
        state.pending = request
        match request:
            case CallTool(tool=tool, arguments=arguments):
                return AgentToolCall(tool=tool, arguments=arguments)
            case Say(text=text):
                return AgentText(text=text)
            case Ask(question=question):
                return AgentText(text=question)

    def fail(self, state: ConversationState, summary: str) -> AgentAction:
        """End the conversation with a hand-over (used when the agent itself breaks)."""
        state.outbox.clear()
        return self._hand_over(state, summary)

    def _hand_over(self, state: ConversationState, summary: str) -> AgentAction:
        state.session = None
        state.pending = None
        state.queued.clear()
        state.handed_over = True
        state.outbox.append(AgentText(text=self._handoff.message))
        return AgentToolCall(
            tool=self._handoff.tool, arguments={self._handoff.summary_parameter: summary}
        )

"""τ-bench agent: ``ConversationAgent`` behind τ³-bench's turn-based agent interface.

Only message types are converted here; every decision is made by ``ConversationAgent``.
τ³-bench ships without type information, so its objects are handled as ``Any`` and converted at
once.

An exception inside the agent becomes a hand-over and is recorded as an ``AgentError``.
Otherwise τ³-bench would retry the task and drop it from its metrics as an infrastructure error.
"""

import itertools
import json
import traceback
from collections.abc import Callable
from typing import Any, Final

from pydantic import JsonValue

from sslcs.application.runtime.conversation import (
    AgentAction,
    AgentError,
    AgentText,
    AgentToolCall,
    ConversationAgent,
    ConversationState,
    CustomerTurn,
    Handoff,
    ToolTurn,
    Turn,
)
from sslcs.ports.llm import Message
from sslcs.ports.runtime import ToolResult

AGENT_NAME: Final = "sslcs_skills"

RETAIL_HANDOFF: Final = Handoff(
    tool="transfer_to_human_agents",
    message="YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON.",
)
"""The hand-over the retail policy prescribes: this tool call, then exactly this message."""


def _tau() -> Any:
    import importlib  # noqa: PLC0415

    return importlib.import_module("tau2.data_model.message")


def to_turn(message: Any) -> Turn:
    """Convert a τ-bench user or tool message to a ``Turn``."""
    kind = type(message).__name__
    if kind == "UserMessage":
        return CustomerTurn(text=str(message.content or ""))
    if kind == "MultiToolMessage":
        tool_messages = list(message.tool_messages)
        if len(tool_messages) != 1:
            raise ValueError(f"expected one tool result, got {len(tool_messages)}")
        message = tool_messages[0]
        kind = "ToolMessage"
    if kind == "ToolMessage":
        content = str(message.content or "")
        if message.error:
            return ToolTurn(result=ToolResult(ok=False, error=content))
        try:
            output: JsonValue = json.loads(content)
        except json.JSONDecodeError:
            output = content
        return ToolTurn(result=ToolResult(ok=True, output=output))
    raise TypeError(f"unexpected message type for the agent: {kind}")


def to_history(messages: list[Any] | None) -> list[Message]:
    """Text messages already in the conversation (τ-bench's fixed greeting)."""
    history: list[Message] = []
    for m in messages or []:
        kind = type(m).__name__
        if kind == "AssistantMessage" and m.content:
            history.append(Message.assistant(str(m.content)))
        elif kind == "UserMessage" and m.content:
            history.append(Message.user(str(m.content)))
    return history


_CONVERSATIONS = itertools.count(1)
_TOOL_CALLS = itertools.count(1)


class TauSkillAgent:
    """The agent logic; ``register`` wraps it in a subclass of τ-bench's ``HalfDuplexAgent``."""

    def __init__(self, conversation: ConversationAgent, errors: list[AgentError]) -> None:
        self.conversation = conversation
        self.errors = errors

    def get_init_state(self, message_history: list[Any] | None = None) -> ConversationState:
        return self.conversation.start(f"tau-{next(_CONVERSATIONS)}", to_history(message_history))

    def generate_next_message(self, message: Any, state: ConversationState) -> tuple[Any, Any]:
        try:
            action = self.conversation.respond(state, to_turn(message))
        except Exception as exc:
            self.errors.append(
                AgentError(
                    conversation_id=state.conversation_id,
                    error=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(),
                )
            )
            action = self.conversation.fail(state, f"agent error: {type(exc).__name__}")
        return to_assistant_message(action), state


def to_assistant_message(action: AgentAction) -> Any:
    tau = _tau()
    match action:
        case AgentText(text=text):
            return tau.AssistantMessage(role="assistant", content=text)
        case AgentToolCall(tool=tool, arguments=arguments):
            call = tau.ToolCall(
                id=f"call_{next(_TOOL_CALLS)}",
                name=tool,
                arguments=arguments,
                requestor="assistant",
            )
            return tau.AssistantMessage(role="assistant", content=None, tool_calls=[call])


def register(
    conversation: Callable[[], ConversationAgent],
    name: str = AGENT_NAME,
    errors: list[AgentError] | None = None,
) -> None:
    """Register the agent with τ-bench under ``name``; ``conversation`` builds it (once).
    ``errors`` collects exceptions raised inside the agent (one list for the whole run)."""
    collected = errors if errors is not None else []
    import importlib  # noqa: PLC0415

    base: Any = importlib.import_module("tau2.agent.base_agent").HalfDuplexAgent
    registry: Any = importlib.import_module("tau2.registry").registry
    built: list[ConversationAgent] = []

    class Agent(base):
        def __init__(self, tools: Any, domain_policy: str) -> None:
            base.__init__(self, tools=tools, domain_policy=domain_policy)
            if not built:
                built.append(conversation())
            self._inner = TauSkillAgent(built[0], collected)

        def get_init_state(self, message_history: Any = None) -> ConversationState:
            return self._inner.get_init_state(message_history)

        def generate_next_message(self, message: Any, state: ConversationState) -> Any:
            return self._inner.generate_next_message(message, state)

    def factory(tools: Any, domain_policy: str, **_: Any) -> Any:
        return Agent(tools, domain_policy)

    registry.register_agent_factory(factory, name)

"""A τ-bench simulated customer played by Claude (through the teacher backend).

Keeps τ-bench's customer prompt (system prompt and conversation) unchanged and only replaces the
model behind it, since small local models invent details and break role. Its cost is recorded
separately (``UserMessage.cost``).

Replies are not cached: repeated trials of a task must be independent conversations.
"""

import importlib
from collections.abc import Sequence
from typing import Any, Final

from pydantic import JsonValue

from sslcs.domain.base import Frozen
from sslcs.ports.llm import TeacherBackend, TeacherRequest

CUSTOMER_USER: Final = "claude_customer"
"""The name the customer is registered under in τ-bench."""

_SCHEMA: Final[dict[str, JsonValue]] = {
    "type": "object",
    "properties": {"message": {"type": "string"}},
    "required": ["message"],
    "additionalProperties": False,
}


class CustomerReply(Frozen):
    text: str
    cost_usd: float


def transcript(turns: Sequence[tuple[str, str]]) -> str:
    """τ-bench's role-flipped history as text: ``assistant`` turns are the customer's own."""
    speaker = {"assistant": "You (customer)", "user": "Agent"}
    return "\n".join(f"{speaker.get(role, role)}: {text}" for role, text in turns)


class ClaudeCustomer:
    def __init__(self, backend: TeacherBackend) -> None:
        self._backend = backend
        self.calls = 0
        self.cost_usd = 0.0

    def reply(self, system: str, turns: Sequence[tuple[str, str]]) -> CustomerReply:
        prompt = (
            f"Conversation so far:\n{transcript(turns) or '(the agent has not spoken yet)'}\n\n"
            "Write your next message to the agent, as the customer, following the guidelines "
            "and your scenario exactly. Put only that message in the field `message`."
        )
        request = TeacherRequest(task="tau_customer", system=system, prompt=prompt)
        completion = self._backend.complete(request, _SCHEMA)
        output = completion.output
        text = output.get("message") if isinstance(output, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"the customer model gave no message: {output!r}")
        cost = completion.usage.cost_usd or 0.0
        self.calls += 1
        self.cost_usd += cost
        return CustomerReply(text=text.strip(), cost_usd=cost)


def _turns(messages: Sequence[Any]) -> list[tuple[str, str]]:
    return [(str(m.role), str(m.content)) for m in messages if getattr(m, "content", None)]


def register(customer: ClaudeCustomer, name: str = CUSTOMER_USER) -> None:
    """Register the customer with τ-bench under ``name`` (once per process)."""
    simulator: Any = importlib.import_module("tau2.user.user_simulator").UserSimulator
    messages: Any = importlib.import_module("tau2.data_model.message")
    registry: Any = importlib.import_module("tau2.registry").registry

    class Customer(simulator):
        def _generate_next_message(self, message: Any, state: Any) -> Any:
            # same history bookkeeping as τ-bench's own simulator
            if isinstance(message, messages.MultiToolMessage):
                state.messages.extend(message.tool_messages)
            elif (
                isinstance(message, messages.ToolMessage)
                or message.has_content()
                or message.is_tool_call()
            ):
                state.messages.append(message)
            system = "\n\n".join(str(m.content) for m in state.system_messages)
            answer = customer.reply(system, _turns(state.flip_roles()))
            return messages.UserMessage(role="user", content=answer.text, cost=answer.cost_usd)

    if name not in registry.get_users():
        registry.register_user(Customer, name)

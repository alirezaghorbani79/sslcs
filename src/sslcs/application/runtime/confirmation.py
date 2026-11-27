"""Did the customer confirm exactly this action?

Before a tool marked ``SideEffect.requires_confirmation`` runs, this judge decides whether the
agent's last message contradicts the action and whether the customer's reply agreed to it. The
skill decides which tools are checked; a small constrained model call does the matching.
"""

import json
import re
from collections.abc import Mapping
from typing import Final

from pydantic import JsonValue

from sslcs.ports.llm import ChatModel, ChatOptions, Message

SCHEMA: Final[dict[str, JsonValue]] = {
    "type": "object",
    "properties": {"conflict": {"type": "boolean"}, "agreed": {"type": "boolean"}},
    "required": ["conflict", "agreed"],
    "additionalProperties": False,
}


def describe(tool: str, arguments: Mapping[str, JsonValue]) -> str:
    return f"{tool}({json.dumps(dict(arguments), ensure_ascii=False, sort_keys=True)})"


_PAYMENT_ID: Final = re.compile(r'"payment_method_id": "([a-z]+(?:_[a-z]+)*)_')
_ORDER_ID: Final = re.compile(r"#W\d{7}")
_KINDS: Final = {
    "credit_card": ("credit card", "card ending"),
    "paypal": ("paypal",),
    "gift_card": ("gift card", "gift-card", "giftcard"),
}


def conflicts(action: str, agent_message: str) -> list[str]:
    """Payment kinds or order numbers the message names differently from the action.

    Checked exactly because a small judge misses e.g. "PayPal" against a credit card.
    """
    found: list[str] = []
    text = agent_message.lower()
    payment = _PAYMENT_ID.search(action)
    if payment is not None and payment.group(1) in _KINDS:
        named = {kind for kind, words in _KINDS.items() if any(w in text for w in words)}
        if named and payment.group(1) not in named:
            found.append(
                f"the message names {sorted(named)}, the action pays by {payment.group(1)}"
            )
    orders_said = set(_ORDER_ID.findall(agent_message))
    orders_done = set(_ORDER_ID.findall(action))
    if orders_said and orders_done and not orders_done & orders_said:
        found.append(
            f"the message names {sorted(orders_said)}, the action is on {sorted(orders_done)}"
        )
    return found


class ConfirmationJudge:
    def __init__(self, chat: ChatModel, options: ChatOptions | None = None) -> None:
        self._chat = chat
        self._options = (options or ChatOptions()).model_copy(update={"max_tokens": 60})

    def __call__(self, action: str, agent_message: str, customer_reply: str) -> bool:
        """True only if nothing the agent said contradicts ``action`` and the customer agreed."""
        if conflicts(action, agent_message):
            return False
        prompt = (
            f"An agent is about to perform this action: {action}\n\n"
            f"The agent's last message to the customer:\n{agent_message}\n\n"
            f"The customer's reply:\n{customer_reply}\n\n"
            "conflict: does the agent's message name a DIFFERENT value for any detail of the "
            "action - another order number, other items, or another kind of payment method (for "
            "example PayPal or a gift card while the action uses a credit card)? Details the "
            "message does not mention are no conflict. agreed: did the customer clearly agree to "
            "what the agent proposed, without asking for any change or adding a condition?"
        )
        response = self._chat.chat(
            [Message.user(prompt)], response_schema=SCHEMA, options=self._options
        )
        try:
            answer: JsonValue = json.loads(response.content)
        except json.JSONDecodeError:
            return False
        if not isinstance(answer, dict):
            return False
        return answer.get("conflict") is False and answer.get("agreed") is True

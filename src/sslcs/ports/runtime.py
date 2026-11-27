"""Ports the executor acts through: the backend's tools and the customer."""

from typing import Protocol

from pydantic import JsonValue

from sslcs.domain.base import Frozen


class ToolResult(Frozen):
    ok: bool
    output: JsonValue = None
    error: str | None = None


class ToolRuntime(Protocol):
    """Executes backend tools (a benchmark environment, a company API, a test double)."""

    def call(self, tool: str, arguments: dict[str, JsonValue]) -> ToolResult: ...


class CustomerChannel(Protocol):
    """The conversation with the customer."""

    def send(self, message: str) -> None:
        """Deliver an agent message (an answer, a confirmation, a hand-over note)."""
        ...

    def ask(self, question: str) -> str | None:
        """Ask and wait for the reply; ``None`` if the customer cannot answer now.

        Single-message tickets have no live customer: the question is delivered and the ticket
        waits for the customer's next message.
        """
        ...

"""Simple runtime adapters: in-memory tools and customer channels.

Used for demos and tests, and as the single-message channel for ticket datasets without a live
customer. Benchmark environments (tau-bench) provide their own ``ToolRuntime`` and customer.
"""

from collections.abc import Callable, Mapping, Sequence

from pydantic import JsonValue

from sslcs.ports.runtime import ToolResult

type ToolHandler = Callable[[dict[str, JsonValue]], JsonValue]


class ToolError(Exception):
    """Raised by a tool handler to report a failed call (e.g. an unknown order)."""


class InMemoryTools:
    """``ToolRuntime`` backed by plain Python functions; records every call."""

    def __init__(self, handlers: Mapping[str, ToolHandler]) -> None:
        self._handlers = dict(handlers)
        self.calls: list[tuple[str, dict[str, JsonValue]]] = []

    def call(self, tool: str, arguments: dict[str, JsonValue]) -> ToolResult:
        self.calls.append((tool, dict(arguments)))
        handler = self._handlers.get(tool)
        if handler is None:
            return ToolResult(ok=False, error=f"unknown tool {tool!r}")
        try:
            return ToolResult(ok=True, output=handler(arguments))
        except ToolError as exc:
            return ToolResult(ok=False, error=str(exc))


class SingleMessageChannel:
    """A ticket without a live customer: messages are collected, questions end the session."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.questions: list[str] = []

    def send(self, message: str) -> None:
        self.sent.append(message)

    def ask(self, question: str) -> str | None:
        self.questions.append(question)
        return None


class ScriptedCustomer:
    """A customer who answers questions with prepared replies, in order."""

    def __init__(self, replies: Sequence[str]) -> None:
        self._replies = list(replies)
        self.sent: list[str] = []
        self.questions: list[str] = []

    def send(self, message: str) -> None:
        self.sent.append(message)

    def ask(self, question: str) -> str | None:
        self.questions.append(question)
        return self._replies.pop(0) if self._replies else None

"""Pause points of an execution: what the executor needs from the outside world.

The executor runs as a generator. Wherever it needs the customer or a backend tool it yields a
``Request`` and resumes with the ``Reply``:

* ``Say(text)``      - a message to the customer; reply: the customer's next message, or ``None``
                       if no reply arrives (a single-message ticket).
* ``Ask(question)``  - a question; reply: the customer's answer, or ``None`` if they cannot
                       answer now.
* ``CallTool(...)``  - a backend tool call; reply: its ``ToolResult``.

Blocking callers use ``drive`` with a ``CustomerChannel`` and a ``ToolRuntime``. Turn-based
callers (a benchmark that gives the agent one message per turn) keep the generator between turns
and send each reply as it arrives.
"""

from collections.abc import Generator

from pydantic import JsonValue

from sslcs.domain.base import Frozen
from sslcs.ports.runtime import CustomerChannel, ToolResult, ToolRuntime


class Say(Frozen):
    text: str


class Ask(Frozen):
    question: str


class CallTool(Frozen):
    tool: str
    arguments: dict[str, JsonValue]


type Request = Say | Ask | CallTool
type Reply = str | ToolResult | None
type Session[R] = Generator[Request, Reply, R]


def drive[R](session: Session[R], channel: CustomerChannel, tools: ToolRuntime) -> R:
    """Run ``session`` to completion, serving its requests from ``channel`` and ``tools``."""
    try:
        request = next(session)
        while True:
            reply: Reply
            match request:
                case Say(text=text):
                    channel.send(text)
                    reply = None
                case Ask(question=question):
                    reply = channel.ask(question)
                case CallTool(tool=tool, arguments=arguments):
                    reply = tools.call(tool, arguments)
            request = session.send(reply)
    except StopIteration as finished:
        result: R = finished.value
        return result


def expect_text(reply: Reply) -> str | None:
    """The customer's reply to ``Say`` / ``Ask`` (a tool result here is a protocol error)."""
    if isinstance(reply, ToolResult):
        raise TypeError("expected the customer's reply, got a tool result")
    return reply


def expect_tool_result(reply: Reply) -> ToolResult:
    if not isinstance(reply, ToolResult):
        raise TypeError(f"expected a tool result, got {type(reply).__name__}")
    return reply

"""Language-model ports.

* ``ChatModel``: the local executor model; multi-turn chat with tool calling and optional
  JSON-schema-constrained output.
* ``TeacherBackend``: the offline teacher; one prompt in, one schema-conforming JSON document out.
  Parsing, caching and budgeting live in ``sslcs.application.teacher.Teacher``.
"""

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Annotated, Literal, Protocol

from pydantic import Field, JsonValue

from sslcs.domain.base import Frozen

type JsonSchema = Mapping[str, JsonValue]
type ReasoningEffort = Literal["none", "low", "medium", "high"]


class LLMError(RuntimeError):
    """A language-model call failed."""


class LLMUnavailableError(LLMError):
    """The model server could not be reached."""


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ToolCall(Frozen):
    call_id: str
    name: str
    raw_arguments: str
    """Arguments exactly as the model produced them."""
    arguments: dict[str, JsonValue] | None
    """Parsed arguments, or ``None`` if the model produced invalid JSON / a non-object."""


class Message(Frozen):
    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    """For ``TOOL`` messages: the call this is the result of."""

    @classmethod
    def system(cls, content: str) -> "Message":
        return cls(role=Role.SYSTEM, content=content)

    @classmethod
    def user(cls, content: str) -> "Message":
        return cls(role=Role.USER, content=content)

    @classmethod
    def assistant(cls, content: str = "", tool_calls: tuple[ToolCall, ...] = ()) -> "Message":
        return cls(role=Role.ASSISTANT, content=content, tool_calls=tool_calls)

    @classmethod
    def tool_result(cls, call_id: str, content: str) -> "Message":
        return cls(role=Role.TOOL, content=content, tool_call_id=call_id)


class ToolSpec(Frozen):
    name: Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_\-]{0,63}$")]
    description: str
    parameters: dict[str, JsonValue]
    """JSON Schema of the arguments object."""


class Usage(Frozen):
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    """Reported cost, if the backend reports one (local models: ``None``)."""
    latency_s: float = 0.0

    def __add__(self, other: "Usage") -> "Usage":
        cost = (
            None
            if self.cost_usd is None and other.cost_usd is None
            else (self.cost_usd or 0.0) + (other.cost_usd or 0.0)
        )
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=cost,
            latency_s=self.latency_s + other.latency_s,
        )


class ChatOptions(Frozen):
    temperature: float = 0.0
    max_tokens: int | None = None
    seed: int | None = None
    reasoning_effort: ReasoningEffort | None = None
    """``"none"`` disables thinking on reasoning models (e.g. Qwen3); ``None`` = model default."""


class ChatResponse(Frozen):
    model: str
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    reasoning: str | None = None
    finish_reason: str | None = None
    usage: Usage = Usage()


class ChatModel(Protocol):
    @property
    def model_name(self) -> str: ...

    def chat(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        response_schema: JsonSchema | None = None,
        options: ChatOptions | None = None,
    ) -> ChatResponse: ...


class TeacherCallError(LLMError):
    """The teacher backend failed to produce any output (auth, timeout, crash, refusal)."""


class TeacherRequest(Frozen):
    task: Annotated[str, Field(min_length=1)]
    """Accounting label, e.g. ``induce_skill`` or ``repair_skill``."""
    system: str
    prompt: Annotated[str, Field(min_length=1)]


class TeacherCompletion(Frozen):
    model: str
    output: JsonValue
    """The JSON document produced for the requested schema (not yet validated)."""
    usage: Usage


class TeacherBackend(Protocol):
    @property
    def model_name(self) -> str: ...

    def complete(self, request: TeacherRequest, schema: JsonSchema) -> TeacherCompletion: ...

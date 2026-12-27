from collections.abc import Sequence

import pytest

from sslcs.adapters.llm.chat_teacher import ChatTeacher
from sslcs.ports.llm import (
    ChatOptions,
    ChatResponse,
    JsonSchema,
    LLMError,
    Message,
    TeacherCallError,
    TeacherRequest,
    ToolSpec,
    Usage,
)

SCHEMA: JsonSchema = {"type": "object", "properties": {"path": {"type": "string"}}}


class FakeChat:
    """Replies with fixed content, or fails, and records what it was sent."""

    def __init__(self, content: str = "", error: LLMError | None = None) -> None:
        self.content = content
        self.error = error
        self.calls: list[tuple[Sequence[Message], JsonSchema | None, ChatOptions | None]] = []

    @property
    def model_name(self) -> str:
        return "qwen3:8b"

    def chat(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        response_schema: JsonSchema | None = None,
        options: ChatOptions | None = None,
    ) -> ChatResponse:
        self.calls.append((messages, response_schema, options))
        if self.error is not None:
            raise self.error
        usage = Usage(input_tokens=9, output_tokens=2, latency_s=0.5)
        return ChatResponse(model="qwen3:8b", content=self.content, usage=usage)


def test_sends_system_and_prompt_with_the_schema() -> None:
    chat = FakeChat('{"path": "P1.2"}')
    options = ChatOptions(reasoning_effort="none")
    teacher = ChatTeacher(chat, options)
    completion = teacher.complete(TeacherRequest(task="t", system="sys", prompt="hi"), SCHEMA)
    assert teacher.model_name == "qwen3:8b"
    assert completion.output == {"path": "P1.2"}
    assert completion.model == "qwen3:8b"
    assert completion.usage.input_tokens == 9
    messages, schema, sent = chat.calls[0]
    assert [m.content for m in messages] == ["sys", "hi"]
    assert schema == SCHEMA
    assert sent == options


def test_no_system_message_when_empty() -> None:
    chat = FakeChat("{}")
    ChatTeacher(chat).complete(TeacherRequest(task="t", system="", prompt="hi"), SCHEMA)
    assert [m.content for m in chat.calls[0][0]] == ["hi"]


def test_a_reply_that_is_not_json_is_returned_as_none() -> None:
    teacher = ChatTeacher(FakeChat("I choose P1.2"))
    completion = teacher.complete(TeacherRequest(task="t", system="", prompt="hi"), SCHEMA)
    assert completion.output is None


def test_a_failed_call_is_a_teacher_call_error() -> None:
    teacher = ChatTeacher(FakeChat(error=LLMError("server down")))
    with pytest.raises(TeacherCallError, match="server down"):
        teacher.complete(TeacherRequest(task="t", system="", prompt="hi"), SCHEMA)

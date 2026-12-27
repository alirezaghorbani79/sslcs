"""``TeacherBackend`` over any ``ChatModel``, so a local model can answer teacher-style requests.

Used to run the one-path reader with a model outside the Claude family (Qwen3-8B served by
Ollama). The schema is passed as a structured-output constraint and the reply parsed as JSON; a
reply that is not JSON comes back as ``None``, which the ``Teacher`` rejects as invalid output.
"""

import json

from pydantic import JsonValue

from sslcs.ports.llm import (
    ChatModel,
    ChatOptions,
    JsonSchema,
    LLMError,
    Message,
    TeacherCallError,
    TeacherCompletion,
    TeacherRequest,
)


class ChatTeacher:
    def __init__(self, chat: ChatModel, options: ChatOptions | None = None) -> None:
        self._chat = chat
        self._options = options or ChatOptions()

    @property
    def model_name(self) -> str:
        return self._chat.model_name

    def complete(self, request: TeacherRequest, schema: JsonSchema) -> TeacherCompletion:
        messages = [Message.user(request.prompt)]
        if request.system:
            messages.insert(0, Message.system(request.system))
        try:
            response = self._chat.chat(messages, response_schema=schema, options=self._options)
        except LLMError as exc:
            raise TeacherCallError(str(exc)) from exc
        output: JsonValue
        try:
            output = json.loads(response.content)
        except json.JSONDecodeError:
            output = None
        return TeacherCompletion(
            model=response.model or self.model_name, output=output, usage=response.usage
        )

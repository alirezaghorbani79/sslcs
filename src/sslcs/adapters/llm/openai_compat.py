"""``ChatModel`` for any server speaking the OpenAI chat-completions protocol.

Works with Ollama (``http://localhost:11434/v1``) and vLLM. Talks HTTP directly so that
server-specific extensions (``reasoning_effort="none"`` to switch off Qwen3 thinking) need no SDK
support.
"""

import json
import re
import time
from collections.abc import Sequence
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from sslcs.ports.llm import (
    ChatOptions,
    ChatResponse,
    JsonSchema,
    LLMError,
    LLMUnavailableError,
    Message,
    Role,
    ToolCall,
    ToolSpec,
    Usage,
)

_THINK: Final = re.compile(r"<think>(.*?)</think>\s*", re.DOTALL)


class _Wire(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _WireFunction(_Wire):
    name: str
    arguments: str | dict[str, JsonValue] = "{}"


class _WireToolCall(_Wire):
    id: str | None = None
    function: _WireFunction


class _WireMessage(_Wire):
    content: str | None = None
    tool_calls: list[_WireToolCall] | None = None
    reasoning: str | None = None
    reasoning_content: str | None = None


class _WireChoice(_Wire):
    message: _WireMessage
    finish_reason: str | None = None


class _WireUsage(_Wire):
    prompt_tokens: int = 0
    completion_tokens: int = 0


class _WireResponse(_Wire):
    model: str
    choices: list[_WireChoice]
    usage: _WireUsage | None = None


def _message_to_wire(message: Message) -> dict[str, JsonValue]:
    wire: dict[str, JsonValue] = {"role": message.role.value, "content": message.content}
    if message.role is Role.ASSISTANT and message.tool_calls:
        wire["tool_calls"] = [
            {
                "id": call.call_id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.raw_arguments},
            }
            for call in message.tool_calls
        ]
    if message.role is Role.TOOL:
        wire["tool_call_id"] = message.tool_call_id
    return wire


def _tool_to_wire(tool: ToolSpec) -> dict[str, JsonValue]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def _parse_tool_call(index: int, wire: _WireToolCall) -> ToolCall:
    raw = wire.function.arguments
    if isinstance(raw, dict):
        return ToolCall(
            call_id=wire.id or f"call_{index}",
            name=wire.function.name,
            raw_arguments=json.dumps(raw),
            arguments=raw,
        )
    try:
        parsed: JsonValue = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        parsed = None
    return ToolCall(
        call_id=wire.id or f"call_{index}",
        name=wire.function.name,
        raw_arguments=raw,
        arguments=parsed if isinstance(parsed, dict) else None,
    )


def _split_thinking(content: str, reasoning: str | None) -> tuple[str, str | None]:
    """Move inline ``<think>`` blocks (some servers leave them in the content) to ``reasoning``."""
    inline = [m.strip() for m in _THINK.findall(content)]
    if not inline:
        return content, reasoning
    return _THINK.sub("", content).strip(), "\n".join(filter(None, [reasoning, *inline]))


class OpenAICompatChat:
    def __init__(
        self,
        model: str,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout_s: float = 300.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(timeout=timeout_s)
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = headers

    @property
    def model_name(self) -> str:
        return self._model

    def chat(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        response_schema: JsonSchema | None = None,
        options: ChatOptions | None = None,
    ) -> ChatResponse:
        body = self._request_body(messages, tools, response_schema, options or ChatOptions())
        started = time.perf_counter()
        try:
            response = self._client.post(self._url, json=body, headers=self._headers)
        except httpx.ConnectError as exc:
            raise LLMUnavailableError(f"cannot reach model server at {self._url}: {exc}") from exc
        except httpx.TimeoutException as exc:
            raise LLMError(f"{self._model} timed out") from exc
        latency = time.perf_counter() - started
        if response.status_code >= 400:
            raise LLMError(
                f"{self._model} returned HTTP {response.status_code}: {response.text[:500]}"
            )
        return self._parse(response, latency)

    def _request_body(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_schema: JsonSchema | None,
        options: ChatOptions,
    ) -> dict[str, JsonValue]:
        body: dict[str, JsonValue] = {
            "model": self._model,
            "messages": [_message_to_wire(m) for m in messages],
            "temperature": options.temperature,
            "stream": False,
        }
        if tools:
            body["tools"] = [_tool_to_wire(t) for t in tools]
        if response_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": dict(response_schema), "strict": True},
            }
        if options.max_tokens is not None:
            body["max_tokens"] = options.max_tokens
        if options.seed is not None:
            body["seed"] = options.seed
        if options.reasoning_effort is not None:
            body["reasoning_effort"] = options.reasoning_effort
        return body

    def _parse(self, response: httpx.Response, latency: float) -> ChatResponse:
        try:
            wire = _WireResponse.model_validate(response.json())
        except (ValueError, ValidationError) as exc:
            raise LLMError(
                f"unexpected response from {self._model}: {response.text[:500]}"
            ) from exc
        if not wire.choices:
            raise LLMError(f"{self._model} returned no choices")
        choice = wire.choices[0]
        content, reasoning = _split_thinking(
            choice.message.content or "",
            choice.message.reasoning or choice.message.reasoning_content,
        )
        usage = wire.usage or _WireUsage()
        return ChatResponse(
            model=wire.model,
            content=content,
            tool_calls=tuple(
                _parse_tool_call(i, call) for i, call in enumerate(choice.message.tool_calls or [])
            ),
            reasoning=reasoning,
            finish_reason=choice.finish_reason,
            usage=Usage(
                input_tokens=usage.prompt_tokens,
                output_tokens=usage.completion_tokens,
                latency_s=latency,
            ),
        )

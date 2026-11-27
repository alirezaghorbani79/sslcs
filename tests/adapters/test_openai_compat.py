import json
from typing import Any

import httpx
import pytest

from sslcs.adapters.llm.openai_compat import OpenAICompatChat
from sslcs.ports.llm import ChatOptions, LLMError, LLMUnavailableError, Message, ToolCall, ToolSpec

TOOL = ToolSpec(name="get_order", description="Fetch an order.", parameters={"type": "object"})


def _completion(message: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "model": "qwen3:8b",
        "choices": [{"message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        **extra,
    }


class Server:
    """Records requests and replies with a canned response."""

    def __init__(self, reply: httpx.Response) -> None:
        self.reply = reply
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.reply

    def body(self) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self.requests[-1].content)
        return data


def _chat(server: Server, api_key: str | None = None) -> OpenAICompatChat:
    client = httpx.Client(transport=httpx.MockTransport(server))
    return OpenAICompatChat("qwen3:8b", "http://llm.local/v1/", api_key=api_key, client=client)


def test_plain_reply() -> None:
    server = Server(httpx.Response(200, json=_completion({"content": "hello"})))
    response = _chat(server).chat([Message.user("hi")])
    assert response.content == "hello"
    assert response.tool_calls == ()
    assert response.model == "qwen3:8b"
    assert response.finish_reason == "stop"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (12, 3)
    assert response.usage.cost_usd is None
    assert str(server.requests[0].url) == "http://llm.local/v1/chat/completions"
    assert server.body() == {
        "model": "qwen3:8b",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.0,
        "stream": False,
    }


def test_request_options_and_auth() -> None:
    server = Server(httpx.Response(200, json=_completion({"content": "{}"})))
    options = ChatOptions(temperature=0.7, max_tokens=64, seed=3, reasoning_effort="none")
    schema = {"type": "object"}
    _chat(server, api_key="secret").chat(
        [Message.user("x")], tools=[TOOL], response_schema=schema, options=options
    )
    body = server.body()
    assert body["temperature"] == 0.7
    assert (body["max_tokens"], body["seed"], body["reasoning_effort"]) == (64, 3, "none")
    assert body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_order",
                "description": "Fetch an order.",
                "parameters": {"type": "object"},
            },
        }
    ]
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "output", "schema": schema, "strict": True},
    }
    assert server.requests[0].headers["Authorization"] == "Bearer secret"


def test_conversation_with_tool_results_is_serialized() -> None:
    server = Server(httpx.Response(200, json=_completion({"content": "done"})))
    call = ToolCall(
        call_id="c1",
        name="get_order",
        raw_arguments='{"order_id":"7"}',
        arguments={"order_id": "7"},
    )
    _chat(server).chat(
        [
            Message.system("sys"),
            Message.user("where is 7"),
            Message.assistant(tool_calls=(call,)),
            Message.tool_result("c1", '{"status":"shipped"}'),
        ]
    )
    messages = server.body()["messages"]
    assert messages[2] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "get_order", "arguments": '{"order_id":"7"}'},
            }
        ],
    }
    assert messages[3] == {"role": "tool", "content": '{"status":"shipped"}', "tool_call_id": "c1"}


def test_tool_calls_are_parsed() -> None:
    message = {
        "content": None,
        "tool_calls": [
            {"id": "call_a", "function": {"name": "get_order", "arguments": '{"order_id": "7"}'}},
            {"function": {"name": "get_order", "arguments": {"order_id": "8"}}},
            {"id": "call_c", "function": {"name": "get_order", "arguments": "not json"}},
            {"id": "call_d", "function": {"name": "get_order", "arguments": "[1, 2]"}},
            {"id": "call_e", "function": {"name": "noop", "arguments": ""}},
        ],
    }
    server = Server(httpx.Response(200, json=_completion(message)))
    calls = _chat(server).chat([Message.user("x")], tools=[TOOL]).tool_calls
    assert [(c.call_id, c.arguments) for c in calls] == [
        ("call_a", {"order_id": "7"}),
        ("call_1", {"order_id": "8"}),
        ("call_c", None),
        ("call_d", None),
        ("call_e", {}),
    ]
    assert calls[1].raw_arguments == '{"order_id": "8"}'
    assert calls[2].raw_arguments == "not json"


def test_reasoning_field_and_inline_think_blocks() -> None:
    server = Server(httpx.Response(200, json=_completion({"content": "ok", "reasoning": "hmm"})))
    assert _chat(server).chat([Message.user("x")]).reasoning == "hmm"
    inline = {"content": "<think>\nplan\n</think>\n\nanswer", "reasoning_content": "pre"}
    server = Server(httpx.Response(200, json=_completion(inline)))
    response = _chat(server).chat([Message.user("x")])
    assert response.content == "answer"
    assert response.reasoning == "pre\nplan"


def test_missing_usage_defaults_to_zero() -> None:
    payload = _completion({"content": "x"})
    del payload["usage"]
    response = _chat(Server(httpx.Response(200, json=payload))).chat([Message.user("x")])
    assert response.usage.input_tokens == 0


@pytest.mark.parametrize(
    ("reply", "match"),
    [
        (httpx.Response(500, text="boom"), "HTTP 500: boom"),
        (httpx.Response(200, text="not json"), "unexpected response"),
        (httpx.Response(200, json={"model": "m"}), "unexpected response"),
        (httpx.Response(200, json={"model": "m", "choices": []}), "no choices"),
    ],
)
def test_server_errors(reply: httpx.Response, match: str) -> None:
    with pytest.raises(LLMError, match=match):
        _chat(Server(reply)).chat([Message.user("x")])


def _raising(exc: Exception) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_connection_refused_is_unavailable() -> None:
    chat = OpenAICompatChat("m", "http://llm.local/v1", client=_raising(httpx.ConnectError("no")))
    with pytest.raises(LLMUnavailableError, match="cannot reach"):
        chat.chat([Message.user("x")])


def test_timeout() -> None:
    chat = OpenAICompatChat("m", "http://llm.local/v1", client=_raising(httpx.ReadTimeout("slow")))
    with pytest.raises(LLMError, match="timed out"):
        chat.chat([Message.user("x")])


def test_model_name() -> None:
    assert OpenAICompatChat("qwen3:8b", "http://x/v1").model_name == "qwen3:8b"

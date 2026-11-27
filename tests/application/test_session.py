"""The executor as a pausable session (turn-based use, e.g. a benchmark adapter)."""

import pytest

from sslcs.adapters.runtime import ScriptedCustomer, SingleMessageChannel
from sslcs.application.runtime.actor import StepActor
from sslcs.application.runtime.executor import ExecutionResult, GraphExecutor
from sslcs.application.runtime.session import (
    Ask,
    CallTool,
    Reply,
    Request,
    Say,
    Session,
    drive,
    expect_text,
    expect_tool_result,
)
from sslcs.domain.trace import Outcome
from sslcs.ports.llm import ChatOptions
from sslcs.ports.runtime import ToolResult
from tests.application.test_runtime import (
    CATALOG,
    REFUND,
    ScriptChat,
    make_executor,
    make_ticket,
    make_tools,
)

CONFIRM = "Shall I refund order 7? (yes/no)"
FINAL = "[reply] Confirm the refund, quoting the refund id and the expected 5-7 business days."


def _play(
    session: Session[ExecutionResult], answers: dict[str, str | None]
) -> tuple[list[Request], ExecutionResult]:
    """Drive ``session`` by hand: tools from the in-memory backend, customer text by request."""
    tools = make_tools()
    seen: list[Request] = []
    try:
        request = next(session)
        while True:
            seen.append(request)
            reply: Reply
            match request:
                case CallTool(tool=tool, arguments=arguments):
                    reply = tools.call(tool, arguments)
                case Ask(question=question):
                    reply = answers.get(question)
                case Say(text=text):
                    reply = answers.get(text)
            request = session.send(reply)
    except StopIteration as finished:
        return seen, finished.value


def test_start_yields_every_external_need_in_order() -> None:
    session = make_executor(make_tools()).start(REFUND, make_ticket("please refund order 7"))
    seen, result = _play(session, {CONFIRM: "yes, go ahead"})
    assert seen == [
        CallTool(tool="get_order", arguments={"order_id": "7"}),
        Ask(question=CONFIRM),
        CallTool(tool="refund_api", arguments={"order_id": "7"}),
        Say(text=FINAL),
    ]
    assert result.outcome is Outcome.RESOLVED


def test_nothing_runs_before_the_first_request_is_pulled() -> None:
    chat = ScriptChat()
    executor = GraphExecutor(StepActor(chat, ChatOptions()), None, CATALOG)
    session = executor.start(REFUND, make_ticket("please refund order 7"))
    assert chat.prompts == []
    assert isinstance(next(session), CallTool)
    assert chat.prompts  # the model was asked to extract the order first


def test_driving_by_hand_equals_run() -> None:
    by_hand = _play(
        make_executor(make_tools()).start(REFUND, make_ticket("please refund order 7")),
        {CONFIRM: "yes, go ahead"},
    )[1]
    blocking = make_executor(make_tools()).run(
        REFUND, make_ticket("please refund order 7"), ScriptedCustomer(["yes, go ahead"])
    )
    assert by_hand == blocking


def test_a_reply_to_a_message_is_heard_and_checked_by_policy() -> None:
    """Turn-based: after the final answer the customer speaks again; policy sees it."""
    session = make_executor(make_tools()).start(REFUND, make_ticket("please refund order 7"))
    _, result = _play(session, {CONFIRM: "yes, go ahead", FINAL: "my lawyer will hear of this"})
    assert result.outcome is Outcome.ESCALATED
    assert result.queue == "legal"
    # without a reply (a single-message ticket) the same run resolves
    plain = make_executor(make_tools()).run(
        REFUND, make_ticket("please refund order 7"), ScriptedCustomer(["yes, go ahead"])
    )
    assert plain.outcome is Outcome.RESOLVED


def test_an_unanswered_question_ends_the_session_awaiting_the_customer() -> None:
    session = make_executor(make_tools()).start(REFUND, make_ticket("I want my money back"))
    seen, result = _play(session, {})
    assert seen == [Ask(question="Which order is it?")]
    assert result.outcome is Outcome.AWAITING_CUSTOMER


def test_run_needs_a_tool_runtime() -> None:
    executor = GraphExecutor(StepActor(ScriptChat(), ChatOptions()), None, CATALOG)
    with pytest.raises(ValueError, match="no tool runtime"):
        executor.run(REFUND, make_ticket("refund order 7"), SingleMessageChannel())


def test_replies_of_the_wrong_kind_are_protocol_errors() -> None:
    assert expect_text("hi") == "hi"
    assert expect_text(None) is None
    with pytest.raises(TypeError, match="customer's reply"):
        expect_text(ToolResult(ok=True))
    result = ToolResult(ok=True, output=1)
    assert expect_tool_result(result) is result
    with pytest.raises(TypeError, match="expected a tool result, got str"):
        expect_tool_result("text")
    session = make_executor(make_tools()).start(REFUND, make_ticket("please refund order 7"))
    assert isinstance(next(session), CallTool)
    with pytest.raises(TypeError, match="expected a tool result, got NoneType"):
        session.send(None)


def test_drive_serves_requests_from_channel_and_tools() -> None:
    tools = make_tools()
    customer = ScriptedCustomer(["yes, go ahead"])
    session = make_executor(tools).start(REFUND, make_ticket("please refund order 7"))
    result = drive(session, customer, tools)
    assert result.outcome is Outcome.RESOLVED
    assert customer.questions == [CONFIRM]
    assert customer.sent == [FINAL]
    assert [name for name, _ in tools.calls] == ["get_order", "refund_api"]

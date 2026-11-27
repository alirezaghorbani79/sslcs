import pytest
from pydantic import ValidationError

from sslcs.ports.llm import Message, Role, TeacherRequest, ToolCall, ToolSpec, Usage


def test_message_constructors() -> None:
    call = ToolCall(call_id="c1", name="get_order", raw_arguments="{}", arguments={})
    assert Message.system("s").role is Role.SYSTEM
    assert Message.user("u").content == "u"
    assert Message.assistant(tool_calls=(call,)).tool_calls == (call,)
    tool = Message.tool_result("c1", "result")
    assert (tool.role, tool.tool_call_id, tool.content) == (Role.TOOL, "c1", "result")


def test_usage_addition() -> None:
    a = Usage(input_tokens=1, output_tokens=2, cost_usd=0.5, latency_s=1.0)
    b = Usage(input_tokens=3, output_tokens=4, latency_s=0.5)
    total = a + b
    assert (total.input_tokens, total.output_tokens, total.latency_s) == (4, 6, 1.5)
    assert total.cost_usd == 0.5
    assert (Usage() + Usage()).cost_usd is None


def test_tool_spec_name_is_validated() -> None:
    with pytest.raises(ValidationError):
        ToolSpec(name="bad name", description="", parameters={})


def test_teacher_request_requires_task_and_prompt() -> None:
    with pytest.raises(ValidationError):
        TeacherRequest(task="", system="", prompt="p")
    with pytest.raises(ValidationError):
        TeacherRequest(task="t", system="", prompt="")

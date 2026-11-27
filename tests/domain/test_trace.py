import pytest
from pydantic import ValidationError

from sslcs.domain.ids import QueueName, RuleId, SceneId, StepId, ToolName, VarName
from sslcs.domain.trace import (
    BindingSet,
    ExecutionFinishedError,
    ExecutionState,
    Finished,
    MessageSent,
    Outcome,
    PolicyFired,
    Position,
    StepEntered,
    ToolInvoked,
)
from tests.helpers import example_skill


def _start() -> ExecutionState:
    return ExecutionState.start(example_skill("request_refund"), {"ticket": "refund order 7"})


def test_start_at_entry_with_initial_bindings() -> None:
    state = _start()
    assert state.position == Position(
        scene_id=SceneId("S_ACQUIRE"), step_id=StepId("extract_order")
    )
    assert state.bindings == {"ticket": "refund order 7"}
    assert state.steps_taken == 1
    assert state.skill_version == 1
    assert not state.finished
    assert [type(e) for e in state.trace] == [BindingSet, StepEntered]


def test_bind_returns_new_state() -> None:
    state = _start()
    bound = state.bind(VarName("order_id"), "7")
    assert bound.bindings["order_id"] == "7"
    assert "order_id" not in state.bindings
    assert bound.trace[-1] == BindingSet(name=VarName("order_id"), value="7")


def test_bind_rejects_invalid_names() -> None:
    with pytest.raises(ValidationError):
        _start().bind(VarName("bad-name"), 1)


def test_move_and_record() -> None:
    target = Position(scene_id=SceneId("S_ACQUIRE"), step_id=StepId("lookup_order"))
    call = ToolInvoked(tool=ToolName("get_order"), arguments={"order_id": "7"}, result={"total": 9})
    state = _start().move_to(target).record(call).record(MessageSent(text="hi"))
    assert state.position == target
    assert state.steps_taken == 2
    assert state.trace[-2:] == (call, MessageSent(text="hi"))
    assert state.visited()[-1] == target


def test_finish() -> None:
    state = _start().finish(Outcome.RESOLVED, "done")
    assert state.finished
    assert state.position is None
    assert state.outcome is Outcome.RESOLVED
    assert state.trace[-1] == Finished(outcome=Outcome.RESOLVED, reason="done")


def test_escalation_requires_queue() -> None:
    with pytest.raises(ValueError, match="queue"):
        _start().finish(Outcome.ESCALATED, "policy")
    with pytest.raises(ValueError, match="queue"):
        _start().finish(Outcome.RESOLVED, "done", QueueName("finance"))
    fired = PolicyFired(rule_id=RuleId("large_refund"), queue=QueueName("finance"), reason="> 500")
    state = _start().record(fired).finish(Outcome.ESCALATED, "policy", QueueName("finance"))
    assert state.outcome is Outcome.ESCALATED


def test_no_changes_after_finish() -> None:
    done = _start().finish(Outcome.FAILED, "no transition")
    position = Position(scene_id=SceneId("S_ACQUIRE"), step_id=StepId("ask_order"))
    with pytest.raises(ExecutionFinishedError):
        done.bind(VarName("x"), 1)
    with pytest.raises(ExecutionFinishedError):
        done.move_to(position)
    with pytest.raises(ExecutionFinishedError):
        done.record(MessageSent(text="late"))
    with pytest.raises(ExecutionFinishedError):
        done.finish(Outcome.RESOLVED, "again")


def test_state_json_roundtrip() -> None:
    call = ToolInvoked(tool=ToolName("get_order"), arguments={}, error="timeout")
    state = _start().record(call).finish(Outcome.FAILED, "tool error")
    assert ExecutionState.model_validate_json(state.model_dump_json()) == state

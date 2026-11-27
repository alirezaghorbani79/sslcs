import pytest
from pydantic import BaseModel, JsonValue

from sslcs.application.repair import (
    RepairFailedError,
    generate_with_repair,
    repair_request,
)
from sslcs.application.teacher import Teacher
from sslcs.ports.llm import TeacherRequest
from tests.fakes import FakeTeacherBackend, MemoryCache

REQUEST = TeacherRequest(task="count", system="sys", prompt="Give an even number.")


class Number(BaseModel):
    value: int


def even(n: Number) -> list[str]:
    return [] if n.value % 2 == 0 else [f"{n.value} is odd"]


def test_first_answer_valid() -> None:
    backend = FakeTeacherBackend([{"value": 4}])
    result = generate_with_repair(Teacher(backend), REQUEST, Number, check=even)
    assert result.value == Number(value=4)
    assert result.rejected == ()
    assert result.usage.input_tokens == 10


def test_semantic_problem_is_repaired() -> None:
    backend = FakeTeacherBackend([{"value": 3}, {"value": 6}])
    result = generate_with_repair(Teacher(backend), REQUEST, Number, check=even)
    assert result.value.value == 6
    assert [a.problems for a in result.rejected] == [("3 is odd",)]
    assert result.usage.input_tokens == 20
    repair = backend.requests[1][0]
    assert repair.task == "count:repair"
    assert repair.system == "sys"
    assert repair.prompt.startswith("Give an even number.")
    assert '"value": 3' in repair.prompt
    assert "- 3 is odd" in repair.prompt


def test_schema_problem_is_repaired() -> None:
    backend = FakeTeacherBackend([{"value": "many"}, {"value": 2}])
    result = generate_with_repair(Teacher(backend), REQUEST, Number)
    assert result.value.value == 2
    assert result.rejected[0].output == {"value": "many"}
    assert "value" in result.rejected[0].problems[0]


def test_gives_up_after_max_repairs() -> None:
    outputs: list[JsonValue] = [{"value": 1}, {"value": 3}, {"value": 5}]
    backend = FakeTeacherBackend(outputs)
    with pytest.raises(RepairFailedError, match="still invalid after 3 attempts") as info:
        generate_with_repair(Teacher(backend), REQUEST, Number, check=even, max_repairs=2)
    assert len(info.value.attempts) == 3
    assert info.value.usage.input_tokens == 30
    assert "5 is odd" in str(info.value)


def test_repairs_always_extend_the_original_request() -> None:
    backend = FakeTeacherBackend([{"value": 1}, {"value": 3}, {"value": 8}])
    generate_with_repair(Teacher(backend), REQUEST, Number, check=even)
    second_repair = backend.requests[2][0].prompt
    assert '"value": 3' in second_repair
    assert '"value": 1' not in second_repair  # not nested repair-of-repair prompts


def test_repair_is_cached() -> None:
    cache = MemoryCache()
    first = FakeTeacherBackend([{"value": 3}, {"value": 6}])
    generate_with_repair(Teacher(first, cache=cache), REQUEST, Number, check=even)
    replay = FakeTeacherBackend([])
    result = generate_with_repair(Teacher(replay, cache=cache), REQUEST, Number, check=even)
    assert result.value.value == 6
    assert replay.requests == []


def test_repair_request_format() -> None:
    request = repair_request(REQUEST, {"a": 1}, ("p1", "p2"))
    assert request.prompt.endswith("Keep everything that was already correct.")
    assert "## Problems found by the validator\n- p1\n- p2" in request.prompt

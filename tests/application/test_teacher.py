import pytest
from pydantic import BaseModel, JsonValue

from sslcs.application.budget import BudgetExceededError, BudgetMeter
from sslcs.application.json_schema import output_schema
from sslcs.application.teacher import Teacher, TeacherOutputError, cache_key
from sslcs.domain.skill import Skill
from sslcs.ports.llm import TeacherRequest
from tests.fakes import FakeTeacherBackend, MemoryCache
from tests.helpers import example_data

REQUEST = TeacherRequest(task="capital", system="Be precise.", prompt="Capital of France?")


class Capital(BaseModel):
    country: str
    capital: str


PARIS: dict[str, JsonValue] = {"country": "France", "capital": "Paris"}
PARTIAL: dict[str, JsonValue] = {"country": "France"}


def test_generate_parses_output() -> None:
    backend = FakeTeacherBackend([PARIS])
    answer = Teacher(backend).generate(REQUEST, Capital)
    assert answer.value == Capital(country="France", capital="Paris")
    assert not answer.cached
    assert answer.model == "fake-teacher"
    request, schema = backend.requests[0]
    assert request == REQUEST
    assert schema == output_schema(Capital)


def test_invalid_output_raises_with_raw_answer() -> None:
    teacher = Teacher(FakeTeacherBackend([PARTIAL]))
    with pytest.raises(TeacherOutputError) as info:
        teacher.generate(REQUEST, Capital)
    assert info.value.output == PARTIAL
    assert info.value.errors == ["capital: Field required"]


def test_domain_validation_errors_are_reported() -> None:
    data = example_data("request_refund")
    data["structure"]["entry_scene"] = "S_NOPE"
    teacher = Teacher(FakeTeacherBackend([data]))
    with pytest.raises(TeacherOutputError) as info:
        teacher.generate(REQUEST, Skill)
    assert any("unknown_entry_scene" in e for e in info.value.errors)


def test_cache_hit_skips_backend_and_is_free() -> None:
    cache = MemoryCache()
    backend = FakeTeacherBackend([PARIS])
    meter = BudgetMeter(max_calls=1)
    teacher = Teacher(backend, cache=cache, meter=meter)
    first = teacher.generate(REQUEST, Capital)
    second = teacher.generate(REQUEST, Capital)  # would exceed max_calls if not cached
    assert (first.cached, second.cached) == (False, True)
    assert second.value == first.value
    assert len(backend.requests) == 1
    assert meter.summary()["capital"].cached_calls == 1


def test_invalid_output_is_cached_too() -> None:
    cache = MemoryCache()
    backend = FakeTeacherBackend([PARTIAL])
    teacher = Teacher(backend, cache=cache)
    for _ in range(2):
        with pytest.raises(TeacherOutputError):
            teacher.generate(REQUEST, Capital)
    assert len(backend.requests) == 1


def test_budget_enforced_before_calling() -> None:
    backend = FakeTeacherBackend([PARIS, PARIS])
    teacher = Teacher(backend, meter=BudgetMeter(max_calls=1))
    teacher.generate(REQUEST, Capital)
    other = REQUEST.model_copy(update={"prompt": "Capital of Italy?"})
    with pytest.raises(BudgetExceededError):
        teacher.generate(other, Capital)
    assert len(backend.requests) == 1


def test_cache_key_depends_on_content_not_task() -> None:
    schema = output_schema(Capital)
    base = cache_key("m", REQUEST, schema)
    assert cache_key("m", REQUEST.model_copy(update={"task": "other"}), schema) == base
    assert cache_key("m2", REQUEST, schema) != base
    assert cache_key("m", REQUEST.model_copy(update={"prompt": "x"}), schema) != base
    assert cache_key("m", REQUEST.model_copy(update={"system": "x"}), schema) != base
    assert cache_key("m", REQUEST, {**schema, "title": "Other"}) != base
    assert len(base) == 64

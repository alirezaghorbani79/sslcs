from typing import Annotated

import pytest
from pydantic import TypeAdapter, ValidationError

from sslcs.domain.ids import ID, VAR, VAR_PATH, SkillId, TicketId, VarName, var_root
from sslcs.domain.result import Err, Ok, Result
from sslcs.domain.ticket import Ticket


@pytest.mark.parametrize("value", ["a", "request_refund", "S-ACT", "x1"])
def test_id_accepts_valid(value: str) -> None:
    assert TypeAdapter(Annotated[SkillId, ID]).validate_python(value) == value


@pytest.mark.parametrize("value", ["", "1abc", "_x", "has space", "a.b", "x" * 65])
def test_id_rejects_invalid(value: str) -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(Annotated[SkillId, ID]).validate_python(value)


@pytest.mark.parametrize(
    ("value", "ok"), [("order", True), ("_tmp", True), ("a.b", False), ("a-b", False)]
)
def test_var_pattern(value: str, ok: bool) -> None:
    adapter: TypeAdapter[VarName] = TypeAdapter(Annotated[VarName, VAR])
    if ok:
        assert adapter.validate_python(value) == value
    else:
        with pytest.raises(ValidationError):
            adapter.validate_python(value)


@pytest.mark.parametrize(
    ("value", "ok"), [("order.total", True), ("a.b.c", True), ("a..b", False), (".a", False)]
)
def test_var_path_pattern(value: str, ok: bool) -> None:
    adapter: TypeAdapter[str] = TypeAdapter(Annotated[str, VAR_PATH])
    if ok:
        assert adapter.validate_python(value) == value
    else:
        with pytest.raises(ValidationError):
            adapter.validate_python(value)


def test_var_root() -> None:
    assert var_root("order.total") == "order"
    assert var_root("order") == "order"


def _divide(a: int, b: int) -> Result[int, str]:
    return Err("division by zero") if b == 0 else Ok(a // b)


def test_result_pattern_matching() -> None:
    match _divide(6, 3):
        case Ok(value=value):
            assert value == 2
        case Err():
            pytest.fail("expected Ok")
    match _divide(1, 0):
        case Ok():
            pytest.fail("expected Err")
        case Err(error=error):
            assert error == "division by zero"


def test_ticket_defaults_and_validation() -> None:
    first = Ticket(ticket_id=TicketId("t1"), text="  help  ")
    second = Ticket(ticket_id=TicketId("t2"), text="x")
    assert first.text == "help"
    assert first.channel == "unknown"
    assert first.metadata == {}
    assert first.metadata is not second.metadata
    with pytest.raises(ValidationError):
        Ticket(ticket_id=TicketId("t3"), text="   ")
    with pytest.raises(ValidationError):
        Ticket(ticket_id=TicketId(""), text="x")

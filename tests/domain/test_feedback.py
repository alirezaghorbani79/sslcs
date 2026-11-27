import pytest
from pydantic import TypeAdapter, ValidationError

from sslcs.domain.feedback import BadResponse, FeedbackLabel, ToolError, WrongSkill, WrongStep

ADAPTER: TypeAdapter[FeedbackLabel] = TypeAdapter(FeedbackLabel)


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"kind": "wrong_skill", "ticket_id": "t", "skill_id": None}, WrongSkill),
        (
            {"kind": "wrong_step", "ticket_id": "t", "skill_id": "s", "step_id": "x"},
            WrongStep,
        ),
        (
            {"kind": "tool_error", "ticket_id": "t", "skill_id": "s", "step_id": "x", "tool": "y"},
            ToolError,
        ),
        ({"kind": "bad_response", "ticket_id": "t", "skill_id": "s"}, BadResponse),
    ],
)
def test_labels_parse_by_kind(payload: dict[str, object], expected: type) -> None:
    assert type(ADAPTER.validate_python(payload)) is expected


@pytest.mark.parametrize(
    "payload",
    [
        {"kind": "angry_customer", "ticket_id": "t", "skill_id": None},
        {"kind": "wrong_step", "ticket_id": "t", "skill_id": "s"},
        {"kind": "wrong_skill", "ticket_id": "", "skill_id": None},
        {"kind": "bad_response", "ticket_id": "t", "skill_id": "s", "extra": 1},
    ],
)
def test_invalid_labels(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ADAPTER.validate_python(payload)


def test_labels_json_roundtrip() -> None:
    adapter: TypeAdapter[list[FeedbackLabel]] = TypeAdapter(list[FeedbackLabel])
    labels = adapter.validate_python(
        [
            {"kind": "wrong_skill", "ticket_id": "t1", "skill_id": "a", "expected_skill": "b"},
            {"kind": "bad_response", "ticket_id": "t2", "skill_id": "a", "better_response": "..."},
        ]
    )
    assert adapter.validate_json(adapter.dump_json(labels)) == labels

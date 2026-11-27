import json

import pytest
from pydantic import ValidationError

from sslcs.domain.conditions import Always, Compare
from sslcs.domain.layers import (
    RESERVED_IDS,
    ActType,
    Scene,
    SchedulingLayer,
    Step,
    StepTerminal,
    StepTransition,
)
from tests.helpers import example_data, step


def test_transition_defaults_to_always() -> None:
    transition = StepTransition.model_validate({"to": "next_step"})
    assert transition.when == Always()


def test_transition_parses_condition_text() -> None:
    transition = StepTransition.model_validate({"when": "$a > 1", "to": "YIELD_SUCCESS"})
    assert isinstance(transition.when, Compare)
    assert transition.to == StepTerminal.YIELD_SUCCESS


def test_transition_accepts_ast_dict() -> None:
    transition = StepTransition.model_validate({"when": {"kind": "always"}, "to": "x"})
    assert transition.when == Always()


def test_transition_serializes_condition_as_text() -> None:
    transition = StepTransition.model_validate({"when": "$a>1", "to": "x"})
    assert transition.model_dump(mode="json") == {"when": "$a > 1", "to": "x"}


def test_invalid_condition_text_is_a_validation_error() -> None:
    with pytest.raises(ValidationError, match="expected a comparison operator"):
        StepTransition.model_validate({"when": "$a", "to": "x"})


def test_condition_fields_are_strings_in_json_schema() -> None:
    schema = json.dumps(StepTransition.model_json_schema())
    assert '"type": "string"' in schema
    assert "exists($var)" in schema


def test_models_are_frozen_and_closed() -> None:
    data = step(example_data("request_refund"), "lookup_order")
    parsed = Step.model_validate(data)
    with pytest.raises(ValidationError, match="frozen"):
        parsed.act = ActType.RESPOND  # type: ignore[misc]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Step.model_validate({**data, "surprise": 1})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("step_id", "1bad"),
        ("step_id", "has space"),
        ("act", "DANCE"),
        ("instruction", "   "),
        ("outputs", ["bad-name"]),
        ("tool", "bad tool"),
    ],
)
def test_step_field_validation(field: str, value: object) -> None:
    data = step(example_data("request_refund"), "lookup_order")
    with pytest.raises(ValidationError):
        Step.model_validate({**data, field: value})


def test_scene_needs_steps() -> None:
    with pytest.raises(ValidationError, match="at least 1"):
        Scene.model_validate(
            {
                "scene_id": "S",
                "type": "ACT",
                "goal": "g",
                "entry_step": "x",
                "steps": [],
                "on_success": "END_SUCCESS",
            }
        )


def test_scheduling_needs_examples_and_strips_text() -> None:
    base = example_data("request_refund")["scheduling"]
    with pytest.raises(ValidationError, match="at least 1"):
        SchedulingLayer.model_validate({**base, "intent_examples": []})
    parsed = SchedulingLayer.model_validate({**base, "goal": "  refund  "})
    assert parsed.goal == "refund"


def test_reserved_ids() -> None:
    assert {"YIELD_SUCCESS", "YIELD_FAIL", "END_SUCCESS", "END_FAIL"} == RESERVED_IDS

from pathlib import Path

import pytest
from pydantic import ValidationError

from sslcs.adapters.skill_yaml import dumps_skill, loads_skill, read_skill, write_skill
from sslcs.domain.skill import Skill
from tests.helpers import EXAMPLES, example_data, example_skill

EXAMPLE_FILES = sorted(EXAMPLES.glob("*.yaml"))


def test_examples_exist() -> None:
    assert {p.stem for p in EXAMPLE_FILES} >= {"request_refund", "authenticate_customer"}


@pytest.mark.parametrize("path", EXAMPLE_FILES, ids=lambda p: p.stem)
def test_example_roundtrip(path: Path) -> None:
    skill = read_skill(path)
    assert loads_skill(dumps_skill(skill)) == skill


def test_dump_is_stable() -> None:
    skill = example_skill("request_refund")
    assert dumps_skill(loads_skill(dumps_skill(skill))) == dumps_skill(skill)


def test_dump_omits_defaults_and_keeps_conditions_readable() -> None:
    text = dumps_skill(example_skill("request_refund"))
    assert "status:" not in text
    assert "when: always" not in text
    assert "when: $order.total > 500" in text
    assert text.index("skill_id") < text.index("scheduling") < text.index("structure")


def test_multiline_strings_use_block_style() -> None:
    data = example_data("request_refund")
    data["scheduling"]["goal"] = "line one\nline two"
    text = dumps_skill(Skill.model_validate(data))
    assert "goal: |-\n    line one\n    line two" in text


def test_invalid_yaml_skill() -> None:
    with pytest.raises(ValidationError):
        loads_skill("skill_id: x\nname: y\n")


def test_write_and_read(tmp_path: Path) -> None:
    skill = example_skill("authenticate_customer")
    target = tmp_path / "nested" / "auth.yaml"
    write_skill(skill, target)
    assert read_skill(target) == skill

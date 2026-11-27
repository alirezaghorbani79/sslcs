"""YAML (de)serialization of skills: the on-disk, human-editable format of the skill library."""

from pathlib import Path
from typing import Any

import yaml

from sslcs.domain.skill import Skill


class _Dumper(yaml.SafeDumper):
    """Safe dumper that writes multi-line strings as literal blocks and keeps lists indented."""

    def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:
        super().increase_indent(flow, False)


def _represent_str(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    style = "|" if "\n" in value else None
    # types-PyYAML leaves ``value`` untyped in this signature
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)  # pyright: ignore[reportUnknownMemberType]


_Dumper.add_representer(str, _represent_str)


def dumps_skill(skill: Skill) -> str:
    """Serialize with defaults omitted, so files only contain what an author actually specified."""
    data = skill.model_dump(mode="json", exclude_defaults=True)
    return yaml.dump(data, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=100)


def loads_skill(text: str) -> Skill:
    """Parse and fully validate a skill. Raises ``pydantic.ValidationError`` if invalid."""
    data: Any = yaml.safe_load(text)
    return Skill.model_validate(data)


def read_skill(path: Path) -> Skill:
    return loads_skill(path.read_text(encoding="utf-8"))


def write_skill(skill: Skill, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_skill(skill), encoding="utf-8")

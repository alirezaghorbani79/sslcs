"""Test helpers: load example skills as mutable dicts, locate parts, and check layers."""

from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import SettingsConfigDict

from sslcs.adapters.skill_yaml import read_skill
from sslcs.config import Settings
from sslcs.domain.graph import Issue, IssueCode, check_layers
from sslcs.domain.ids import SkillId
from sslcs.domain.layers import PolicyLayer, SchedulingLayer, StructuralLayer
from sslcs.domain.skill import Skill

EXAMPLES = Path(__file__).resolve().parent.parent / "skills" / "examples"

type Data = dict[str, Any]


def example_data(name: str) -> Data:
    """A fresh, mutable copy of an example skill file."""
    data: Data = yaml.safe_load((EXAMPLES / f"{name}.yaml").read_text(encoding="utf-8"))
    return data


def example_skill(name: str) -> Skill:
    return read_skill(EXAMPLES / f"{name}.yaml")


def scene(data: Data, scene_id: str) -> Data:
    scenes: list[Data] = data["structure"]["scenes"]
    return next(s for s in scenes if s["scene_id"] == scene_id)


def step(data: Data, step_id: str) -> Data:
    scenes: list[Data] = data["structure"]["scenes"]
    return next(st for s in scenes for st in s["steps"] if st["step_id"] == step_id)


def layer_issues(data: Data) -> list[Issue]:
    """Run all checks on raw data without constructing a ``Skill`` (which would reject errors)."""
    return check_layers(
        SkillId(data["skill_id"]),
        SchedulingLayer.model_validate(data["scheduling"]),
        StructuralLayer.model_validate(data["structure"]),
        PolicyLayer.model_validate(data["policy"]),
    )


def codes(issues: list[Issue]) -> set[IssueCode]:
    return {issue.code for issue in issues}


class IsolatedSettings(Settings):
    """Settings that ignore the developer's ``.env`` file (environment variables still apply)."""

    model_config = SettingsConfigDict(env_prefix="SSLCS_", env_file=None, extra="ignore")

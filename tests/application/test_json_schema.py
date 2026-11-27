import pytest
from pydantic import BaseModel, JsonValue

from sslcs.application.json_schema import SchemaError, inline_refs, output_schema
from sslcs.domain.skill import Skill


class _Inner(BaseModel):
    x: int


class _Outer(BaseModel):
    a: _Inner
    b: list[_Inner]


class _Node(BaseModel):
    children: list["_Node"]


def _has_ref(node: JsonValue) -> bool:
    if isinstance(node, dict):
        return "$ref" in node or "$defs" in node or any(_has_ref(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_ref(v) for v in node)
    return False


def test_inline_refs_resolves_definitions() -> None:
    schema = output_schema(_Outer)
    assert not _has_ref(schema)
    properties = schema["properties"]
    assert isinstance(properties, dict)
    assert properties["a"] == {
        "properties": {"x": {"title": "X", "type": "integer"}},
        "required": ["x"],
        "title": "_Inner",
        "type": "object",
    }


def test_sibling_keywords_are_kept() -> None:
    schema: dict[str, JsonValue] = {
        "$defs": {"A": {"type": "string"}},
        "properties": {"p": {"$ref": "#/$defs/A", "description": "d"}},
    }
    assert inline_refs(schema) == {"properties": {"p": {"type": "string", "description": "d"}}}


def test_recursive_schema_rejected() -> None:
    with pytest.raises(SchemaError, match="recursive"):
        output_schema(_Node)


@pytest.mark.parametrize("ref", ["#/definitions/A", "#/$defs/Missing", "other.json#/A"])
def test_unknown_refs_rejected(ref: str) -> None:
    with pytest.raises(SchemaError, match="unsupported or unknown"):
        inline_refs({"$defs": {"A": {}}, "properties": {"p": {"$ref": ref}}})


def test_skill_schema_is_self_contained() -> None:
    schema = output_schema(Skill)
    assert not _has_ref(schema)
    assert schema["title"] == "Skill"

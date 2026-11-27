from typing import Any

import pytest
from pydantic import ValidationError

from sslcs.domain.skill import Skill
from sslcs.domain.tools import (
    ToolCatalog,
    ToolDef,
    ToolKind,
    check_tool_usage,
    tool_catalog_summary,
)
from tests.helpers import example_data, example_skill


def _tool(
    name: str, kind: str = "read", irreversible: bool = False, **extra: Any
) -> dict[str, Any]:
    return {
        "name": name,
        "description": f"{name} tool",
        "kind": kind,
        "irreversible": irreversible,
        **extra,
    }


REFUND_CATALOG = ToolCatalog.model_validate(
    {
        "tools": [
            _tool(
                "get_order",
                parameters=[{"name": "order_id", "type": "identifier", "description": "order"}],
            ),
            _tool("refund_api", "write", irreversible=True),
        ]
    }
)


def test_refund_example_is_consistent_with_catalog() -> None:
    assert check_tool_usage(example_skill("request_refund"), REFUND_CATALOG) == []


def test_tool_def_validation() -> None:
    with pytest.raises(ValidationError, match="cannot be irreversible"):
        ToolDef.model_validate(_tool("x", "read", irreversible=True))
    param = {"name": "a", "type": "string", "description": "a"}
    with pytest.raises(ValidationError, match="parameter twice"):
        ToolDef.model_validate(_tool("x", parameters=[param, param]))
    with pytest.raises(ValidationError):
        ToolDef.model_validate(_tool("bad name"))


def test_catalog_unique_names_and_lookup() -> None:
    with pytest.raises(ValidationError, match="duplicate tool names"):
        ToolCatalog.model_validate({"tools": [_tool("a"), _tool("a")]})
    assert REFUND_CATALOG.names() == {"get_order", "refund_api"}
    tool = REFUND_CATALOG.get("refund_api")
    assert tool is not None
    assert tool.kind is ToolKind.WRITE
    assert REFUND_CATALOG.get("nope") is None


def test_extend() -> None:
    extra = ToolCatalog.model_validate({"tools": [_tool("get_order"), _tool("new_tool")]})
    # same name as the catalog's get_order, but different parameter descriptions
    with pytest.raises(ValueError, match="different definition"):
        REFUND_CATALOG.extend(extra)
    same = ToolCatalog(tools=(REFUND_CATALOG.tools[0], ToolDef.model_validate(_tool("new_tool"))))
    extended = REFUND_CATALOG.extend(same)
    assert [t.name for t in extended.tools] == ["get_order", "refund_api", "new_tool"]


def _refund_variant(**policy_changes: Any) -> Skill:
    data = example_data("request_refund")
    data["policy"].update(policy_changes)
    return Skill.model_validate(data)


@pytest.mark.parametrize(
    ("catalog_tools", "skill", "expected"),
    [
        ([_tool("refund_api", "write", irreversible=True)], None, "unknown tool 'get_order'"),
        (
            [_tool("get_order", "write"), _tool("refund_api", "write", irreversible=True)],
            None,
            "is a LOOKUP but 'get_order' changes state",
        ),
        (
            [_tool("get_order"), _tool("refund_api")],
            None,
            "is a CALL_TOOL but 'refund_api' is read-only",
        ),
        ([_tool("get_order"), _tool("refund_api", "write")], None, "irreversible must be false"),
    ],
)
def test_usage_problems(
    catalog_tools: list[dict[str, Any]], skill: Skill | None, expected: str
) -> None:
    catalog = ToolCatalog.model_validate({"tools": catalog_tools})
    problems = check_tool_usage(skill or example_skill("request_refund"), catalog)
    assert any(expected in p for p in problems), problems


def test_undeclared_write_tool() -> None:
    skill = _refund_variant(side_effects=[], risk_level="MEDIUM")
    problems = check_tool_usage(skill, REFUND_CATALOG)
    assert any("must be declared in policy.side_effects (irreversible=true)" in p for p in problems)


def test_side_effect_and_guard_on_unknown_tool() -> None:
    catalog = ToolCatalog.model_validate({"tools": [_tool("get_order")]})
    problems = check_tool_usage(example_skill("request_refund"), catalog)
    assert any("policy.side_effects names unknown tool 'refund_api'" in p for p in problems)
    assert any("guards unknown tool 'refund_api'" in p for p in problems)


def test_summary() -> None:
    text = tool_catalog_summary(REFUND_CATALOG)
    assert text.splitlines() == [
        "- get_order(order_id: identifier) [read]: get_order tool",
        "- refund_api() [write, irreversible]: refund_api tool",
    ]
    optional = ToolCatalog.model_validate(
        {
            "tools": [
                _tool(
                    "t",
                    parameters=[
                        {"name": "x", "type": "string", "description": "x", "required": False}
                    ],
                )
            ]
        }
    )
    assert "t(x: string?)" in tool_catalog_summary(optional)
    assert tool_catalog_summary(ToolCatalog()) == ""


def test_list_parameters_in_summary_and_yaml_round_trip() -> None:
    catalog = ToolCatalog.model_validate(
        {
            "tools": [
                {
                    "name": "return_items",
                    "description": "Return items",
                    "kind": "write",
                    "parameters": [
                        {"name": "item_ids", "type": "string", "description": "d", "is_list": True},
                        {"name": "note", "type": "string", "description": "d", "required": False},
                    ],
                }
            ]
        }
    )
    assert "return_items(item_ids: list[string], note: string?)" in tool_catalog_summary(catalog)
    assert ToolCatalog.model_validate(catalog.model_dump(mode="json")) == catalog
    assert catalog.tools[0].parameters[1].is_list is False  # default: a single value

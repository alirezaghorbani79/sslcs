from typing import Any

import pytest
from pydantic import JsonValue

from sslcs.adapters.bench.tau import (
    HANDOFF_TOOL,
    IRREVERSIBLE,
    gold_task,
    gold_tasks,
    load_domain,
    pseudo_ticket,
    tool_catalog,
    tool_def,
)
from sslcs.domain.layers import EntityType
from sslcs.domain.tools import ToolKind, ToolParam


def _schema(name: str, properties: dict[str, Any], required: list[str], desc: str = "") -> Any:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc or f"{name} tool.\nMore detail on a second line.",
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


RETURN = _schema(
    "return_items",
    {
        "order_id": {"type": "string", "description": "The order id."},
        "item_ids": {"type": "array", "items": {"type": "string"}, "description": "Items."},
        "note": {"type": "string"},
        "count": {"type": "integer", "description": "How many."},
    },
    ["order_id", "item_ids"],
)
LOOKUP = _schema("get_order", {"order_id": {"type": "string", "description": "Id."}}, ["order_id"])
HANDOFF = _schema(HANDOFF_TOOL, {"summary": {"type": "string", "description": "Why."}}, ["summary"])
CALC = _schema("calculate", {"expression": {"type": "string", "description": "Expr."}}, [])


def test_tool_def_maps_types_kinds_and_requirements() -> None:
    tool = tool_def(RETURN, "write", irreversible=True)
    assert (tool.name, tool.kind, tool.irreversible) == ("return_items", ToolKind.WRITE, True)
    assert tool.description == "return_items tool."  # first line only
    params: dict[str, ToolParam] = {p.name: p for p in tool.parameters}
    assert params["item_ids"].is_list
    assert params["item_ids"].type is EntityType.STRING
    assert not params["order_id"].is_list
    assert params["order_id"].required
    assert not params["note"].required
    assert params["note"].description == "note"  # missing description: the name, readable
    assert params["count"].type is EntityType.INTEGER
    assert tool_def(CALC, "generic", irreversible=False).kind is ToolKind.READ
    assert tool_def(LOOKUP, "read", irreversible=False).kind is ToolKind.READ


def test_tool_def_rejects_what_it_cannot_represent() -> None:
    nested = _schema("x", {"address": {"type": "object"}}, [])
    with pytest.raises(ValueError, match="unsupported JSON type"):
        tool_def(nested, "read", irreversible=False)
    with pytest.raises(ValueError, match="unknown tool type 'delete'"):
        tool_def(LOOKUP, "delete", irreversible=False)


def test_tool_catalog_leaves_out_the_handoff_and_checks_irreversible_names() -> None:
    types = {"return_items": "write", "get_order": "read", HANDOFF_TOOL: "generic"}
    catalog = tool_catalog([RETURN, LOOKUP, HANDOFF], types, frozenset({"return_items"}))
    assert [t.name for t in catalog.tools] == ["return_items", "get_order"]
    assert [t.irreversible for t in catalog.tools] == [True, False]
    with pytest.raises(ValueError, match="not in the benchmark: \\['refund'\\]"):
        tool_catalog([RETURN], types, frozenset({"refund"}))


def test_pseudo_ticket_uses_only_the_customers_reason() -> None:
    task: dict[str, JsonValue] = {
        "id": "7",
        "user_scenario": {
            "instructions": {
                "reason_for_call": "  You want to return the lamp.  ",
                "known_info": "You are Ana in zip 19122.",
                "unknown_info": "You do not remember your email.",
                "task_instructions": "Be terse.",
            }
        },
    }
    ticket = pseudo_ticket("retail", task)
    assert ticket.task_id == "7"
    assert ticket.ticket.ticket_id == "tau-retail-7"
    assert ticket.ticket.text == "You want to return the lamp."


def test_pseudo_ticket_prefers_a_real_ticket_and_needs_some_text() -> None:
    task: dict[str, JsonValue] = {
        "id": "t1",
        "ticket": "No service abroad.",
        "user_scenario": {"instructions": {}},
    }
    assert pseudo_ticket("telecom", task).ticket.text == "No service abroad."
    bad_tasks: list[dict[str, JsonValue]] = [
        {"id": "x"},
        {"id": "x", "ticket": " ", "user_scenario": {"instructions": {}}},
    ]
    for bad in bad_tasks:
        with pytest.raises(ValueError, match="no ticket text"):
            pseudo_ticket("retail", bad)


def test_the_real_retail_domain() -> None:
    pytest.importorskip("tau2")
    domain = load_domain("retail")
    names = {t.name for t in domain.catalog.tools}
    assert len(names) == 15
    assert HANDOFF_TOOL not in names
    assert {t.name for t in domain.catalog.tools if t.irreversible} == IRREVERSIBLE["retail"]
    assert {t.name for t in domain.catalog.tools if t.kind is ToolKind.WRITE} == IRREVERSIBLE[
        "retail"
    ] | {"modify_pending_order_address", "modify_user_address"}
    exchange = next(t for t in domain.catalog.tools if t.name == "exchange_delivered_order_items")
    assert [p.name for p in exchange.parameters if p.is_list] == ["item_ids", "new_item_ids"]
    assert (len(domain.train), len(domain.test_ids)) == (74, 40)
    assert not {t.task_id for t in domain.train} & set(domain.test_ids)
    assert "authenticate the user identity" in domain.policy
    assert all(t.ticket.text and "zip code" not in t.ticket.text for t in domain.train)
    with pytest.raises(ValueError, match="no irreversibility mapping"):
        load_domain("airline")


def test_gold_task_reads_the_ticket_and_the_gold_action_names() -> None:
    task: dict[str, JsonValue] = {
        "id": "4",
        "user_scenario": {"instructions": {"reason_for_call": " Return my lamp. "}},
        "evaluation_criteria": {
            "actions": [
                {"name": "get_order_details", "arguments": {"order_id": "#1"}},
                {"name": "return_delivered_order_items", "arguments": {}},
                {"arguments": {}},
            ]
        },
    }
    gold = gold_task("retail", task)
    assert (gold.task_id, gold.ticket.text) == ("4", "Return my lamp.")
    assert gold.actions == ("get_order_details", "return_delivered_order_items")
    no_actions: dict[str, JsonValue] = {
        "id": "5",
        "ticket": "Help",
        "evaluation_criteria": {"actions": None},
    }
    assert gold_task("telecom", no_actions).actions == ()
    assert gold_task("telecom", {"id": "6", "ticket": "Help"}).actions == ()


def test_the_real_retail_gold_tasks() -> None:
    pytest.importorskip("tau2")
    test = gold_tasks("retail", "test")
    assert len(test) == 40
    assert not {t.task_id for t in test} & {t.task_id for t in load_domain("retail").train}
    assert sum(bool(t.actions) for t in test) >= 37
    assert all("zip code" not in t.ticket.text for t in test)
    with pytest.raises(ValueError, match="unknown split 'dev'"):
        gold_tasks("retail", "dev")
